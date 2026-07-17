import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

final class PackedMetalTrunk {
    private struct Dimensions {
        static let headSize = 32
        let channels: Int
        let inner: Int
        let hidden: Int
        var heads: Int { inner / Self.headSize }

        init?(_ descriptor: SWTrunkDesc) {
            guard let first = descriptor.blockDescriptors.first as? SWNestedBottleneckResidualBlockDesc,
                  let ffn = first.blockDescriptors.dropFirst().first as? SWTransformerFFNBlockDesc else { return nil }
            channels = descriptor.initialConv.outChannels.intValue
            inner = first.preConv.outChannels.intValue
            hidden = ffn.ffnChannels
            guard descriptor.initialMatMul.outChannels.intValue == channels,
                  inner > 0, inner <= channels, hidden > 0,
                  channels.isMultiple(of: 32), inner.isMultiple(of: Self.headSize),
                  hidden.isMultiple(of: 32) else { return nil }
        }
    }

    private struct Affine {
        let norm: MTLBuffer
        let projection: MTLBuffer
    }

    private struct AttentionFFN {
        let attentionNorm: MTLBuffer
        let attentionEpsilon: Float
        let qkv: MTLBuffer
        // Interleaved cosine/sine for RoPE, or per-geometry attention bias for Bent-Y.
        let position: MTLBuffer
        let attentionOut: MTLBuffer
        let ffnNorm: MTLBuffer
        let ffnEpsilon: Float
        let up: MTLBuffer
        let down: MTLBuffer
    }

    private struct Block {
        let pre: Affine
        let pairs: [AttentionFFN]
        let post: Affine
    }

    private struct Buffers {
        let capacity: Int
        let batch: Int
        let rows: Int
        let trunk: MTLBuffer
        let mask: MTLBuffer
        let start: MPSGraphTensorData?
        let startBuffer: MTLBuffer?
        let maskData: MPSGraphTensorData?
        let stem: PackedMetalStem.Buffers?
        let inner: MTLBuffer
        let otherInner: MTLBuffer
        let normalized: MTLBuffer
        let hidden: MTLBuffer
        let projected: MTLBuffer
        let qkv: [MTLBuffer]
        let attentionMask: MTLBuffer
        let geometryRows: MTLBuffer?
        let attentionOutput: MPSGraphTensorData
        let attentionFeeds: [MPSGraphTensor: MPSGraphTensorData]
        let tail: MPSGraphTensorData
        let preMultiply: MPSMatrixMultiplication
        let preInput: MPSMatrix
        let preOutput: MPSMatrix
    }

    struct Boundary {
        let start: MPSGraphTensor
        let mask: MPSGraphTensor
        let tail: MPSGraphTensor
    }

    let points: Int
    private let dimensions: Dimensions
    private let device: MTLDevice
    private let stem: PackedMetalStem?
    private let graphCounts: MTLBuffer?
    private let graphCount: Int
    private let pipelines: [String: MTLComputePipelineState]
    private let blocks: [Block]
    private let attention: MPSGraph
    private let attentionInputs: [MPSGraphTensor]
    private let attentionMask: MPSGraphTensor
    private let attentionOutput: MPSGraphTensor
    private let execution: MPSGraphExecutionDescriptor
    private var buffers: Buffers?

    static func make(
        device: MTLDevice, descriptor: SWTrunkDesc, sequence: IndexedBoardSequence,
        geometries: [Int: GraphAttentionGeometry]?
    ) -> PackedMetalTrunk? {
        guard #available(macOS 26.0, *), device.supportsFamily(.metal4) else { return nil }
        return PackedMetalTrunk(device: device, descriptor: descriptor, sequence: sequence, geometries: geometries)
    }

    @available(macOS 26.0, *)
    private init?(
        device: MTLDevice, descriptor: SWTrunkDesc, sequence: IndexedBoardSequence,
        geometries: [Int: GraphAttentionGeometry]?
    ) {
        let width = sequence.width
        let points = sequence.points.count
        let sizes = geometries?.keys.filter { $0 <= width }.sorted() ?? []
        guard let dimensions = Dimensions(descriptor), points > 0 else { return nil }
        if let geometries {
            guard geometries[width]?.points.count == points else { return nil }
        }

        var blocks: [Block] = []
        for item in descriptor.blockDescriptors {
            guard let block = item as? SWNestedBottleneckResidualBlockDesc,
                  block.preActivation == .silu, block.postActivation == .silu,
                  block.preConv.inChannels.intValue == dimensions.channels,
                  block.preConv.outChannels.intValue == dimensions.inner,
                  block.postConv.inChannels.intValue == dimensions.inner,
                  block.postConv.outChannels.intValue == dimensions.channels,
                  let pre = Self.affine(device, block.preBN, block.preConv),
                  let post = Self.affine(device, block.postBN, block.postConv),
                  !block.blockDescriptors.isEmpty, block.blockDescriptors.count.isMultiple(of: 2)
            else { return nil }
            var pairs: [AttentionFFN] = []
            for index in stride(from: 0, to: block.blockDescriptors.count, by: 2) {
                guard let attention = block.blockDescriptors[index] as? SWTransformerAttentionBlockDesc,
                      let ffn = block.blockDescriptors[index + 1] as? SWTransformerFFNBlockDesc,
                      let pair = Self.makePair(device, attention, ffn, dimensions, sequence, geometries, sizes)
                else { return nil }
                pairs.append(pair)
            }
            blocks.append(Block(pre: pre, pairs: pairs, post: post))
        }

        let graphBias = geometries != nil
        let graphCounts = geometries.flatMap { map in
            Self.upload(device, sizes.compactMap { map[$0].map { UInt32($0.points.count) } })
        }
        guard !graphBias || graphCounts != nil else { return nil }
        guard let pipelines = Self.makePipelines(device, dimensions, rotateQK: !graphBias) else { return nil }
        let graph = MPSGraph()
        let heads = NSNumber(value: dimensions.heads)
        let tokens = NSNumber(value: points)
        let dimension = NSNumber(value: Dimensions.headSize)
        let qkv = (0..<3).map { _ in
            graph.placeholder(shape: [-1, heads, tokens, dimension], dataType: .float16, name: nil)
        }
        let mask = graph.placeholder(shape: [-1, graphBias ? heads : 1, graphBias ? tokens : 1, tokens],
                                     dataType: .float16, name: nil)
        let attended = graph.scaledDotProductAttention(query: qkv[0], key: qkv[1], value: qkv[2],
            mask: mask, scale: 1 / sqrtf(Float(Dimensions.headSize)), name: nil)
        let transposed = graph.transpose(attended, permutation: [0, 2, 1, 3], name: nil)
        attentionOutput = graph.reshape(transposed, shape: [-1, NSNumber(value: dimensions.inner)], name: nil)
        graph.options = .none
        let compilation = MPSGraphCompilationDescriptor()
        compilation.optimizationLevel = .level0
        let execution = MPSGraphExecutionDescriptor()
        execution.compilationDescriptor = compilation

        self.device = device
        self.points = points
        self.dimensions = dimensions
        self.graphCounts = graphCounts
        graphCount = sizes.count
        self.pipelines = pipelines
        self.blocks = blocks
        attention = graph
        attentionInputs = qkv
        attentionMask = mask
        self.execution = execution
        stem = graphBias || descriptor.sgfMetadataEncoder != nil ? nil :
            PackedMetalStem(device: device, sequence: sequence, convolution: descriptor.initialConv,
                            global: descriptor.initialMatMul)
    }

    private static func makePair(
        _ device: MTLDevice, _ attention: SWTransformerAttentionBlockDesc, _ ffn: SWTransformerFFNBlockDesc,
        _ dimensions: Dimensions, _ sequence: IndexedBoardSequence,
        _ geometries: [Int: GraphAttentionGeometry]?, _ sizes: [Int]
    ) -> AttentionFFN? {
        let inner = dimensions.inner
        let hidden = dimensions.hidden
        let qkv = [attention.qProj, attention.kProj, attention.vProj]
        let up = [ffn.linear1, ffn.linearGate]
        func matches(_ projection: SWMatMulLayerDesc, _ input: Int, _ output: Int) -> Bool {
            projection.inChannels.intValue == input && projection.outChannels.intValue == output
        }
        guard attention.numHeads == dimensions.heads, attention.numKVHeads == dimensions.heads,
              attention.qHeadDim == Dimensions.headSize, attention.vHeadDim == Dimensions.headSize,
              attention.preLN.numChannels.intValue == inner,
              qkv.allSatisfy({ matches($0, inner, inner) }), matches(attention.outProj, inner, inner),
              ffn.useSwiGLU, ffn.numChannels == inner, ffn.ffnChannels == hidden,
              ffn.preLN.numChannels.intValue == inner, up.allSatisfy({ matches($0, inner, hidden) }),
              matches(ffn.linear2, hidden, inner),
              let position = positionData(device, attention, dimensions, sequence, geometries, sizes),
              let qkvBuffer = projection(device, qkv, splitPairs: true),
              let outputBuffer = projection(device, [attention.outProj]),
              let upBuffer = projection(device, up),
              let downBuffer = projection(device, [ffn.linear2]),
              let attentionNorm = upload(device, attention.preLN.weight, inner),
              let ffnNorm = upload(device, ffn.preLN.weight, inner)
        else { return nil }
        return AttentionFFN(attentionNorm: attentionNorm, attentionEpsilon: attention.preLN.epsilon,
            qkv: qkvBuffer, position: position, attentionOut: outputBuffer, ffnNorm: ffnNorm,
            ffnEpsilon: ffn.preLN.epsilon, up: upBuffer, down: downBuffer)
    }

    private static func positionData(
        _ device: MTLDevice, _ attention: SWTransformerAttentionBlockDesc, _ dimensions: Dimensions,
        _ sequence: IndexedBoardSequence, _ geometries: [Int: GraphAttentionGeometry]?, _ sizes: [Int]
    ) -> MTLBuffer? {
        let heads = dimensions.heads
        if let geometries {
            guard !attention.useRope, let layerGeometry = attention.graphGeometry,
                  sizes == layerGeometry.keys.filter({ $0 <= sequence.width }).sorted() else { return nil }
            let points = sequence.points.count
            var biases = [Float16](repeating: 0, count: sizes.count * heads * points * points)
            for (index, size) in sizes.enumerated() {
                guard let geometry = layerGeometry[size], geometry.points == geometries[size]?.points else { return nil }
                let count = geometry.points.count
                guard count <= points, geometry.bias.count == heads * count * count else { return nil }
                for head in 0..<heads {
                    for query in 0..<count {
                        let start = (head * count + query) * count
                        let dest = ((index * heads + head) * points + query) * points
                        for key in 0..<count { biases[dest + key] = Float16(geometry.bias[start + key]) }
                    }
                }
            }
            return upload(device, biases)
        }

        let pairs = dimensions.inner / 2
        guard attention.graphGeometry == nil, attention.useRope, attention.learnableRope,
              attention.ropeNumKVHeads == heads, attention.ropeNumPairs == Dimensions.headSize / 2,
              let frequencies = attention.ropeFreqs else { return nil }
        var phases: [SIMD2<Float>] = []
        phases.reserveCapacity(sequence.points.count * pairs)
        for point in sequence.points {
            let x = Float(point % sequence.width)
            let y = Float(point / sequence.width)
            for pair in 0..<pairs {
                let angle = x * frequencies[2 * pair] + y * frequencies[2 * pair + 1]
                phases.append(SIMD2(cosf(angle), sinf(angle)))
            }
        }
        return upload(device, phases)
    }

    @available(macOS 26.0, *)
    private static func makePipelines(
        _ device: MTLDevice, _ dimensions: Dimensions, rotateQK: Bool
    ) -> [String: MTLComputePipelineState]? {
        let options = MTLCompileOptions()
        options.languageVersion = .version4_0
        options.mathMode = .safe
        options.preprocessorMacros = [
            "TRUNK_CHANNELS": NSNumber(value: dimensions.channels),
            "INNER_CHANNELS": NSNumber(value: dimensions.inner),
            "FFN_CHANNELS": NSNumber(value: dimensions.hidden),
            "HEAD_SIZE": NSNumber(value: Dimensions.headSize),
        ]
        do {
            let library = try device.makeLibrary(source: PackedMetalShaders.trunk, options: options)
            var names = ["gather", "makeMask", "affineSilu", "widen", "rmsNorm"]
            if !rotateQK { names += ["graphMaskRows", "graphMask"] }
            for name in ["qkv", "attentionProjection", "up", "down", "blockProjection"] {
                names += [name + "_t32", name + "_t64"]
            }
            var result: [String: MTLComputePipelineState] = [:]
            let constants = MTLFunctionConstantValues()
            var rotate = rotateQK
            constants.setConstantValue(&rotate, type: .bool, index: 0)
            for name in names {
                let function = name.hasPrefix("qkv_")
                    ? try library.makeFunction(name: name, constantValues: constants)
                    : library.makeFunction(name: name)
                guard let function else { return nil }
                let pipeline = try device.makeComputePipelineState(function: function)
                let singleSIMDGroup = name == "rmsNorm" || name == "graphMaskRows" || name.hasSuffix("_t32")
                guard pipeline.threadExecutionWidth == 32,
                      pipeline.maxTotalThreadsPerThreadgroup >= (singleSIMDGroup ? 32 : 128) else { return nil }
                result[name] = pipeline
            }
            return result
        } catch {
            return nil
        }
    }

    static func upload<T>(_ device: MTLDevice, _ values: [T]) -> MTLBuffer? {
        values.withUnsafeBufferPointer { pointer in
            guard let base = pointer.baseAddress, !pointer.isEmpty else { return nil }
            return device.makeBuffer(bytes: base, length: pointer.count * MemoryLayout<T>.stride, options: .storageModeShared)
        }
    }

    private static func upload(_ device: MTLDevice, _ values: UnsafeMutablePointer<Float>, _ count: Int) -> MTLBuffer? {
        device.makeBuffer(bytes: values, length: count * MemoryLayout<Float>.stride, options: .storageModeShared)
    }

    private static func projection(
        _ device: MTLDevice, _ descriptors: [SWMatMulLayerDesc], splitPairs: Bool = false
    ) -> MTLBuffer? {
        let inputs = descriptors[0].inChannels.intValue
        let outputs = descriptors.reduce(0) { $0 + $1.outChannels.intValue }
        var weights: [Float16] = []
        weights.reserveCapacity(inputs * outputs)
        // Store even and odd channels separately so a projection tile can rotate each pair.
        let step = splitPairs ? 2 : 1
        for input in 0..<inputs {
            for parity in 0..<step {
                for descriptor in descriptors {
                    let count = descriptor.outChannels.intValue
                    for output in stride(from: parity, to: count, by: step) {
                        weights.append(Float16(descriptor.weights[input * count + output]))
                    }
                }
            }
        }
        return upload(device, weights)
    }

    private static func affine(
        _ device: MTLDevice, _ norm: SWBatchNormLayerDesc, _ conv: SWConvLayerDesc
    ) -> Affine? {
        let input = conv.inChannels.intValue
        let output = conv.outChannels.intValue
        guard conv.isPointwise, conv.dilationX == 1, conv.dilationY == 1,
              norm.numChannels.intValue == input else { return nil }
        let values = Array(UnsafeBufferPointer(start: norm.mergedScale, count: input)) +
                     Array(UnsafeBufferPointer(start: norm.mergedBias, count: input))
        let weights = (0..<input * output).map { Float16(conv.weights[($0 % output) * input + $0 / output]) }
        guard let affine = upload(device, values), let projection = upload(device, weights) else { return nil }
        return Affine(norm: affine, projection: projection)
    }

    private func makeBuffers(batch: Int, reusing previous: Buffers?) -> Buffers? {
        let rows = batch * points
        let channels = dimensions.channels
        let inner = dimensions.inner
        let hidden = dimensions.hidden
        let heads = dimensions.heads
        let dimension = Dimensions.headSize
        let graphBias = graphCounts != nil
        let maskWidth = graphBias ? heads * points : 1
        // Metal tiles use signed 32-bit indices into the flattened buffers.
        guard rows <= Int(Int32.max) / max(channels, hidden, maskWidth) else { return nil }
        func allocate(_ bytes: Int, _ existing: MTLBuffer?) -> MTLBuffer? {
            existing ?? Self.scratchBuffer(device, length: bytes, options: .storageModePrivate)
        }
        let stemBuffers = previous == nil ? stem?.makeBuffers(batch: batch) : previous?.stem
        let startBuffer = stemBuffers == nil ? allocate(rows * channels * 4, previous?.startBuffer) : nil
        let geometryRows = graphBias ? allocate(batch * 4, previous?.geometryRows) : nil
        guard stemBuffers != nil || startBuffer != nil, !graphBias || geometryRows != nil,
              let trunk = allocate(rows * channels * 4, previous?.trunk),
              let mask = allocate(rows * 4, previous?.mask),
              let innerBuffer = allocate(rows * inner * 4, previous?.inner),
              let otherInner = allocate(rows * inner * 4, previous?.otherInner),
              let normalized = allocate(rows * channels * 2, previous?.normalized),
              let hiddenBuffer = allocate(rows * hidden * 2, previous?.hidden),
              let projected = allocate(rows * inner * 2, previous?.projected),
              let query = allocate(rows * inner * 2, previous?.qkv[0]),
              let key = allocate(rows * inner * 2, previous?.qkv[1]),
              let value = allocate(rows * inner * 2, previous?.qkv[2]),
              let maskBuffer = allocate(rows * maskWidth * 2, previous?.attentionMask)
        else { return nil }

        let qkv = [query, key, value]
        let shape: [NSNumber] = [batch as NSNumber, heads as NSNumber, points as NSNumber, dimension as NSNumber]
        let data = qkv.map { MPSGraphTensorData($0, shape: shape, dataType: .float16) }
        let maskShape: [NSNumber] = [batch as NSNumber, graphBias ? heads as NSNumber : 1,
                                     graphBias ? points as NSNumber : 1, points as NSNumber]
        let maskTensor = MPSGraphTensorData(maskBuffer, shape: maskShape, dataType: .float16)
        let pre = MPSMatrixMultiplication(device: device, resultRows: rows,
            resultColumns: inner, interiorColumns: channels)
        let trunkShape: [NSNumber] = [batch as NSNumber, channels as NSNumber, 1, points as NSNumber]
        let start = startBuffer.map { MPSGraphTensorData($0, shape: trunkShape, dataType: .float32) }
        return Buffers(capacity: previous?.capacity ?? batch, batch: batch, rows: rows, trunk: trunk, mask: mask, start: start,
            startBuffer: startBuffer, maskData: start.map { _ in
                MPSGraphTensorData(mask, shape: [batch as NSNumber, 1, 1, points as NSNumber], dataType: .float32)
            }, stem: stemBuffers, inner: innerBuffer, otherInner: otherInner, normalized: normalized, hidden: hiddenBuffer,
            projected: projected, qkv: qkv, attentionMask: maskBuffer, geometryRows: geometryRows,
            attentionOutput: MPSGraphTensorData(projected, shape: [rows as NSNumber, inner as NSNumber], dataType: .float16),
            attentionFeeds: Dictionary(uniqueKeysWithValues: zip(attentionInputs + [attentionMask], data + [maskTensor])),
            tail: MPSGraphTensorData(trunk, shape: [batch as NSNumber, points as NSNumber, channels as NSNumber], dataType: .float32),
            preMultiply: pre, preInput: Self.matrix(normalized, rows, channels),
            preOutput: Self.matrix(projected, rows, inner))
    }

    private static func matrix(_ buffer: MTLBuffer, _ rows: Int, _ columns: Int) -> MPSMatrix {
        MPSMatrix(buffer: buffer, descriptor: MPSMatrixDescriptor(rows: rows, columns: columns,
            rowBytes: columns * 2, dataType: .float16))
    }

    fileprivate static func scratchBuffer(_ device: MTLDevice, length: Int, options: MTLResourceOptions) -> MTLBuffer? {
        guard length <= device.maxBufferLength else { return nil }
        return device.makeBuffer(length: length, options: options)
    }

    func prepare(batch: Int) -> Bool {
        guard batch > 0 else { return false }
        if buffers?.batch == batch { return true }
        // The caller waits for completion before starting the next batch.
        // Keep one workspace and rebuild its views for the requested batch.
        let previous = buffers.flatMap { batch <= $0.capacity ? $0 : nil }
        buffers = nil
        buffers = makeBuffers(batch: batch, reusing: previous)
        return buffers != nil
    }

    func encode(
        graph: MPSGraph, to command: MPSCommandBuffer, feeds: [MPSGraphTensor: MPSGraphTensorData],
        boundary: Boundary, execution: MPSGraphExecutionDescriptor, spatial: UnsafePointer<Float>, global: UnsafePointer<Float>
    ) -> [MPSGraphTensor: MPSGraphTensorData] {
        let b = buffers!
        if let stem, let staging = b.stem {
            stem.encode(to: command.rootCommandBuffer, buffers: staging, spatial: spatial, global: global,
                        output: b.trunk, mask: b.mask, batch: b.batch)
        } else {
            graph.encode(to: command, feeds: feeds, targetOperations: nil,
                resultsDictionary: [boundary.start: b.start!, boundary.mask: b.maskData!], executionDescriptor: execution)
            dispatch(command, "gather", [b.startBuffer!, b.trunk],
                     threads: b.rows * dimensions.channels, params: [UInt32(points)])
        }
        if let counts = graphCounts, let rows = b.geometryRows {
            dispatch(command, "graphMaskRows", [b.mask, counts, rows], groups: b.batch,
                     params: [UInt32(points), UInt32(graphCount)])
        } else {
            dispatch(command, "makeMask", [b.mask, b.attentionMask], threads: b.rows)
        }

        let points = UInt32(points)
        var inner = b.inner
        var otherInner = b.otherInner
        for block in blocks {
            dispatch(command, "affineSilu", [b.trunk, block.pre.norm, b.mask, b.normalized],
                     threads: b.rows * dimensions.channels, params: [UInt32(dimensions.channels)])
            b.preMultiply.encode(commandBuffer: command.rootCommandBuffer,
                leftMatrix: b.preInput, rightMatrix: Self.matrix(block.pre.projection, dimensions.channels, dimensions.inner),
                resultMatrix: b.preOutput)
            dispatch(command, "widen", [b.projected, inner], threads: b.rows * dimensions.inner)
            for pair in block.pairs {
                dispatch(command, "rmsNorm", [inner, pair.attentionNorm, b.mask, b.normalized],
                         groups: b.rows, params: [pair.attentionEpsilon.bitPattern])
                project(command, "qkv", [b.normalized, pair.qkv, pair.position] + b.qkv,
                        rows: b.rows, columns: dimensions.inner / 2, sections: 3, extra: [points])
                if let rows = b.geometryRows {
                    dispatch(command, "graphMask", [b.mask, rows, pair.position, b.attentionMask],
                             threads: b.rows * dimensions.heads * Int(points), params: [points])
                }
                attention.encode(to: command, feeds: b.attentionFeeds, targetOperations: nil,
                                 resultsDictionary: [attentionOutput: b.attentionOutput], executionDescriptor: self.execution)
                project(command, "attentionProjection", [b.projected, pair.attentionOut, inner, b.mask, otherInner],
                        rows: b.rows, columns: dimensions.inner)
                swap(&inner, &otherInner)
                dispatch(command, "rmsNorm", [inner, pair.ffnNorm, b.mask, b.normalized],
                         groups: b.rows, params: [pair.ffnEpsilon.bitPattern])
                project(command, "up", [b.normalized, pair.up, b.hidden], rows: b.rows, columns: dimensions.hidden)
                project(command, "down", [b.hidden, pair.down, inner, b.mask, otherInner],
                        rows: b.rows, columns: dimensions.inner)
                swap(&inner, &otherInner)
            }
            dispatch(command, "affineSilu", [inner, block.post.norm, b.mask, b.normalized],
                     threads: b.rows * dimensions.inner, params: [UInt32(dimensions.inner)])
            project(command, "blockProjection", [b.normalized, block.post.projection, b.trunk, b.mask, b.trunk],
                    rows: b.rows, columns: dimensions.channels)
        }
        var result = feeds
        result[boundary.tail] = b.tail
        return result
    }

    private func makeEncoder(
        _ command: MPSCommandBuffer, _ name: String, _ buffers: [MTLBuffer], _ params: [UInt32]
    ) -> MTLComputeCommandEncoder {
        // MPSGraph can commit and continue on a fresh underlying command buffer.
        let encoder = command.rootCommandBuffer.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(pipelines[name]!)
        for (index, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: index) }
        for (index, value) in params.enumerated() {
            var value = value
            encoder.setBytes(&value, length: MemoryLayout<UInt32>.stride, index: buffers.count + index)
        }
        return encoder
    }

    private func dispatch(
        _ command: MPSCommandBuffer, _ name: String, _ buffers: [MTLBuffer],
        threads: Int = 0, groups: Int = 0, params: [UInt32] = []
    ) {
        let encoder = makeEncoder(command, name, buffers, params)
        if groups > 0 {
            encoder.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        } else {
            encoder.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        encoder.endEncoding()
    }

    private func project(
        _ command: MPSCommandBuffer, _ name: String, _ buffers: [MTLBuffer],
        rows: Int, columns: Int, sections: Int = 1, extra: [UInt32] = []
    ) {
        let tile = rows <= 300 ? 32 : 64
        let encoder = makeEncoder(command, name + "_t" + String(tile), buffers, extra + [UInt32(rows)])
        encoder.dispatchThreadgroups(MTLSize(width: sections * ((columns + tile - 1) / tile),
                                             height: (rows + tile - 1) / tile, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: tile == 64 ? 128 : 32, height: 1, depth: 1))
        encoder.endEncoding()
    }
}

private final class PackedMetalStem {
    private struct Parameters {
        let area: UInt32
        let points: UInt32
        let inputChannels: UInt32
        let outputChannels: UInt32
        let globalChannels: UInt32
    }

    struct Buffers {
        let spatial: MTLBuffer
        let global: MTLBuffer
        let bias: MTLBuffer
    }

    private let device: MTLDevice
    private let parameters: Parameters
    private let globalPipeline: MTLComputePipelineState
    private let stemPipeline: MTLComputePipelineState
    private let globalWeights: MTLBuffer
    private let stemWeights: MTLBuffer
    private let stencil: MTLBuffer
    private let planes: MTLBuffer
    private let playable: MTLBuffer

    @available(macOS 26.0, *)
    init?(device: MTLDevice, sequence: IndexedBoardSequence, convolution: SWConvLayerDesc, global: SWMatMulLayerDesc) {
        let inputs = convolution.inChannels.intValue
        let outputs = convolution.outChannels.intValue
        let globals = global.inChannels.intValue
        guard inputs == 22, outputs > 0, outputs.isMultiple(of: 4),
              globals == 19, global.outChannels.intValue == outputs,
              convolution.convXSize.intValue == 3, convolution.convYSize.intValue == 3,
              convolution.dilationX == 1, convolution.dilationY == 1 else { return nil }
        let weights = UnsafeBufferPointer(start: convolution.weights, count: inputs * outputs * 9).map(Float16.init)
        guard weights.allSatisfy({ $0.isFinite }) else { return nil }
        let active = (0..<inputs).filter { plane in
            (0..<outputs).contains { channel in
                let offset = (channel * inputs + plane) * 9
                return weights[offset..<(offset + 9)].contains { $0 != 0 }
            }
        }
        guard (1...4).contains(active.count) else { return nil }
        var packed: [Float16] = []
        packed.reserveCapacity(9 * active.count * outputs)
        for tap in 0..<9 {
            for plane in active {
                for channel in 0..<outputs { packed.append(weights[(channel * inputs + plane) * 9 + tap]) }
            }
        }
        let width = sequence.width
        let neighbors = sequence.points.flatMap { point in
            (0..<9).map { tap -> Int32 in
                let x = point % width + tap % 3 - 1
                let y = point / width + tap / 3 - 1
                return (0..<width).contains(x) && (0..<width).contains(y) ? Int32(y * width + x) : -1
            }
        }
        let globalWeights = Array(UnsafeBufferPointer(start: global.weights, count: globals * outputs))
        guard let stemWeights = PackedMetalTrunk.upload(device, packed),
              let globalBuffer = PackedMetalTrunk.upload(device, globalWeights),
              let stencil = PackedMetalTrunk.upload(device, neighbors),
              let planes = PackedMetalTrunk.upload(device, active.map(UInt32.init)),
              let playable = PackedMetalTrunk.upload(device, sequence.points.map(UInt32.init)) else { return nil }

        let options = MTLCompileOptions()
        options.mathMode = .safe
        do {
            let library = try device.makeLibrary(source: PackedMetalShaders.stem, options: options)
            guard let global = library.makeFunction(name: "projectStemGlobal") else { return nil }
            let constants = MTLFunctionConstantValues()
            var count = UInt32(active.count)
            constants.setConstantValue(&count, type: .uint, index: 0)
            let stem = try library.makeFunction(name: "packedSparseStem", constantValues: constants)
            globalPipeline = try device.makeComputePipelineState(function: global)
            stemPipeline = try device.makeComputePipelineState(function: stem)
            guard globalPipeline.maxTotalThreadsPerThreadgroup >= 64,
                  stemPipeline.maxTotalThreadsPerThreadgroup >= 64 else { return nil }
        } catch {
            return nil
        }
        self.device = device
        parameters = Parameters(area: UInt32(width * width), points: UInt32(sequence.points.count),
            inputChannels: UInt32(inputs), outputChannels: UInt32(outputs), globalChannels: UInt32(globals))
        self.stemWeights = stemWeights
        self.globalWeights = globalBuffer
        self.stencil = stencil
        self.planes = planes
        self.playable = playable
    }

    func makeBuffers(batch: Int) -> Buffers? {
        guard let spatial = PackedMetalTrunk.scratchBuffer(device,
                  length: batch * Int(parameters.inputChannels * parameters.area) * 4, options: .storageModeShared),
              let global = PackedMetalTrunk.scratchBuffer(device,
                  length: batch * Int(parameters.globalChannels) * 4, options: .storageModeShared),
              let bias = PackedMetalTrunk.scratchBuffer(device,
                  length: batch * Int(parameters.outputChannels) * 4, options: .storageModePrivate)
        else { return nil }
        return Buffers(spatial: spatial, global: global, bias: bias)
    }

    func encode(
        to command: MTLCommandBuffer, buffers: Buffers, spatial: UnsafePointer<Float>, global: UnsafePointer<Float>,
        output: MTLBuffer, mask: MTLBuffer, batch: Int
    ) {
        buffers.spatial.contents().copyMemory(from: spatial,
            byteCount: batch * Int(parameters.inputChannels * parameters.area) * MemoryLayout<Float>.stride)
        buffers.global.contents().copyMemory(from: global,
            byteCount: batch * Int(parameters.globalChannels) * MemoryLayout<Float>.stride)
        let vectors = Int(parameters.outputChannels / 4)
        func dispatch(_ pipeline: MTLComputePipelineState, _ buffers: [MTLBuffer], _ width: Int) {
            let encoder = command.makeComputeCommandEncoder()!
            encoder.setComputePipelineState(pipeline)
            for (index, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: index) }
            var parameters = self.parameters
            encoder.setBytes(&parameters, length: MemoryLayout<Parameters>.stride, index: buffers.count)
            encoder.dispatchThreads(MTLSize(width: width, height: batch, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            encoder.endEncoding()
        }
        dispatch(globalPipeline, [buffers.global, globalWeights, buffers.bias], vectors)
        dispatch(stemPipeline, [buffers.spatial, stemWeights, stencil, planes, buffers.bias, output, playable, mask],
                 Int(parameters.points) * vectors)
    }
}
