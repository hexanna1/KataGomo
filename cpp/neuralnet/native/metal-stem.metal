#include <metal_stdlib>
using namespace metal;

constant uint activePlaneCount [[function_constant(0)]];

struct StemParameters {
    uint area;
    uint points;
    uint inputChannels;
    uint outputChannels;
    uint globalChannels;
};

kernel void projectStemGlobal(
    device const float* features [[buffer(0)]],
    device const float4* weights [[buffer(1)]],
    device float4* bias [[buffer(2)]],
    constant StemParameters& p [[buffer(3)]],
    uint2 id [[thread_position_in_grid]]) {
    const uint vectors = p.outputChannels / 4;
    const uint channel = id.x;
    if (channel >= vectors) return;
    float4 sum = 0;
    for (uint input = 0; input < p.globalChannels; ++input) {
        const float feature = features[id.y * p.globalChannels + input];
        sum = fma(feature, weights[input * vectors + channel], sum);
    }
    bias[id.y * vectors + channel] = sum;
}

kernel void packedSparseStem(
    device const float* spatial [[buffer(0)]],
    device const half4* weights [[buffer(1)]],
    device const int* stencil [[buffer(2)]],
    device const uint* planes [[buffer(3)]],
    device const float4* globalBias [[buffer(4)]],
    device float* output [[buffer(5)]],
    device const uint* playable [[buffer(6)]],
    device float* mask [[buffer(7)]],
    constant StemParameters& p [[buffer(8)]],
    uint2 id [[thread_position_in_grid]]) {
    const uint vectors = p.outputChannels / 4;
    if (id.x >= p.points * vectors) return;
    const uint point = id.x / vectors;
    const uint channel = id.x % vectors;
    const uint spatialBase = id.y * p.inputChannels * p.area;
    if (channel == 0) mask[id.y * p.points + point] = spatial[spatialBase + playable[point]];
    float4 sum = 0;
    for (uint tap = 0; tap < 9; ++tap) {
        const int neighbor = stencil[point * 9 + tap];
        if (neighbor < 0) continue;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < activePlaneCount; ++i) {
            const float feature = float(half(spatial[spatialBase + planes[i] * p.area + neighbor]));
            if (feature == 0) continue;
            const float4 weight = float4(weights[(tap * activePlaneCount + i) * vectors + channel]);
            if (feature == 1) sum += weight;
            else sum = fma(feature, weight, sum);
        }
    }

    // MPSGraph's FP16 convolution operands accumulate into the FP32 consumer.
    const float4 result = sum + globalBias[id.y * vectors + channel];
    reinterpret_cast<device float4*>(output)[id.y * p.points * vectors + id.x] = result;
}
