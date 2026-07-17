#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void affineSilu(device const float* src [[buffer(0)]],
                       device const float* affine [[buffer(1)]],
                       device const float* mask [[buffer(2)]],
                       device half* dst [[buffer(3)]],
                       constant uint& channels [[buffer(4)]],
                       uint i [[thread_position_in_grid]]) {
    uint c = i % channels;
    float x = src[i] * affine[c] + affine[channels + c];
    dst[i] = mask[i / channels] == 0 ? half(0) : half(x / (1 + exp(-x)));
}

kernel void widen(device const half* src [[buffer(0)]], device float* dst [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    dst[i] = float(src[i]);
}

kernel void rmsNorm(device const float* src [[buffer(0)]],
                    device const float* weights [[buffer(1)]],
                    device const float* mask [[buffer(2)]],
                    device half* dst [[buffer(3)]],
                    constant float& epsilon [[buffer(4)]],
                    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint columnsPerLane = INNER_CHANNELS / 32;
    const uint i = row * INNER_CHANNELS + lane;
    float x[columnsPerLane];
    float sum = 0;
    #pragma clang loop unroll(full)
    for (uint c = 0; c < columnsPerLane; ++c) {
        x[c] = src[i + 32*c];
        sum += x[c] * x[c];
    }
    const float gain = mask[row] == 0 ? 0 : rsqrt(simd_sum(sum) * (1.0f / INNER_CHANNELS) + epsilon);
    #pragma clang loop unroll(full)
    for (uint c = 0; c < columnsPerLane; ++c)
        dst[i + 32*c] = half(x[c] * gain * weights[lane + 32*c]);
}

kernel void gather(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                   constant uint& points [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint c = i % TRUNK_CHANNELS, p = i / TRUNK_CHANNELS % points;
    const uint b = i / (TRUNK_CHANNELS * points);
    dst[i] = src[(b*TRUNK_CHANNELS+c)*points+p];
}

kernel void makeMask(device const float* src [[buffer(0)]], device half* dst [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    dst[i] = src[i] != 0 ? half(0) : -INFINITY;
}

kernel void graphMaskRows(device const float* mask [[buffer(0)]],
                          device const uint* geometryPoints [[buffer(1)]],
                          device uint* geometry [[buffer(2)]],
                          constant uint& points [[buffer(3)]], constant uint& geometries [[buffer(4)]],
                          uint batch [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint valid = 0;
    for (uint i = lane; i < points; i += 32) valid += uint(mask[batch*points+i] != 0);
    const uint count = simd_sum(valid);
    if (lane == 0) {
        uint selected = geometries - 1;
        for (uint j = 0; j + 1 < geometries; ++j) {
            if (count == geometryPoints[j]) selected = j;
        }
        geometry[batch] = selected;
    }
}

kernel void graphMask(device const float* mask [[buffer(0)]], device const uint* geometry [[buffer(1)]],
                      device const half* bias [[buffer(2)]], device half* result [[buffer(3)]],
                      constant uint& points [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint stride = (INNER_CHANNELS / HEAD_SIZE) * points * points;
    const uint batch = i / stride;
    const uint key = i % points;
    result[i] = mask[batch * points + key] != 0 ? bias[geometry[batch] * stride + i % stride] : -INFINITY;
}

constant bool rotateQK [[function_constant(0)]];

template<int Tile, int Groups>
void up_swiglu(device half* x, device half* w, device half* hidden, uint rows, uint2 group) {
    const int r = int(group.y) * Tile, c = int(group.x) * Tile;
    const int m = min(Tile, int(rows) - r);
    const int n = min(Tile, FFN_CHANNELS - c);
    auto a = tensor(x + r * INNER_CHANNELS, dextents<int, 2>{INNER_CHANNELS, m}, array<int, 2>{1, INNER_CHANNELS});
    auto b = tensor(w + c, dextents<int, 2>{n, INNER_CHANNELS}, array<int, 2>{1, 2 * FFN_CHANNELS});
    auto g = tensor(w + c + FFN_CHANNELS, dextents<int, 2>{n, INNER_CHANNELS}, array<int, 2>{1, 2 * FFN_CHANNELS});
    auto d = tensor(hidden + r * FFN_CHANNELS + c, dextents<int, 2>{n, m}, array<int, 2>{1, FFN_CHANNELS});
    constexpr auto descriptor = matmul2d_descriptor(Tile, Tile);
    matmul2d<descriptor, execution_simdgroups<Groups>> op;
    auto up = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), half>();
    auto gate = op.template get_destination_cooperative_tensor<decltype(a), decltype(g), half>();
    op.run(a, b, up);
    op.run(a, g, gate);
    for (uint i = 0; i < up.get_capacity(); ++i) {
        if (!up.is_valid_element(i)) continue;
        float u = float(up[i]);
        up[i] = half(u * (1.0f / (1.0f + exp(-u))) * float(gate[i]));
    }
    up.store(d);
}

template<int Tile, int Groups>
void down_residual(device half* hidden, device half* w, device float* skip,
                   device float* mask, device float* out, uint rows, uint2 group) {
    const int r = int(group.y) * Tile, c = int(group.x) * Tile;
    const int m = min(Tile, int(rows) - r);
    const int n = min(Tile, INNER_CHANNELS - c);
    auto a = tensor(hidden + r * FFN_CHANNELS, dextents<int, 2>{FFN_CHANNELS, m}, array<int, 2>{1, FFN_CHANNELS});
    auto b = tensor(w + c, dextents<int, 2>{n, FFN_CHANNELS}, array<int, 2>{1, INNER_CHANNELS});
    auto s = tensor(skip + r * INNER_CHANNELS + c, dextents<int, 2>{n, m}, array<int, 2>{1, INNER_CHANNELS});
    auto d = tensor(out + r * INNER_CHANNELS + c, dextents<int, 2>{n, m}, array<int, 2>{1, INNER_CHANNELS});
    constexpr auto descriptor = matmul2d_descriptor(Tile, Tile);
    matmul2d<descriptor, execution_simdgroups<Groups>> op;
    auto prod = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    auto skipTile = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, prod);
    skipTile.load(s);
    for (uint i = 0; i < prod.get_capacity(); ++i) {
        if (!prod.is_valid_element(i)) continue;
        const auto index = prod.get_multidimensional_index(i);
        if (index[0] < n && index[1] < m)
            prod[i] = mask[r + index[1]] != 0 ? skipTile[i] + float(half(prod[i])) : skipTile[i];
    }
    prod.store(d);
}

#define KERNELS(TILE, GROUPS, SUFFIX) \
kernel void up_##SUFFIX(device half* x [[buffer(0)]], device half* w [[buffer(1)]], \
                        device half* hidden [[buffer(2)]], constant uint& rows [[buffer(3)]], \
                        uint2 group [[threadgroup_position_in_grid]]) { \
    up_swiglu<TILE, GROUPS>(x, w, hidden, rows, group); \
} \
kernel void down_##SUFFIX(device half* hidden [[buffer(0)]], device half* w [[buffer(1)]], \
                          device float* skip [[buffer(2)]], device float* mask [[buffer(3)]], \
                          device float* out [[buffer(4)]], constant uint& rows [[buffer(5)]], \
                          uint2 group [[threadgroup_position_in_grid]]) { \
    down_residual<TILE, GROUPS>(hidden, w, skip, mask, out, rows, group); \
}

KERNELS(32, 1, t32)
KERNELS(64, 4, t64)

template<int Tile, int Groups, int Columns, bool Masked>
void project_residual(device half* input, device half* weight, device float* skip, device float* mask,
                      device float* output, uint rows, uint2 group) {
    const int firstRow = int(group.y) * Tile;
    const int firstColumn = int(group.x) * Tile;
    const int rowCount = min(Tile, int(rows) - firstRow);
    const int columnCount = min(Tile, Columns - firstColumn);
    auto a = tensor(input + firstRow * INNER_CHANNELS, dextents<int, 2>{INNER_CHANNELS, rowCount},
                    array<int, 2>{1, INNER_CHANNELS});
    auto w = tensor(weight + firstColumn, dextents<int, 2>{columnCount, INNER_CHANNELS}, array<int, 2>{1, Columns});
    auto s = tensor(skip + firstRow * Columns + firstColumn,
                    dextents<int, 2>{columnCount, rowCount}, array<int, 2>{1, Columns});
    auto d = tensor(output + firstRow * Columns + firstColumn,
                    dextents<int, 2>{columnCount, rowCount}, array<int, 2>{1, Columns});
    constexpr auto descriptor = matmul2d_descriptor(Tile, Tile);
    matmul2d<descriptor, execution_simdgroups<Groups>> op;
    auto product = op.template get_destination_cooperative_tensor<decltype(a), decltype(w), float>();
    auto residual = op.template get_destination_cooperative_tensor<decltype(a), decltype(w), float>();
    op.run(a, w, product);
    residual.load(s);
    for (uint i = 0; i < product.get_capacity(); ++i) {
        if (!product.is_valid_element(i)) continue;
        const auto index = product.get_multidimensional_index(i);
        if (index[0] >= columnCount || index[1] >= rowCount) continue;
        product[i] = !Masked || mask[firstRow + index[1]] != 0
            ? residual[i] + float(half(product[i]))
            : residual[i];
    }
    product.store(d);
}

template<int Tile, int Groups>
void project_qkv(device half* input, device half* weight, device const float2* phases,
                 device half2* query, device half2* key, device half2* value,
                 uint rows, uint points, uint2 group) {
    constexpr int pairs = INNER_CHANNELS / 2;
    constexpr int tilesPerProjection = (pairs + Tile - 1) / Tile;
    constexpr int headPairs = HEAD_SIZE / 2;
    constexpr int heads = INNER_CHANNELS / HEAD_SIZE;
    const int firstRow = int(group.y) * Tile;
    const int projection = int(group.x) / tilesPerProjection;
    const int firstPair = int(group.x) % tilesPerProjection * Tile;
    const int firstColumn = projection * pairs + firstPair;
    const int rowCount = min(Tile, int(rows) - firstRow);
    const int columnCount = min(Tile, pairs - firstPair);
    auto a = tensor(input + firstRow * INNER_CHANNELS, dextents<int, 2>{INNER_CHANNELS, rowCount},
                    array<int, 2>{1, INNER_CHANNELS});
    auto even = tensor(weight + firstColumn, dextents<int, 2>{columnCount, INNER_CHANNELS},
                       array<int, 2>{1, 3 * INNER_CHANNELS});
    auto odd = tensor(weight + firstColumn + 3 * pairs, dextents<int, 2>{columnCount, INNER_CHANNELS},
                      array<int, 2>{1, 3 * INNER_CHANNELS});
    constexpr auto descriptor = matmul2d_descriptor(Tile, Tile);
    matmul2d<descriptor, execution_simdgroups<Groups>> op;
    auto evenResult = op.template get_destination_cooperative_tensor<decltype(a), decltype(even), half>();
    auto oddResult = op.template get_destination_cooperative_tensor<decltype(a), decltype(odd), half>();
    op.run(a, even, evenResult);
    op.run(a, odd, oddResult);
    device half2* output = projection == 0 ? query : projection == 1 ? key : value;
    for (uint i = 0; i < evenResult.get_capacity(); ++i) {
        if (!evenResult.is_valid_element(i)) continue;
        const auto index = evenResult.get_multidimensional_index(i);
        if (index[0] >= columnCount || index[1] >= rowCount) continue;
        const uint row = firstRow + index[1];
        const uint pair = firstPair + index[0];
        const uint point = row % points, batch = row / points;
        const uint dest = ((batch * heads + pair / headPairs) * points + point) * headPairs + pair % headPairs;
        const half2 result = half2(evenResult[i], oddResult[i]);
        if (projection == 2 || !rotateQK) {
            output[dest] = result;
        } else {
            const float2 x = float2(result);
            const float2 phase = phases[point * pairs + pair];
            output[dest] = half2(x * phase.x + float2(-x.y, x.x) * phase.y);
        }
    }
}

#define PROJECTION_RESIDUAL_KERNEL(TILE, GROUPS, SUFFIX, COLUMNS, MASKED, NAME) \
kernel void NAME##_##SUFFIX(device half* x [[buffer(0)]], device half* w [[buffer(1)]], \
    device float* skip [[buffer(2)]], device float* mask [[buffer(3)]], device float* output [[buffer(4)]], \
    constant uint& rows [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]]) { \
    project_residual<TILE, GROUPS, COLUMNS, MASKED>(x, w, skip, mask, output, rows, group); \
}

#define PROJECTION_QKV_KERNEL(TILE, GROUPS, SUFFIX) \
kernel void qkv_##SUFFIX(device half* x [[buffer(0)]], device half* w [[buffer(1)]], \
    device const float2* phases [[buffer(2)]], device half2* query [[buffer(3)]], \
    device half2* key [[buffer(4)]], device half2* value [[buffer(5)]], constant uint& points [[buffer(6)]], \
    constant uint& rows [[buffer(7)]], uint2 group [[threadgroup_position_in_grid]]) { \
    project_qkv<TILE, GROUPS>(x, w, phases, query, key, value, rows, points, group); \
}

PROJECTION_RESIDUAL_KERNEL(32, 1, t32, INNER_CHANNELS, true, attentionProjection)
PROJECTION_RESIDUAL_KERNEL(64, 4, t64, INNER_CHANNELS, true, attentionProjection)
PROJECTION_RESIDUAL_KERNEL(32, 1, t32, TRUNK_CHANNELS, false, blockProjection)
PROJECTION_RESIDUAL_KERNEL(64, 4, t64, TRUNK_CHANNELS, false, blockProjection)
PROJECTION_QKV_KERNEL(32, 1, t32)
PROJECTION_QKV_KERNEL(64, 4, t64)
