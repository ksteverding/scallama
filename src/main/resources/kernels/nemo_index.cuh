// Four index heads of 128 floats. Each score carries an absolute error
// against nemo_scores. Infinity asks for the double calculation.

// Eight lanes per key. Exchange the partial sums for the heads the other
// lane finishes, leaving head (lane % 4) in both halves of the group.
__device__ __forceinline__ float nemo_dot(float a, float b, float c, float d) {
    const bool high = threadIdx.x & 2, odd = threadIdx.x & 1;
    const float even = (high ? c : a) + __shfl_xor_sync(0xffffffffu, high ? a : c, 2);
    const float next = (high ? d : b) + __shfl_xor_sync(0xffffffffu, high ? b : d, 2);
    const float half = (odd ? next : even) + __shfl_xor_sync(0xffffffffu, odd ? even : next, 1);
    return half + __shfl_xor_sync(0xffffffffu, half, 4);
}

// Let u = 2^-24 and F = 2^-126. A square sum has at most 159 operations
// (128 FMAs and 31 adds), depth at most 19. Even flushing subnormals, the
// additive loss is below 512 F (up to 3 F per operation for the two addends
// and the result, amplified by at most (1+u)^19, plus 128 F^2 for inputs).
// Adding 1024 F before the root gives N >= (1-u)^11 ||v|| and N > 2^-59
// for nonzero vectors. Test the raw bits for zero, before any arithmetic.
__device__ __forceinline__ float nemo_norm(float squares, bool nonzero) {
    return nonzero ? __fsqrt_rn(squares + 0x1p-116f) : 0.0f;
}

// For finite inputs even 512 products of three floats fit in double.
// In float, a nonfinite dot or norm survives the sums and forces refinement
// before the positive part can hide it. A zero vector makes both dots zero.
// Otherwise M = N(q) N(k) rounded once cannot underflow, and Cauchy-Schwarz
// gives sum |q_i k_i| <= M/(1-u)^23.
// Flushing subnormal inputs to the dot loses at most sqrt(128) F (||q|| + ||k||),
// below u M by the norm floors. Its 16 FMAs per lane and three exchange steps
// cost ((1+u)^19 - 1) times the absolute sum plus less than 512 F as above.
// The double dot adds less than 2^-45 times the absolute sum. Thus the dots
// differ by less than 21 u M + 512 F, also after taking the positive part.
//
// A term of the final score has five further float roundings (weight product,
// two adds, rounded scale, scale product). With the double operations this
// still costs under 28 u M + 1024 F per head before weighting and scaling,
// plus 32 F overall for flushed results. Allow 32 u M + 2048 F, and 4096 F
// per live head before scaling (> 180 F after). This covers rounding down
// the bound itself through six operations. A dead head is zero in both sums.
__device__ __forceinline__ float2 nemo_estimate(float dot, float magnitude, float w) {
    const float inf = __int_as_float(0x7f800000);
    const float error = __fmaf_rn(0x1p-19f, magnitude, 0x1p-115f);
    const bool dead = w == 0.0f || magnitude == 0.0f || dot <= -error;
    const bool good = isfinite(w) && isfinite(dot) && isfinite(magnitude);
    float score = __fmul_rn(w, fmaxf(0.0f, dot));
    float radius = good ? (dead ? 0.0f : __fmaf_rn(fabsf(w), error, 0x1p-114f)) : inf;
#pragma unroll
    for (int offset = 2; offset; offset >>= 1) {
        score += __shfl_xor_sync(0xffffffffu, score, offset);
        radius += __shfl_xor_sync(0xffffffffu, radius, offset);
    }
    constexpr float scale = 0x1.6a09e6p-5f; // nearest float to 1 / sqrt(512)
    return isfinite(score) && isfinite(radius) ? make_float2(score * scale, radius * scale) : make_float2(0.0f, inf);
}

// Grid (ceil(stride / 16), ceil(rows / 4)), 128 threads. The last visible
// length is stride. A block shares each query across sixteen keys and keeps
// each key in registers for up to four rows, including all four heads.
extern "C" __global__ void nemo_index(const float* queries, const float* keys, const float* weights,
                                     float2* scores, int row0, int pos0, int heads, int dim, int most, int stride) {
    const int tile = blockIdx.y * 4, first = max(tile, most - pos0), end = min(tile + 4, stride - pos0);
    const int base = blockIdx.x * 16;
    if (first >= end || base >= pos0 + end) return;
    const int tid = threadIdx.x, lane = tid % WARP, warp = tid / WARP;
    __shared__ float q[4][4][128], norms[4][4], w[4][4];
    for (int r = 0; r < end - first; ++r) {
        const size_t h = (size_t)(row0 + first + r) * heads + warp;
        float sum = 0.0f;
        unsigned bits = 0;
#pragma unroll
        for (int d = lane; d < 128; d += WARP) {
            const float x = queries[h * dim + d];
            q[r][warp][d] = x;
            bits |= __float_as_uint(x);
            sum = __fmaf_rn(x, x, sum);
        }
        sum = warp_sum(sum);
        const bool nonzero = __any_sync(0xffffffffu, bits << 1);
        if (lane == 0) {
            norms[r][warp] = nemo_norm(sum, nonzero);
            // A flushed weight could multiply a large dot. Refine any
            // subnormal weight, keeping both signs of exact zero.
            const float a = weights[h];
            const unsigned size = __float_as_uint(a) & 0x7fffffffu;
            w[r][warp] = size - 1u < 0x007fffffu ? __int_as_float(0x7f800000) : a;
        }
    }
    const int t = base + tid / 8, part = lane % 8;
    float key[16], sum = 0.0f;
    unsigned bits = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float x = t < pos0 + end ? keys[(size_t)t * dim + 8 * i + part] : 0.0f;
        key[i] = x;
        bits |= __float_as_uint(x);
        sum = __fmaf_rn(x, x, sum);
    }
    for (int offset = 4; offset; offset >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    const unsigned nonzero = __ballot_sync(0xffffffffu, bits << 1);
    const float norm = nemo_norm(sum, (nonzero >> (lane - part)) & 255u);
    __syncthreads();
    for (int r = 0; r < end - first; ++r) {
        float dots[4] = {};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
#pragma unroll
            for (int h = 0; h < 4; ++h) dots[h] = __fmaf_rn(q[r][h][8 * i + part], key[i], dots[h]);
        }
        const float dot = nemo_dot(dots[0], dots[1], dots[2], dots[3]);
        const float2 score = nemo_estimate(dot, norm * norms[r][part % 4], w[r][part % 4]);
        const int row = first + r;
        if (part == 0 && t <= pos0 + row) scores[(size_t)row * stride + t] = score;
    }
}
