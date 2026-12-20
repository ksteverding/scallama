// The pages of a pool scored against the queries of a pass (docs/design.md, "Pages that come
// back"; the rule is `KvOut.shares`, the processor's backend). A page's fingerprint is the
// mean key of each of its eighths, per key head: for page p, eighth m and key head h, the
// `headDim` elements at ((p * 8 + m) * kvHeads + h) * headDim. Three steps, each the same sum
// in the same order every time:
//   - score_pages_*: est[r][h][p] = log Σ_m exp(scale · q[r][h] · mean[p][m][h / group]);
//   - score_normalizer: for each row and head, m = max_p est, z = log Σ_p exp(est - m);
//   - score_sum: worth[p] += Σ_{r,h} exp((est[r][h][p] - m) - z), rows and heads in order.
// Timed alone in `research/experiments/context-paging/score_pages.cu`.

#define EIGHTHS 8
// The queries of a bunch of rows and heads go through a fingerprint at once, each with a sum of
// its own: the fingerprint is read once for a bunch, for one row once.
#define BUNCH 8

// Eight elements of a fingerprint from `at`, which is aligned to them, as floats.
__device__ __forceinline__ void load8(const __half* at, float* to) {
    const uint4 raw = *reinterpret_cast<const uint4*>(at);
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; i++) { const float2 f = __half22float2(h[i]); to[2 * i] = f.x; to[2 * i + 1] = f.y; }
}
__device__ __forceinline__ void load8(const float* at, float* to) {
    const float4 a = *reinterpret_cast<const float4*>(at), b = *reinterpret_cast<const float4*>(at + 4);
    to[0] = a.x; to[1] = a.y; to[2] = a.z; to[3] = a.w; to[4] = b.x; to[5] = b.y; to[6] = b.z; to[7] = b.w;
}

// The dot products of `count` (at most BUNCH) queries in `qs`, `headDim` apart, with the
// `headDim` elements at `mark`, added to `sums`. The width is a multiple of eight; four loads
// of eight are in flight at once where it is a multiple of 32, for one at a time a thread
// would wait for each.
template <typename T>
__device__ __forceinline__ void dots(const float* qs, const T* mark, int headDim, int count, float* sums) {
    int d = 0;
    for (; d + 32 <= headDim; d += 32) {
        float m[4][8];
#pragma unroll
        for (int j = 0; j < 4; j++) load8(mark + d + 8 * j, m[j]);
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int c = 0; c < BUNCH; c++) if (c < count) {
                const float* qg = qs + c * headDim + d + 8 * j;
                const float4 x = *reinterpret_cast<const float4*>(qg), y = *reinterpret_cast<const float4*>(qg + 4);
                sums[c] += x.x * m[j][0] + x.y * m[j][1] + x.z * m[j][2] + x.w * m[j][3] +
                           y.x * m[j][4] + y.y * m[j][5] + y.z * m[j][6] + y.w * m[j][7];
            }
    }
    for (; d < headDim; d += 8) {
        float m[8];
        load8(mark + d, m);
#pragma unroll
        for (int c = 0; c < BUNCH; c++) if (c < count) {
            const float* qg = qs + c * headDim + d;
            const float4 x = *reinterpret_cast<const float4*>(qg), y = *reinterpret_cast<const float4*>(qg + 4);
            sums[c] += x.x * m[0] + x.y * m[1] + x.z * m[2] + x.w * m[3] + y.x * m[4] + y.y * m[5] + y.z * m[6] + y.w * m[7];
        }
    }
}

// A thread takes one eighth of one page (eight threads a page, side by side in a warp); the sum
// over the eighths is three shuffles. A block is a key head (x) and a stretch of
// blockDim.x / 8 pages (y); the queries of the key head's group for every row lie in shared
// memory, where all threads of a warp read the same element at once.
template <typename T>
__device__ void score_pages(const float* q, const T* marks, float* est, int rows, int heads, int kvHeads, int headDim,
                            int pages, float scale) {
    __shared__ __align__(16) float qs[POOL_QUERIES];
    const int group = heads / kvHeads, kh = blockIdx.x;
    const bool packed = headDim % 8 == 0 && (long long)rows * group * headDim <= POOL_QUERIES;
    for (int i = threadIdx.x; packed && i < rows * group * headDim; i += blockDim.x) {
        const int r = i / (group * headDim), rest = i % (group * headDim);
        qs[i] = q[((long long)r * heads + kh * group) * headDim + rest];
    }
    __syncthreads();
    const int eighth = threadIdx.x % EIGHTHS;
    const int p = blockIdx.y * (blockDim.x / EIGHTHS) + threadIdx.x / EIGHTHS;
    // A thread past the last page computes as if it had one, so that the shuffles see every lane.
    const int at = min(p, pages - 1);
    const long long width = (long long)kvHeads * headDim;
    const T* mark = marks + ((long long)at * EIGHTHS + eighth) * width + (long long)kh * headDim;
    for (int first = 0; first < rows * group; first += BUNCH) {
        const int count = min(BUNCH, rows * group - first);
        float sums[BUNCH];
#pragma unroll
        for (int c = 0; c < BUNCH; c++) sums[c] = 0.0f;
        if (packed) dots(qs + first * headDim, mark, headDim, count, sums);
        else {
            // Unaligned fingerprints and groups larger than shared memory use scalar loads.
            for (int c = 0; c < count; c++) {
                const int rg = first + c;
                const long long row = rg / group;
                const float* query = q + (row * heads + kh * group + rg % group) * headDim;
                for (int d = 0; d < headDim; d++) {
                    const float key = mark[d];
                    sums[c] += query[d] * key;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < BUNCH; c++) if (c < count) {
            const float s = CAPPED(sums[c] * scale);
            float most = s;
            for (int o = 1; o < EIGHTHS; o <<= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
            float sum = s == most ? 1.0f : expf(s - most);
            for (int o = 1; o < EIGHTHS; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const int rg = first + c;
            if (eighth == 0 && p < pages) est[((long long)(rg / group) * heads + kh * group + rg % group) * pages + p] = most + logf(sum);
        }
    }
}

extern "C" __global__ void score_pages_f16(const float* q, const __half* marks, float* est, int rows, int heads, int kvHeads,
                                           int headDim, int pages, float scale) {
    score_pages(q, marks, est, rows, heads, kvHeads, headDim, pages, scale);
}

extern "C" __global__ void score_pages_f32(const float* q, const float* marks, float* est, int rows, int heads, int kvHeads,
                                           int headDim, int pages, float scale) {
    score_pages(q, marks, est, rows, heads, kvHeads, headDim, pages, scale);
}

// Keep the maximum apart so adding a small log sum to a large score cannot round it away.
extern "C" __global__ void score_normalizer(const float* est, float2* z, int pages) {
    __shared__ float part[32];
    const float* e = est + (long long)blockIdx.x * pages;
    float most = __int_as_float(0xff800000); // minus infinity
    for (int p = threadIdx.x; p < pages; p += blockDim.x) most = fmaxf(most, e[p]);
    for (int o = WARP / 2; o > 0; o >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
    if (threadIdx.x % WARP == 0) part[threadIdx.x / WARP] = most;
    __syncthreads();
    for (int i = 0; i < blockDim.x / WARP; i++) most = fmaxf(most, part[i]);
    __syncthreads();
    float sum = 0.0f;
    for (int p = threadIdx.x; p < pages; p += blockDim.x) sum += e[p] == most ? 1.0f : expf(e[p] - most);
    sum = warp_sum(sum);
    if (threadIdx.x % WARP == 0) part[threadIdx.x / WARP] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < blockDim.x / WARP; i++) s += part[i];
        z[blockIdx.x] = make_float2(most, logf(s));
    }
}

extern "C" __global__ void score_sum(const float* est, const float2* z, float* worth, int queries, int pages) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pages) return;
    float s = 0.0f;
    for (int i = 0; i < queries; i++) {
        const float e = est[(long long)i * pages + p];
        const float diff = e == z[i].x ? 0.0f : e - z[i].x;
        s += expf(diff - z[i].y);
    }
    worth[p] += s;
}
