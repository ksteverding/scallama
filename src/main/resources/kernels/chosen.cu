// Attention that reads chosen blocks of a sequence (Qwen4's indexer, Backend.chooseBlocks and
// attendChosen). The arithmetic is that of backend/CpuBlocks.scala, which these kernels are
// checked against, and follows llama.cpp (MIT License); see NOTICE.

#include "chosen_exact.cuh"

#ifndef CHOSEN_CELLS
#define CHOSEN_CELLS 2052 // the most rows a row reads: its chosen blocks and its own unfinished block
#endif

__device__ __forceinline__ int block_count(int v, int* partial) {
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (threadIdx.x % WARP == 0) partial[threadIdx.x / WARP] = v;
    __syncthreads();
    int s = 0;
    for (int i = 0; i < blockDim.x / WARP; i++) s += partial[i];
    __syncthreads();
    return s;
}

// The positive part of a dot product, with NaN kept: the processor's `Math.max(0.0, x)` is
// NaN for a NaN dot, where `fmaxf` would take 0.
__device__ __forceinline__ float positive(float dot) { return dot == dot ? fmaxf(dot, 0.0f) : dot; }

// A block's score in double, for a sum the card's float cannot hold: the slow path of
// block_scores. The processor sums in double (`CpuBlocks.choose`), so a float sum that
// overflows where the double one cancels must not change the block a row chooses.
__device__ __noinline__ float block_score_double(const float* q, const float* key, int heads, int dim) {
    double sum = 0.0;
    for (int h = 0; h < heads; h++) {
        double dot = 0.0;
        for (int d = 0; d < dim; d++) dot += (double)q[h * dim + d] * (double)key[d];
        sum += dot == dot ? fmax(dot, 0.0) : dot;
    }
    return (float)sum;
}

// The mean of the raw keys of each of the blocks `first` onwards: one thread per value.
extern "C" __global__ void block_mean(const float* raw, float* out, size_t elems, int first, int block, int dim) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elems) return;
    const size_t b = first + i / dim, c = i % dim;
    float sum = 0.0f;
    for (int m = 0; m < block; m++) sum += raw[(b * block + m) * dim + c];
    if (sum == sum && isfinite(sum)) {
        out[i] = sum / (float)block;
    } else {
        double exact = 0.0;
        for (int m = 0; m < block; m++) exact += (double)raw[(b * block + m) * dim + c];
        out[i] = (float)(exact / block);
    }
}

// The score of every visible block for every row that has more of them than it reads: the
// sum over the heads of the positive part of query . key. One thread per row and block:
// grid = (blocks of the widest row / blockDim, rows); `stride` scores a row.
// A model's indexer has four heads (Qwen4): the thread reads the key row once as float4 and
// keeps four sums, where the general path below reads the row once per head.
extern "C" __global__ void block_scores(const float* __restrict__ queries, const float* __restrict__ pooled, float* __restrict__ scores,
                                         int row0, int pos0, int heads, int dim, int most, int block, int stride) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    const int visible = (pos0 + blockIdx.y + 1) / block;
    if (b >= visible || visible <= most) return;
    const float* q = queries + (size_t)(row0 + blockIdx.y) * heads * dim;
    const float* key = pooled + (size_t)b * dim;
    float sum;
    bool exact;
    if (heads == 4 && dim % 4 == 0) {
        const float4* qv = (const float4*)q;
        const float4* k4 = (const float4*)key;
        const int n4 = dim / 4;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll 4
        for (int d = 0; d < n4; d++) {
            const float4 k = k4[d];
            const float4 a = qv[d], b1 = qv[n4 + d], c = qv[2 * n4 + d], e = qv[3 * n4 + d];
            s0 += a.x * k.x + a.y * k.y + a.z * k.z + a.w * k.w;
            s1 += b1.x * k.x + b1.y * k.y + b1.z * k.z + b1.w * k.w;
            s2 += c.x * k.x + c.y * k.y + c.z * k.z + c.w * k.w;
            s3 += e.x * k.x + e.y * k.y + e.z * k.z + e.w * k.w;
        }
        // Each head's dot is checked before its negative part is dropped: a -Inf that later
        // finite terms would cancel must take the double sum, not become 0.
        exact = !(isfinite(s0) && isfinite(s1) && isfinite(s2) && isfinite(s3));
        sum = exact ? 0.0f : fmaxf(s0, 0.0f) + fmaxf(s1, 0.0f) + fmaxf(s2, 0.0f) + fmaxf(s3, 0.0f);
    } else {
        sum = 0.0f;
        exact = false;
        for (int h = 0; h < heads; h++) {
            float dot = 0.0f;
            for (int d = 0; d < dim; d++) dot += q[h * dim + d] * key[d];
            exact = exact || !isfinite(dot);
            sum += positive(dot);
        }
    }
    if (exact || !isfinite(sum)) sum = block_score_double(q, key, heads, dim);
    scores[(size_t)blockIdx.y * stride + b] = sum;
}

// Scores are nonnegative. Give either zero the same key, with one
// smaller key for the NaNs that fill any remaining places.
__device__ __forceinline__ unsigned block_key(float score) {
    return score == score ? __float_as_uint(fabsf(score)) + 1u : 0u;
}

// Exclusive count within a tile and total across its warps. Every thread
// participates, including the tail of the last tile.
__device__ __forceinline__ int block_prefix(bool keep, int* partial, int& total) {
    const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP;
    const unsigned mask = __ballot_sync(0xffffffffu, keep);
    if (lane == 0) partial[warp] = __popc(mask);
    __syncthreads();
    int before = __popc(mask & ((1u << lane) - 1));
    total = 0;
    for (int w = 0; w < blockDim.x / WARP; w++) {
        if (w < warp) before += partial[w];
        total += partial[w];
    }
    __syncthreads();
    return before;
}

// Blocks in position order, -1 where there are fewer. Equal scores prefer
// the earlier block. The order also fixes the reduction in attend_chosen.
// grid = rows, blockDim in whole warps, at most 1024.
extern "C" __global__ void block_choose(const float* scores, float* chosen, int row0, int pos0, int most, int block, int stride) {
    __shared__ int partial[32];
    const int tid = threadIdx.x, B = blockDim.x;
    const int row = row0 + blockIdx.x, visible = (pos0 + blockIdx.x + 1) / block;
    float* out = chosen + (size_t)row * most;
    if (visible <= most) {
        for (int k = tid; k < most; k += B) out[k] = k < visible ? (float)k : -1.0f;
        return;
    }
    const float* s = scores + (size_t)blockIdx.x * stride;
    // Find the largest key reached by at least most scores. A row of up
    // to B blocks keeps one key per thread throughout the search.
    const unsigned first = tid < visible ? block_key(s[tid]) : 0;
    unsigned threshold = 0;
    int above = 0;
    for (int bit = 30; bit >= 0; bit--) {
        const unsigned candidate = threshold | (1u << bit);
        int reach = first >= candidate;
        if (visible <= B) {
            reach = __syncthreads_count(reach);
        } else {
            for (int b = B + tid; b < visible; b += B) reach += block_key(s[b]) >= candidate;
            reach = block_count(reach, partial);
        }
        if (reach >= most) threshold = candidate;
        else above = reach; // last rejected candidate is the final threshold + 1
    }
    // Keep the first (most - above) ties. Compact in two scans so the
    // placement of an earlier block never depends on which warp runs first.
    int ties = 0, written = 0;
    for (int base = 0; base < visible && written < most; base += B) {
        const int b = base + tid;
        const unsigned key = base == 0 ? first : b < visible ? block_key(s[b]) : 0;
        const bool tied = b < visible && key == threshold;
        int same, count;
        const int before = block_prefix(tied, partial, same);
        const bool keep = key > threshold || (tied && ties + before < most - above);
        const int pos = block_prefix(keep, partial, count);
        if (keep) out[written + pos] = (float)b;
        ties += same;
        written += count;
    }
}

// A probability below the smallest normal float can round to zero before
// multiplying a large value. Only the float cache can turn a probability
// rounded to zero into a normal float in a single product (even Q8 values
// are bounded by 128 * 65504). The merge handles sums of many products.
#define CHOSEN_MIN_WEIGHT 0x1p-126f

// The exact cache holds a row of `width` floats per position.
struct FloatRows {
    static constexpr bool wideValues = true;
    const float* p;
    int width;
    __device__ __forceinline__ float operator()(int cell, int i) const { return p[(size_t)cell * width + i]; }
};

// A row of keys or values in halves, `width` of them a position.
struct HalfRows {
    static constexpr bool wideValues = false;
    const __half* p;
    int width;
    __device__ __forceinline__ float operator()(int cell, int i) const { return __half2float(p[(size_t)cell * width + i]); }
};

// The same in 8 bits: a position's row is `bytes` long, blocks of 32 values each after the half
// that scales them, as kv_q8_pack.cuh writes them.
struct Q8Rows {
    static constexpr bool wideValues = false;
    const unsigned char* p;
    int bytes;
    __device__ __forceinline__ float operator()(int cell, int i) const {
        const unsigned char* b = p + (size_t)cell * bytes + (i / 32) * 34;
        return __half2float(__ushort_as_half((unsigned short)(b[0] | (b[1] << 8)))) * (float)(signed char)b[2 + i % 32];
    }
};

// Attention of one head of one row over the rows of its chosen blocks and of its own
// unfinished block, in `slices` parts and a merge. A part takes a stretch of the rows a head
// reads and leaves, in `parts`, the largest score it met, the sum of its weights relative to
// that, and its weighted sum of values: headDim + 2 numbers.
// grid = (heads * slices, rows), blockDim in whole warps, at least headDim and at most 1024.
// `keys` and `values` read a position in the format in which it was stored. The
// threads share the rows for the scores; for the values, each of blockDim / headDim groups
// of threads takes every such row, one thread per value of the head.
template <typename Rows>
__device__ __forceinline__ void attend_chosen(const float* q, Rows keys, Rows values, float* parts, const float* chosen,
                                              int row0, int pos0, int heads, int kvHeads, int headDim, float scale,
                                              int most, int block, int slices) {
    __shared__ float s[CHOSEN_CELLS];
    __shared__ int cells[CHOSEN_CELLS];
    __shared__ float partial[32];
    __shared__ __align__(8) float sums[1024];
    const int tid = threadIdx.x, B = blockDim.x;
    const int row = row0 + blockIdx.y, head = blockIdx.x / slices, slice = blockIdx.x % slices, last = pos0 + blockIdx.y;
    const int visible = (last + 1) / block, picked = min(visible, most) * block;
    const int all = picked + (last + 1 - visible * block);
    const int from = (int)((size_t)all * slice / slices), count = (int)((size_t)all * (slice + 1) / slices) - from;
    const float* list = chosen + (size_t)row * most;
    const size_t at = ((size_t)row * heads + head) * headDim;
    const int kv = head / (heads / kvHeads) * headDim;
    float* part = parts + (((size_t)blockIdx.y * heads + head) * slices + slice) * (headDim + 2);
    // Each warp scores a key. Adjacent lanes read adjacent components,
    // including the signed bytes of a packed cache row.
    const int lane = tid % WARP;
    // A negative overflow can disappear in the maximum, even when later terms
    // of the dot would have made this key the winner in double.
    bool retry = false;
    float top = -3.402823466e38f;
    for (int i = tid / WARP; i < count; i += B / WARP) {
        const int c = from + i;
        const int cell = c < picked ? (int)list[c / block] * block + c % block : visible * block + (c - picked);
        float dot = 0.0f;
        for (int d = lane; d < headDim; d += WARP) dot += q[at + d] * keys(cell, kv + d);
        const float score = warp_sum(dot) * scale;
        if (lane == 0) {
            cells[i] = cell;
            s[i] = score;
            retry |= !isfinite(score);
            top = fmaxf(top, score);
        }
    }
    top = block_max(top, partial);
    float sum = 0.0f;
    for (int i = tid; i < count; i += B) {
        s[i] = expf(s[i] - top);
        if constexpr (Rows::wideValues) retry |= s[i] < CHOSEN_MIN_WEIGHT;
        sum += s[i];
    }
    sum = block_sum(sum, partial);
    const int groups = B / headDim, d = tid % headDim, group = tid / headDim;
    float acc = 0.0f;
    if (group < groups)
        for (int i = group; i < count; i += groups) acc += s[i] * values(cells[i], kv + d);
    sums[tid] = acc;
    __syncthreads();
    if (group == 0) {
        for (int g = 1; g < groups; g++) acc += sums[g * headDim + d];
        part[2 + d] = acc;
    }
    if (tid == 0) {
        part[0] = top;
        part[1] = sum;
    }
    // Past the float range: the head in double (chosen_exact.cuh).
    if (__syncthreads_or(retry || !isfinite(sum) || (group == 0 && !isfinite(acc))) &&
        attend_exact(q + at, keys, values, list, picked, visible, block, all, kv, headDim, scale, reinterpret_cast<double*>(sums), part + 2) &&
        tid == 0) {
        part[0] = 0.0f;
        part[1] = CHOSEN_DONE;
    }
}

extern "C" __global__ void __launch_bounds__(1024) attend_chosen_f16(const float* q, const __half* keys, const __half* values, float* parts, const float* chosen,
                                             int row0, int pos0, int heads, int kvHeads, int headDim, int width, float scale,
                                             int most, int block, int slices) {
    attend_chosen(q, HalfRows{keys, width}, HalfRows{values, width}, parts, chosen, row0, pos0, heads, kvHeads, headDim, scale, most, block, slices);
}

extern "C" __global__ void __launch_bounds__(1024) attend_chosen_f32(const float* q, const float* keys, const float* values, float* parts, const float* chosen,
                                             int row0, int pos0, int heads, int kvHeads, int headDim, int width, float scale,
                                             int most, int block, int slices) {
    attend_chosen(q, FloatRows{keys, width}, FloatRows{values, width}, parts, chosen, row0, pos0, heads, kvHeads, headDim, scale, most, block, slices);
}

extern "C" __global__ void __launch_bounds__(1024) attend_chosen_q8(const float* q, const unsigned char* keys, const unsigned char* values, float* parts, const float* chosen,
                                             int row0, int pos0, int heads, int kvHeads, int headDim, int bytes, float scale,
                                             int most, int block, int slices) {
    attend_chosen(q, Q8Rows{keys, bytes}, Q8Rows{values, bytes}, parts, chosen, row0, pos0, heads, kvHeads, headDim, scale, most, block, slices);
}

#ifdef CHOSEN_GROUP
#define CHOSEN_TILE 32
// Each thread flags its own exceptional scores, weights and weighted sums.
// A word holds 32 query heads of a key head. Vote once on the ordinary
// path, then only on a retry agree on the heads to redo in double.
// The block's key tile serves as scratch.
#define CHOSEN_WRONG_WORDS ((CHOSEN_GROUP + 31) / 32)
template <typename Rows>
__device__ __forceinline__ void chosen_heads_exact(const unsigned* wrong, const float* q, Rows keys, Rows values, float* parts, const float* list,
                                                   int row, int heads, int head0, int kv, int slice, int slices, int picked, int visible,
                                                   int block, int all, float scale, float* kt) {
    unsigned any = 0;
#pragma unroll
    for (int i = 0; i < CHOSEN_WRONG_WORDS; i++) any |= wrong[i];
    if (!__syncthreads_or(any != 0)) return;
    for (int g = 0; g < CHOSEN_GROUP; g++) {
        if (!__syncthreads_or((wrong[g >> 5] >> (g & 31)) & 1u)) continue;
        float* part = parts + (((size_t)blockIdx.y * heads + head0 + g) * slices + slice) * (CHOSEN_WIDTH + 2);
        const float* qh = q + ((size_t)row * heads + head0 + g) * CHOSEN_WIDTH;
        if (attend_exact(qh, keys, values, list, picked, visible, block, all, kv, CHOSEN_WIDTH, scale, reinterpret_cast<double*>(kt), part + 2) &&
            threadIdx.x == 0) {
            part[0] = 0.0f;
            part[1] = CHOSEN_DONE;
        }
    }
}
// The same parts as attend_chosen_f16, for all CHOSEN_GROUP query heads of one key head at
// once: each row of keys and values is read once for all of them. The keys of CHOSEN_TILE
// cells at a time come into shared memory, each thread scores a head against a cell, a warp
// per head keeps a running largest score and sum, and each thread keeps one value of every
// head's weighted sum. grid = (kvHeads * slices, rows), blockDim = CHOSEN_WIDTH (the width of
// a head, a multiple of 4) in whole warps, at most 1024; threads beyond the width only load
// and score.
template <typename Rows>
__device__ __forceinline__ void attend_heads(const float* q, Rows keys, Rows values, float* parts, const float* chosen,
                                             int row0, int pos0, int heads, int kvHeads, float scale, int most, int block, int slices) {
    const int G = CHOSEN_GROUP, D = CHOSEN_WIDTH, T = CHOSEN_TILE, K = CHOSEN_WIDTH + 4; // a padded row of keys reads without bank conflicts
    __shared__ __align__(16) float qs[G * D];
    __shared__ __align__(16) float kt[T * K];
    __shared__ float weights[G * T];
    __shared__ float top[G], sum[G], rescale[G];
    __shared__ int cells[T];
    const int tid = threadIdx.x, B = blockDim.x, lane = tid % WARP, warp = tid / WARP, warps = B / WARP;
    const int kvHead = blockIdx.x / slices, slice = blockIdx.x % slices, row = row0 + blockIdx.y, last = pos0 + blockIdx.y;
    const int visible = (last + 1) / block, picked = min(visible, most) * block;
    const int all = picked + (last + 1 - visible * block);
    const int from = (int)((size_t)all * slice / slices), count = (int)((size_t)all * (slice + 1) / slices) - from;
    const float* list = chosen + (size_t)row * most;
    const int kv = kvHead * D, head0 = kvHead * G;
    for (int e = tid; e < G * D; e += B) qs[e] = q[((size_t)row * heads + head0) * D + e] * scale;
    for (int g = tid; g < G; g += B) {
        top[g] = -3.402823466e38f;
        sum[g] = 0.0f;
    }
    float acc[G];
#pragma unroll
    for (int g = 0; g < G; g++) acc[g] = 0.0f;
    unsigned wrong[CHOSEN_WRONG_WORDS] = {};
    for (int t0 = 0; t0 < count; t0 += T) {
        const int n = min(T, count - t0);
        __syncthreads();
        if (tid < n) {
            const int c = from + t0 + tid;
            cells[tid] = c < picked ? (int)list[c / block] * block + c % block : visible * block + (c - picked);
        }
        __syncthreads();
        for (int e = tid; e < n * D; e += B) kt[(e / D) * K + e % D] = keys(cells[e / D], kv + e % D);
        __syncthreads();
        for (int p = tid; p < G * T; p += B) {
            const int g = p / T, c = p % T;
            float dot = -3.402823466e38f;
            if (c < n) {
                const float4* k = (const float4*)(kt + c * K);
                const float4* x = (const float4*)(qs + g * D);
                dot = 0.0f;
#pragma unroll 8
                for (int d = 0; d < D / 4; d++) {
                    const float4 a = x[d], b = k[d];
                    dot += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
            }
            weights[p] = dot;
        }
        __syncthreads();
        for (int g = warp; g < G; g += warps) {
            const float score = lane < n ? weights[g * T + lane] : -3.402823466e38f;
            wrong[g >> 5] |= (unsigned)!isfinite(score) << (g & 31);
            float most_ = score;
            for (int o = WARP / 2; o > 0; o >>= 1) most_ = fmaxf(most_, __shfl_xor_sync(0xffffffffu, most_, o));
            const float before = top[g], now = fmaxf(before, most_);
            const float w = lane < n ? expf(score - now) : 0.0f;
            if constexpr (Rows::wideValues) wrong[g >> 5] |= (unsigned)(lane < n && w < CHOSEN_MIN_WEIGHT) << (g & 31);
            float total = w;
            for (int o = WARP / 2; o > 0; o >>= 1) total += __shfl_xor_sync(0xffffffffu, total, o);
            weights[g * T + lane] = w;
            __syncwarp();
            if (lane == 0) {
                const float by = expf(before - now);
                // The first tile has no preceding values to rescale.
                if constexpr (Rows::wideValues) wrong[g >> 5] |= (unsigned)(t0 > 0 && by < CHOSEN_MIN_WEIGHT) << (g & 31);
                rescale[g] = by;
                sum[g] = sum[g] * by + total;
                top[g] = now;
            }
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G; g++) acc[g] *= rescale[g];
        // Four cells' values are loaded before any is used, so their loads overlap; one at a
        // time left the loop waiting on each row's load.
        if (tid < D)
            for (int c0 = 0; c0 < n; c0 += 4) {
                const int m = min(4, n - c0);
                float v[4];
#pragma unroll
                for (int u = 0; u < 4; u++)
                    if (u < m) v[u] = values(cells[c0 + u], kv + tid);
#pragma unroll
                for (int u = 0; u < 4; u++)
                    if (u < m)
#pragma unroll
                        for (int g = 0; g < G; g++) acc[g] += weights[g * T + c0 + u] * v[u];
            }
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < G; g++) {
        float* part = parts + (((size_t)blockIdx.y * heads + head0 + g) * slices + slice) * (D + 2);
        if (tid < D) part[2 + tid] = acc[g];
        if (tid == 0) {
            part[0] = top[g];
            part[1] = sum[g];
        }
        const bool bad = !isfinite(sum[g]) || (tid < D && !isfinite(acc[g]));
        wrong[g >> 5] |= (unsigned)bad << (g & 31);
    }
    chosen_heads_exact(wrong, q, keys, values, parts, list, row, heads, head0, kv, slice, slices, picked, visible, block, all, scale, kt);
}

// The same from a cache of floats: `--exact` reads it, and the query heads of a key head then
// read its rows together too, where they read them a head at a time before.
extern "C" __global__ void attend_heads_f32(const float* q, const float* keys, const float* values, float* parts, const float* chosen,
                                            int row0, int pos0, int heads, int kvHeads, int width, float scale, int most, int block, int slices) {
    attend_heads(q, FloatRows{keys, width}, FloatRows{values, width}, parts, chosen, row0, pos0, heads, kvHeads, scale, most, block, slices);
}

#if CHOSEN_GROUP <= 16 && CHOSEN_WIDTH % 32 == 0
// The same attention of halves, with each global read widened. A row of keys comes into
// shared eight values to a thread (one 16-byte load where the old fill read one half), and a
// row of values two to a thread, eight rows loaded before any is used. The dot is tiled so
// that a row of keys is read from shared once for all the heads of the block: four cells to a
// warp, eight lanes to a cell, a lane keeping the 32 values `4 * part + 32 * j` and its
// `float4`s reused across the heads. (At CHOSEN_WIDTH 256 the old dot read each row of keys
// eight times, once per head.) The softmax and the sum over values keep the old order; a dot
// is now summed in eight lanes, so its last bits differ.
extern "C" __global__ void attend_heads_vec(const float* q, const __half* keys, const __half* values, float* parts, const float* chosen,
                                            int row0, int pos0, int heads, int kvHeads, int width, float scale, int most, int block, int slices) {
    const int G = CHOSEN_GROUP, D = CHOSEN_WIDTH, T = CHOSEN_TILE, K = CHOSEN_WIDTH + 4;
    __shared__ __align__(16) float qs[G * D];
    __shared__ __align__(16) float kt[T * K];
    __shared__ float weights[G * T];
    __shared__ float top[G], sum[G], rescale[G];
    __shared__ int cells[T];
    const int tid = threadIdx.x, B = blockDim.x, lane = tid % WARP, warp = tid / WARP, warps = B / WARP;
    const int kvHead = blockIdx.x / slices, slice = blockIdx.x % slices, row = row0 + blockIdx.y, last = pos0 + blockIdx.y;
    const int visible = (last + 1) / block, picked = min(visible, most) * block;
    const int all = picked + (last + 1 - visible * block);
    const int from = (int)((size_t)all * slice / slices), count = (int)((size_t)all * (slice + 1) / slices) - from;
    const float* list = chosen + (size_t)row * most;
    const int kv = kvHead * D, head0 = kvHead * G;
    for (int e = tid; e < G * D; e += B) qs[e] = q[((size_t)row * heads + head0) * D + e] * scale;
    for (int g = tid; g < G; g += B) { top[g] = -3.402823466e38f; sum[g] = 0.0f; }
    float acc[2 * G];
#pragma unroll
    for (int i = 0; i < 2 * G; i++) acc[i] = 0.0f;
    const int cellIn = lane >> 3, part = lane & 7;
    unsigned wrong[CHOSEN_WRONG_WORDS] = {};
    for (int t0 = 0; t0 < count; t0 += T) {
        const int n = min(T, count - t0);
        __syncthreads();
        if (tid < n) {
            const int c = from + t0 + tid;
            cells[tid] = c < picked ? (int)list[c / block] * block + c % block : visible * block + (c - picked);
        }
        __syncthreads();
        for (int e = tid; e < n * (D / 8); e += B) {
            const int cell = e / (D / 8), d8 = e % (D / 8);
            const uint4 raw = *(const uint4*)(keys + (size_t)cells[cell] * width + kv + d8 * 8);
            const float2 a = __half22float2(*(const __half2*)&raw.x), b = __half22float2(*(const __half2*)&raw.y);
            const float2 c = __half22float2(*(const __half2*)&raw.z), d = __half22float2(*(const __half2*)&raw.w);
            float* dst = kt + cell * K + d8 * 8;
            dst[0] = a.x; dst[1] = a.y; dst[2] = b.x; dst[3] = b.y;
            dst[4] = c.x; dst[5] = c.y; dst[6] = d.x; dst[7] = d.y;
        }
        __syncthreads();
        for (int c0 = warp * 4; c0 < n; c0 += warps * 4) {
            const int cell = min(c0 + cellIn, n - 1);
            float4 k[D / 32];
#pragma unroll
            for (int j = 0; j < D / 32; j++) k[j] = *(const float4*)(kt + cell * K + 4 * part + 32 * j);
            float dot[G];
#pragma unroll
            for (int g = 0; g < G; g++) dot[g] = 0.0f;
#pragma unroll
            for (int g = 0; g < G; g++)
#pragma unroll
                for (int j = 0; j < D / 32; j++) {
                    const float4 x = *(const float4*)(qs + g * D + 4 * part + 32 * j);
                    dot[g] += x.x * k[j].x + x.y * k[j].y + x.z * k[j].z + x.w * k[j].w;
                }
#pragma unroll
            for (int g = 0; g < G; g++) {
                dot[g] += __shfl_down_sync(0xffffffffu, dot[g], 4, 8);
                dot[g] += __shfl_down_sync(0xffffffffu, dot[g], 2, 8);
                dot[g] += __shfl_down_sync(0xffffffffu, dot[g], 1, 8);
            }
            if (part == 0)
#pragma unroll
                for (int g = 0; g < G; g++) {
                    const int c = c0 + cellIn;
                    if (c < n) weights[g * T + c] = dot[g];
                }
        }
        __syncthreads();
        for (int g = warp; g < G; g += warps) {
            const float score = lane < n ? weights[g * T + lane] : -3.402823466e38f;
            wrong[g >> 5] |= (unsigned)!isfinite(score) << (g & 31);
            float most_ = score;
            for (int o = WARP / 2; o > 0; o >>= 1) most_ = fmaxf(most_, __shfl_xor_sync(0xffffffffu, most_, o));
            const float before = top[g], now = fmaxf(before, most_);
            const float w = lane < n ? expf(score - now) : 0.0f;
            float total = w;
            for (int o = WARP / 2; o > 0; o >>= 1) total += __shfl_xor_sync(0xffffffffu, total, o);
            weights[g * T + lane] = w;
            __syncwarp();
            if (lane == 0) {
                const float by = expf(before - now);
                rescale[g] = by;
                sum[g] = sum[g] * by + total;
                top[g] = now;
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2 * G; i++) acc[i] *= rescale[i / 2];
        if (tid < D / 2)
            for (int c0 = 0; c0 < n; c0 += 8) {
                const int m = min(8, n - c0);
                __half2 v[8];
#pragma unroll
                for (int u = 0; u < 8; u++)
                    if (u < m) v[u] = *(const __half2*)(values + (size_t)cells[c0 + u] * width + kv + 2 * tid);
#pragma unroll
                for (int u = 0; u < 8; u++)
                    if (u < m) {
                        const float2 f = __half22float2(v[u]);
#pragma unroll
                        for (int g = 0; g < G; g++) {
                            const float w = weights[g * T + c0 + u];
                            acc[2 * g] += w * f.x;
                            acc[2 * g + 1] += w * f.y;
                        }
                    }
            }
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < G; g++) {
        float* one = parts + (((size_t)blockIdx.y * heads + head0 + g) * slices + slice) * (D + 2);
        if (tid < D / 2) {
            one[2 + 2 * tid] = acc[2 * g];
            one[3 + 2 * tid] = acc[2 * g + 1];
        }
        if (tid == 0) {
            one[0] = top[g];
            one[1] = sum[g];
        }
        const bool bad = !isfinite(sum[g]) || (tid < D / 2 && !(isfinite(acc[2 * g]) && isfinite(acc[2 * g + 1])));
        wrong[g >> 5] |= (unsigned)bad << (g & 31);
    }
    chosen_heads_exact(wrong, q, HalfRows{keys, width}, HalfRows{values, width}, parts, list, row, heads, head0, kv, slice, slices,
                       picked, visible, block, all, scale, kt);
}
#else
// Heads whose key rows do not divide into the tiled dot (or too many to keep in registers)
// keep the plain kernel.
extern "C" __global__ void attend_heads_vec(const float* q, const __half* keys, const __half* values, float* parts, const float* chosen,
                                            int row0, int pos0, int heads, int kvHeads, int width, float scale, int most, int block, int slices) {
    attend_heads(q, HalfRows{keys, width}, HalfRows{values, width}, parts, chosen, row0, pos0, heads, kvHeads, scale, most, block, slices);
}
#endif

// `bytes`: the length of a position's row in the 8-bit cache.
extern "C" __global__ void attend_heads_q8(const float* q, const unsigned char* keys, const unsigned char* values, float* parts, const float* chosen,
                                           int row0, int pos0, int heads, int kvHeads, int bytes, float scale, int most, int block, int slices) {
    attend_heads(q, Q8Rows{keys, bytes}, Q8Rows{values, bytes}, parts, chosen, row0, pos0, heads, kvHeads, scale, most, block, slices);
}
#endif

// The parts of a head of a row put together: one thread per value, grid = (heads, rows),
// blockDim at least headDim. A part that read no row has no weight.
extern "C" __global__ void attend_chosen_merge(const float* parts, float* out, int row0, int heads, int headDim, int slices) {
    const int d = threadIdx.x;
    if (d >= headDim) return;
    const float* part = parts + ((size_t)blockIdx.y * heads + blockIdx.x) * slices * (headDim + 2);
    float* to = out + ((size_t)(row0 + blockIdx.y) * heads + blockIdx.x) * headDim + d;
    float top = -3.402823466e38f;
    int done = -1; // a part the double pass finished (chosen_exact.cuh)
    for (int p = 0; p < slices; p++) {
        top = fmaxf(top, part[p * (headDim + 2)]);
        if (part[p * (headDim + 2) + 1] == CHOSEN_DONE) done = p;
    }
    if (done >= 0) {
        *to = part[done * (headDim + 2) + 2 + d];
        return;
    }
    float sum = 0.0f, acc = 0.0f;
    bool tiny = false;
    for (int p = 0; p < slices; p++) {
        const float* one = part + p * (headDim + 2);
        const float weight = one[1] > 0.0f ? expf(one[0] - top) : 0.0f;
        tiny |= one[1] > 0.0f && weight < CHOSEN_MIN_WEIGHT;
        sum += weight * one[1];
        acc += weight * one[2 + d];
    }
    float v = acc / sum;
    // A tiny rescaling factor can erase an entire part. The sum of finite
    // parts can also overflow (2,048 values of 10^36 in 32 parts).
    if (tiny || !isfinite(v)) {
        double wide = 0.0, total = 0.0;
        bool finite = true;
        for (int p = 0; p < slices; p++) {
            const float* one = part + p * (headDim + 2);
            finite &= isfinite(one[0]) && isfinite(one[1]) && isfinite(one[2 + d]);
            const double weight = one[1] > 0.0f ? exp((double)one[0] - (double)top) : 0.0;
            total += weight * one[1];
            wide += weight * one[2 + d];
        }
        if (finite && total > 0.0) v = (float)(wide / total);
    }
    *to = v;
}
