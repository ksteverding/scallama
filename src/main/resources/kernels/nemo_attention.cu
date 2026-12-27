// NemoChonk selects individual positions for all the main query heads together.
// The index keys have already had their affine LayerNorm. The four projections
// weighting the dots still need division by the root of the index query width.

// Unsigned order of signed scores. The two zeros tie and NaNs come last.
__device__ __forceinline__ unsigned long long nemo_key(double score) {
    constexpr unsigned long long sign = 1ull << 63;
    if (isnan(score)) return 0;
    if (score == 0.0) return sign;
    const unsigned long long bits = __double_as_longlong(score);
    return bits & sign ? ~bits : bits ^ sign;
}

__device__ __forceinline__ unsigned long long nemo_exact_score(
        const float* queries, const float* keys, const float* weights, size_t first, int t, int heads, int dim) {
    const float* key = keys + (size_t)t * dim;
    const double scale = 1.0 / sqrt((double)heads * dim);
    double score = 0.0;
    for (int h = 0; h < heads; ++h) {
        const float* q = queries + (first + h) * dim;
        double dot = 0.0;
        for (int d = 0; d < dim; ++d) dot += (double)q[d] * key[d];
        const double w = __dmul_rn(weights[first + h], scale);
        score += __dmul_rn(w, dot < 0.0 ? 0.0 : dot);
    }
    return nemo_key(score);
}

// One thread per visible position and query row. Keep the double reference's order
// and precision through selection. Rounding to float can change the last ID.
extern "C" __global__ void nemo_scores(const float* queries, const float* keys, const float* weights,
                                       unsigned long long* scores, int row0, int pos0, int heads, int dim, int most, int stride) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int visible = pos0 + blockIdx.y + 1;
    if (t >= visible || visible <= most) return;
    const size_t first = (size_t)(row0 + blockIdx.y) * heads;
    scores[(size_t)blockIdx.y * stride + t] = nemo_exact_score(queries, keys, weights, first, t, heads, dim);
}

// The number of marked positions before this one in a tile and in the tile as a whole.
__device__ __forceinline__ int nemo_prefix(bool marked, int* counts, int& total) {
    const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP;
    const unsigned mask = __ballot_sync(0xffffffffu, marked);
    if (lane == 0) counts[warp] = __popc(mask);
    __syncthreads();
    int before = __popc(mask & ((1u << lane) - 1));
    total = 0;
    for (int w = 0; w < 256 / WARP; ++w) {
        if (w < warp) before += counts[w];
        total += counts[w];
    }
    __syncthreads();
    return before;
}

// One block of 256 threads per query row. Find the score at rank 'most',
// one byte at a time, then emit IDs in position order for attend_chosen_*.
extern "C" __global__ void nemo_choose(const unsigned long long* scores, float* chosen,
                                       int row0, int pos0, int most, int stride) {
    const int tid = threadIdx.x, visible = pos0 + blockIdx.x + 1;
    float* out = chosen + (size_t)(row0 + blockIdx.x) * most;
    if (visible <= most) {
        for (int j = tid; j < most; j += 256) out[j] = j < visible ? (float)j : -1.0f;
        return;
    }
    const unsigned long long* row = scores + (size_t)blockIdx.x * stride;
    __shared__ unsigned long long prefix;
    __shared__ int rank, bins[256];
    if (tid == 0) {
        prefix = 0;
        rank = most;
    }
    unsigned long long mask = 0;
    for (int shift = 56; shift >= 0; shift -= 8) {
        bins[tid] = 0;
        __syncthreads();
        for (int t = tid; t < visible; t += 256) {
            const unsigned long long key = row[t];
            if ((key & mask) == prefix) atomicAdd(&bins[(key >> shift) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int digit = 255;
            while (rank > bins[digit]) rank -= bins[digit--];
            prefix |= (unsigned long long)digit << shift;
        }
        mask |= 255ull << shift;
        __syncthreads();
    }
    // rank now counts how many ties to keep. Take them from the beginning
    // even where the cutoff runs across several warps or tiles.
    int ties = 0, written = 0;
    for (int base = 0; base < visible && written < most; base += 256) {
        const int t = base + tid;
        const unsigned long long key = t < visible ? row[t] : 0;
        const bool tied = t < visible && key == prefix;
        int same, count;
        const int earlier = nemo_prefix(tied, bins, same);
        const bool keep = key > prefix || (tied && ties + earlier < rank);
        const int at = nemo_prefix(keep, bins, count);
        if (keep) out[written + at] = (float)t;
        ties += same;
        written += count;
    }
}

#include "chosen_exact.cuh"

// Native KV has one vector per position. Keep the projection and cache precision
// separate from the double score and value reductions in attend_exact.
struct NemoRows {
    const void* data;
    int width;
    bool halfCache;
    __device__ float operator()(int cell, int d) const {
        const size_t i = (size_t)cell * width + d;
        return halfCache ? __half2float(((const __half*)data)[i]) : ((const float*)data)[i];
    }
};

// One block per main head and row. A finite dot can lose a small term between
// cancelling products in float, even when no intermediate overflows.
extern "C" __global__ void nemo_attend(const float* q, const void* k, const void* v, const float* chosen,
                                      float* out, int row0, int pos0, int heads, int dim, int most,
                                      float scale, int halfCache) {
    __shared__ double scratch[64];
    const size_t row = (size_t)row0 + blockIdx.y;
    const size_t base = (row * heads + blockIdx.x) * dim;
    const int visible = pos0 + (int)blockIdx.y + 1;
    const int n = min(visible, most);
    const NemoRows keys{k, dim, halfCache != 0}, values{v, dim, halfCache != 0};
    const bool finite = attend_exact(q + base, keys, values, chosen + row * most, n, visible, 1,
                                     n, 0, dim, scale, scratch, out + base);
    if (!finite && threadIdx.x < dim) out[base + threadIdx.x] = __int_as_float(0x7fc00000);
}

#include "nemo_index.cuh"
#include "nemo_select.cuh"
#include "nemo_attend.cuh"
