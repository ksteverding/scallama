// Several residual streams side by side (Qwen4's hyper-connections, Backend.mixStreams and its
// neighbours): a row of the state is `count` vectors of `dim`, one per stream. The arithmetic
// is that of backend/CpuStreams.scala, which these kernels are checked against, and follows
// llama.cpp (MIT License); see NOTICE.

#include "i8_rows.cuh"
#include "i8_stock.cuh"

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

#include "normalization.cuh"

__device__ __noinline__ double ngram_dot_f64(const float* key, const float* query, int dim, double* partial) {
    double dot = 0.0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) dot += (double)key[i] * (double)query[i];
    return block_sum_f64(dot, partial);
}

// Every row of x (dim wide), count times side by side: one thread per value of the state.
extern "C" __global__ void stream_spread(const float* x, float* state, size_t elems, int count, int dim) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elems) state[i] = x[i / ((size_t)count * dim) * dim + i % dim];
}

// The embedding repeats before each stream. One RMS denominator covers
// the embedding, another covers the entire row of residual streams.
extern "C" __global__ void stream_pair(const float* embedding, const float* hidden, const float* eg, const float* hg,
                                        float* out, int count, int dim, float eps) {
    __shared__ NormPartial partial;
    const int width = count * dim;
    const size_t t = blockIdx.x;
    float* dest = out + t * 2 * width;
    const bool aligned = ((size_t)dest & 15) == 0 && (dim & 3) == 0;
    if (blockIdx.y == 0) {
        rms_row(embedding + t * dim, eg, dim, eps, partial, aligned, 0, 1,
            [=](int i, float v) {
                for (int s = 0; s < count; ++s) dest[2 * s * dim + i] = v;
            },
            [=](int i, float4 v) {
                for (int s = 0; s < count; ++s) reinterpret_cast<float4*>(dest)[s * (dim / 2) + i] = v;
            });
    } else {
        rms_row(hidden + t * width, hg, width, eps, partial, aligned, 0, 1,
            [=](int i, float v) { dest[(i / dim + 1) * dim + i] = v; },
            [=](int i, float4 v) { reinterpret_cast<float4*>(dest)[(i / (dim / 4) + 1) * (dim / 4) + i] = v; });
    }
}

// Every stream of a row normalized (root mean square), times the gain of its stream. One block
// per stream of a row: grid = (count, rows), blockDim in whole warps, at most 256. `out` may be `x`.
extern "C" __global__ void stream_norm(const float* x, const float* __restrict__ gain,
                                       float* out, int count, int dim, float eps) {
    __shared__ NormPartial partial;
    const size_t at = ((size_t)blockIdx.y * count + blockIdx.x) * dim;
    normalize_rms_row(x + at, gain + (size_t)blockIdx.x * dim, out + at, dim, eps, partial);
}

// Apply SiLU to low / count. When the mixer also computes stream weights,
// set shares[i] = 2 * sigmoid(shares[i] / count).
extern "C" __global__ void stream_small(float* low, size_t lowElems, float* shares, size_t shareElems, int count) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < lowElems) { const float v = low[i] / (float)count; low[i] = v * sigmoid(v); }
    if (i < shareElems) shares[i] = 2.0f * sigmoid(shares[i] / (float)count);
}

// The mean over the streams of normalized value times sigmoid of its gate. One thread per column
// of a row: grid = (ceil(dim / blockDim), rows), as below, so that no thread divides to find its row.
extern "C" __global__ void stream_join(const float* streams, const float* gate, float* mixed, int count, int dim) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    const size_t row = blockIdx.y;
    float sum = 0.0f;
    for (int s = 0; s < count; s++) {
        const size_t at = (row * count + s) * dim + c;
        sum += streams[at] * sigmoid(gate[at]);
    }
    mixed[row * dim + c] = sum / (float)count;
}

// Add the output, including any gated expert contribution, to each stream's state
// after multiplying by its stream weight.
extern "C" __global__ void stream_add(float* state, const float* out, const float* shares, const float* expert,
                                      const float* gate, int count, int dim) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    const size_t row = blockIdx.y;
    float value = out[row * dim + c];
    // Match gate_by. Rounding the reciprocal before multiplying can change the sum.
    if (expert) value += expert[row * dim + c] / (1.0f + expf(-gate[row]));
    for (int s = 0; s < count; s++) state[(row * count + s) * dim + c] += value * shares[row * count + s];
}

// For a few rows, fuse seven or eight mixer kernels into three. Each Qwen4 token
// runs 81 mixers, and launching the kernels took longer than executing them.
// Keep the same groups and standard products at both input widths. The steps are
// normalization, quantization, the down and optional stream weight projections,
// stream_small, quantization, the up projection and stream_join.
#include "quantize_rows.cuh"

// 1. The streams of the row normalized as stream_norm does, and quantized for the products. One
// block per stream, caching up to 6,144 floats/stream in registers for a single DRAM read:
// grid = (count, rows), blockDim = 256; dim a multiple of 128.
extern "C" __global__ void mix_norm(const float* __restrict__ state, const float* __restrict__ gain,
                                    float* __restrict__ normalized, RowCode* __restrict__ xq, float* __restrict__ xd,
                                    float* __restrict__ xs, int dim, float eps) {
    __shared__ NormPartial partial;
    const int s = blockIdx.x, tid = threadIdx.x, B = blockDim.x;
    // Rows share the gain. Only the state and the four outputs advance.
    const size_t offset = (size_t)blockIdx.y * gridDim.x * dim;
    state += offset;
    normalized += offset;
    xq += offset;
    xd += offset / WARP;
    xs += offset / WARP;
    const size_t base = (size_t)s * dim;
    const float* x = state + base;
    const float* g = gain + base;
    float* outr = normalized + base;
    const bool vec = (dim & 31) == 0 && ((((size_t)x | (size_t)g | (size_t)outr | (size_t)xq) & 15) == 0);
    const int n4 = dim >> 2;
    if (vec && n4 <= B * NORM_REG_CHUNKS) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* g4 = reinterpret_cast<const float4*>(g);
        float4* o4 = reinterpret_cast<float4*>(outr);
        float4 reg[NORM_REG_CHUNKS];
        float ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < NORM_REG_CHUNKS; k++) {
            const int i = tid + k * B;
            if (i < n4) {
                const float4 v = x4[i];
                reg[k] = v;
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        ss = block_sum(ss, partial.f);
        if (isinf(ss)) {
            const double scale = rms_scale_f64(x, dim, eps, partial.d);
            const int lane = tid % WARP, warp = tid / WARP, warps = B / WARP;
            for (int grp = warp; grp < dim / WARP; grp += warps) {
                const size_t i = base + (size_t)grp * WARP + lane;
                const float v = (float)((double)state[i] * scale) * gain[i];
                normalized[i] = v;
                quantize_group(v, i / WARP, lane, WARP, xq, xd, xs);
            }
            return;
        }
        const float scale = rsqrtf(ss / (float)dim + eps);
        #pragma unroll
        for (int k = 0; k < NORM_REG_CHUNKS; k++) {
            const int i = tid + k * B;
            if (i < n4) {
                const float4 v = reg[k], gv = g4[i];
                const float4 nv = make_float4(v.x * scale * gv.x, v.y * scale * gv.y, v.z * scale * gv.z, v.w * scale * gv.w);
                o4[i] = nv;
                quantize_group4(nv, s, i, dim, xq, xd, xs);
            }
        }
        return;
    }
    float ss = 0.0f;
    for (int i = tid; i < dim; i += B) ss += x[i] * x[i];
    ss = block_sum(ss, partial.f);
    const int lane = tid % WARP, warp = tid / WARP, warps = B / WARP;
    if (isinf(ss)) {
        const double scale = rms_scale_f64(x, dim, eps, partial.d);
        for (int grp = warp; grp < dim / WARP; grp += warps) {
            const size_t i = base + (size_t)grp * WARP + lane;
            const float v = (float)((double)state[i] * scale) * gain[i];
            normalized[i] = v;
            quantize_group(v, i / WARP, lane, WARP, xq, xd, xs);
        }
        return;
    }
    const float scale = rsqrtf(ss / (float)dim + eps);
    for (int grp = warp; grp < dim / WARP; grp += warps) {
        const size_t i = base + (size_t)grp * WARP + lane;
        const float v = state[i] * scale * gain[i];
        normalized[i] = v;
        quantize_group(v, i / WARP, lane, WARP, xq, xd, xs);
    }
}

// 2. The down product (4 rows per block, `sharedWarps` warps per row so blocks saturate all SMs),
// with an extra block for optional stream weights, computed as 2 * sigmoid(share / count).
// Write raw[0..low-1] for mix_up_q4_k to activate and quantize in shared memory.
// grid = (downBlocks + (shareRows > 0), rows), blockDim = 4 * sharedWarps * WARP.
template <bool Q6>
__device__ __forceinline__ void mix_down(const u8* down, const u8* shares, const RowCode* xq, const float* xd, const float* xs,
                                         float* raw, float* shared, int count, int width, int low, int shareRows,
                                         int sharedWarps, int downBlocks) {
    const bool sharing = blockIdx.x >= downBlocks;
    const u8* w = sharing ? shares : down;
    const size_t at = (size_t)blockIdx.y * width;
    xq += at;
    xd += at / WARP;
    xs += at / WARP;
    float* y = sharing ? shared + (size_t)blockIdx.y * shareRows : raw + (size_t)blockIdx.y * low;
    const int rows = sharing ? shareRows : low, block = sharing ? 0 : blockIdx.x;
    if (Q6) q6_stock_i8<1>(w, xq, xd, xs, y, rows, width, 1, false, sharedWarps, block);
    else    q4_stock_i8<1>(w, xq, xd, xs, y, rows, width, 1, false, sharedWarps, block);
    if (sharing) {
        __syncthreads();
        if (threadIdx.x < shareRows) y[threadIdx.x] = 2.0f * sigmoid(y[threadIdx.x] / (float)count);
    }
}

#define MIX_DOWN(NAME, Q6) \
    extern "C" __global__ void NAME(const u8* down, const u8* shares, const RowCode* xq, const float* xd, const float* xs, \
            float* raw, float* shared, int count, int width, int low, int shareRows, int sharedWarps, int downBlocks) { \
        mix_down<Q6>(down, shares, xq, xd, xs, raw, shared, count, width, low, shareRows, sharedWarps, downBlocks); \
    }
MIX_DOWN(mix_down_q4_k, false)
MIX_DOWN(mix_down_q6_k, true)

// 3. Eight warps activate and quantize all 256 down products together.
// Each then joins a column of the up product (one Q4_K block per weight
// row). Eight lanes handle each stream. grid = (dim / 8, rows), blockDim = 256.
extern "C" __global__ void mix_up_q4_k(const float* __restrict__ raw, const u8* __restrict__ w,
                                       const float* __restrict__ normalized, float* __restrict__ mixed, int count, int dim) {
    raw += blockIdx.y * 256;
    normalized += (size_t)blockIdx.y * count * dim;
    mixed += (size_t)blockIdx.y * dim;
    __shared__ __align__(16) RowCode s_lq[256];
    __shared__ float s_ld[8];
    __shared__ float s_ls[8];
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const float v = raw[threadIdx.x] / (float)count;
    quantize_group(v * sigmoid(v), warp, lane, WARP, s_lq, s_ld, s_ls);
    __syncthreads();

    const int c = blockIdx.x * 8 + warp;
    if (c >= dim) return;
    const int s = lane / 8, k = lane % 8, g = k / 2;
    const float x = s < count ? normalized[(size_t)s * dim + c] : 0.0f;
    float acc = 0.0f;
    if (s < count) {
        const u8* b = w + (size_t)(s * dim + c) * 144;
        const uint4 q = *reinterpret_cast<const uint4*>(b + 16 + 16 * k);
        float s1, m1, s2, m2;
        q4_group_pair(*reinterpret_cast<const uint4*>(b), g, s1, m1, s2, m2);
        const int xo = 64 * g + 16 * (k % 2);
        const int ia = dot16_q4(0, q, s_lq + xo);
        const int jb = dot16_q4(4, q, s_lq + xo + 32);
        const float d = h2f(b), dmin = h2f(b + 2);
        acc = d * s1 * (float)ia * s_ld[2 * g] + d * s2 * (float)jb * s_ld[2 * g + 1];
        if (k % 2 == 0) acc -= dmin * m1 * s_ls[2 * g] + dmin * m2 * s_ls[2 * g + 1];
    }
    for (int o = 4; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    // Compute gates in parallel, then add in the order of stream_join.
    const float gate = sigmoid(acc);
    float sum = 0.0f;
    #pragma unroll
    for (int t = 0; t < 4; t++) {
        const float a = __shfl_sync(0xffffffffu, x, 8 * t);
        const float b = __shfl_sync(0xffffffffu, gate, 8 * t);
        if (t < count) sum += a * b;
    }
    if (lane == 0) mixed[c] = sum / (float)count;
}

// What a stream is given of a row's n-gram embedding: `value` times sigmoid of the signed root
// of key . query / sqrt(dim), both normalized. grid = (count, rows), blockDim as stream_norm.
extern "C" __global__ void ngram_gate(const float* key, const float* query, const float* value, float* added, int count, int dim) {
    __shared__ NormPartial partial;
    const size_t at = ((size_t)blockIdx.y * count + blockIdx.x) * dim;
    const float* v = value + (size_t)blockIdx.y * dim;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) dot += key[at + i] * query[at + i];
    dot = block_sum(dot, partial.f);
    float share;
    if (!isfinite(dot)) {
        const double s = ngram_dot_f64(key + at, query + at, dim, partial.d) / sqrt((double)dim);
        share = s == s ? (float)(1.0 / (1.0 + exp(-(s == 0.0 ? 0.0 : copysign(sqrt(fmax(fabs(s), 1e-6)), s))))) : (float)s;
    } else {
        const float s = dot / sqrtf((float)dim);
        share = s == s ? sigmoid(s == 0.0f ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(s), 1e-6f)), s)) : s;
    }
    for (int i = threadIdx.x; i < dim; i += blockDim.x) added[at + i] = v[i] * share;
}

// One sequence's row range in the run table (see recurrent.cu). Before the run,
// `history` holds the last (kernel - 1) * dilation normalized rows, oldest first.
struct Run {
    float* maps;
    float* inputs;
    int row0;
    int n;
    float* history;
};

// state += added + SiLU(convolution of `steady` along the sequence), one tap every `dilation`
// rows and the last tap on the row itself. Parallel across rows so large prompts saturate all SMs:
// grid = (ceil(width / 256), rows). When `updateHistory` is nonzero (every run in the batch has
// one row), updates each sequence's history in place; otherwise `ngram_history` follows.
extern "C" __global__ void ngram_conv(float* __restrict__ state, const float* __restrict__ added,
                                      const float* __restrict__ steady, const Run* __restrict__ runs, int runCount,
                                      const float* __restrict__ taps, int first, int width, int kernel, int dilation,
                                      int updateHistory) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    const int row = first + blockIdx.y;
    int r = 0;
    while (r < runCount - 1 && row >= runs[r].row0 + runs[r].n) r++;
    const Run run = runs[r];
    const int kept = (kernel - 1) * dilation;
    const int t = row - run.row0;
    float sum = 0.0f;
    for (int k = 0; k < kernel; k++) {
        const int j = t + k * dilation - kept;
        sum += taps[(size_t)c * kernel + k] * (j < 0
            ? run.history[(size_t)(j + kept) * width + c]
            : steady[(size_t)(run.row0 + j) * width + c]);
    }
    const size_t at = (size_t)row * width + c;
    state[at] += added[at] + sum * sigmoid(sum);
    if (updateHistory && kept > 0) {
        for (int j = 0; j < kept; j++) {
            const int from = run.n + j;
            run.history[(size_t)j * width + c] = from < kept
                ? run.history[(size_t)from * width + c]
                : steady[(size_t)(run.row0 + from - kept) * width + c];
        }
    }
}

extern "C" __global__ void ngram_history(const float* __restrict__ steady, const Run* __restrict__ runs,
                                         int width, int kernel, int dilation,
                                         float* first, int firstAt, float* second, int secondAt) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    const Run run = runs[blockIdx.y];
    const int kept = (kernel - 1) * dilation;
    // Ascending, so that what is kept is read before it is replaced.
    for (int j = 0; j < kept; j++) {
        // The j-th row of the saved history after n rows of the run.
        auto after = [&](int n) {
            const int from = n + j;
            return from < kept ? run.history[(size_t)from * width + c] : steady[(size_t)(run.row0 + from - kept) * width + c];
        };
        if (first) first[(size_t)j * width + c] = after(firstAt);
        if (second) second[(size_t)j * width + c] = after(secondAt);
        run.history[(size_t)j * width + c] = after(run.n);
    }
}
