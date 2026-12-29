// Layers that keep a memory of fixed size of a sequence in place of attention over a cache.
// Compiled when a model first has such layers.
//
// Linear attention by the gated delta rule (Qwen3.5), as scallama.backend.Backend.deltaNet
// describes it and CpuBackend computes it. Independent sequences share four launches per layer:
//   delta_mix     the convolution over neighbouring rows, SiLU, queries and keys to length one
//   delta_window  what the convolution will need of this pass in the next one
//   delta_rule    the rule itself, token after token, on the matrices the layer keeps
//   delta_finish  normalization, gain and gate of what was read
//
// The short convolution of LFM (Backend.shortConv), in two:
//   short_conv    the gated convolution over the last few rows
//   short_window  what it will need of this pass in the next one
//
// Both are computed as llama.cpp computes them (MIT License); see NOTICE.

// A run is a contiguous range of rows for one sequence in a pass, with its layer state.
// Runs follow one another in row order without gaps.
struct Run {
    float* maps;   // per layer and value head a matrix of headDim x headDim, column after column
    float* inputs; // per layer the last kernel - 1 rows that went into its convolution
    int row0;      // first row of the run
    int n;         // and how many there are
    float* history; // once for the sequence, what streams.cu keeps of it
};

__device__ __forceinline__ float* layer_of(float* base, size_t bytes) {
    return reinterpret_cast<float*>(reinterpret_cast<char*>(base) + bytes);
}

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// Read channel `c` for the convolution. Linear attention uses the query, key and value
// rows directly (PRODUCT false). Each LFM row holds three vectors b, c and x of length
// `width`, and the convolution uses b * x.
template <bool PRODUCT>
__device__ __forceinline__ float conv_input(const float* rows, size_t row, int width, int c) {
    if (!PRODUCT) return rows[row * width + c];
    const float* v = rows + row * 3 * (size_t)width;
    return v[c] * v[2 * (size_t)width + c];
}

// Find the run containing row `row` of the pass.
__device__ __forceinline__ Run run_of(const Run* runs, int runCount, int row) {
    int r = 0;
    while (r < runCount - 1 && row >= runs[r].row0 + runs[r].n) r++;
    return runs[r];
}

// Convolve channel `c` at `row`. Tap j weights the input kernel - 1 - j rows earlier.
// For rows before the run, read the saved inputs at `inputsAt` in the layer state.
template <bool PRODUCT>
__device__ __forceinline__ float convolved(const float* rows, const Run run, size_t inputsAt, const float* taps, int row,
                                           int width, int kernel, int c) {
    const int t = row - run.row0;
    const float* kept = layer_of(run.inputs, inputsAt);
    float acc = 0.0f;
    for (int j = 0; j < kernel; j++) {
        const int back = kernel - 1 - j;
        const float x = t >= back ? conv_input<PRODUCT>(rows, row - back, width, c) : kept[(size_t)(kernel - 1 + t - back) * width + c];
        acc += x * taps[(size_t)c * kernel + j];
    }
    return acc;
}

// Save the last kernel - 1 inputs of each run for the next pass. If the run is
// shorter, prepend the most recent saved inputs to fill the window.
// One thread per channel, grid = (width / blockDim, runs).
template <bool PRODUCT>
__device__ __forceinline__ void keep_window(const float* rows, const Run* runs, size_t inputsAt, int width, int kernel,
                                            float* first = nullptr, int firstAt = 0, float* second = nullptr, int secondAt = 0) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    const Run run = runs[blockIdx.y];
    float* kept = layer_of(run.inputs, inputsAt);
    // Ascending, so that what is kept is read before it is replaced.
    for (int j = 0; j < kernel - 1; j++) {
        // The j-th input in the saved window after n rows of this run.
        auto after = [&](int n) {
            const int t = n - (kernel - 1) + j;
            return t >= 0 ? conv_input<PRODUCT>(rows, run.row0 + t, width, c) : kept[(size_t)(j + n) * width + c];
        };
        if (first) first[(size_t)j * width + c] = after(firstAt);
        if (second) second[(size_t)j * width + c] = after(secondAt);
        kept[(size_t)j * width + c] = after(run.n);
    }
}

#include "normalization.cuh"

// Queries, keys and values of the rows `first` onwards, mixed with the rows before them by the
// convolution; then SiLU, and the first `unitHeads` heads of every row (queries and keys)
// brought to length one. One block per head of a row:
// grid = (mixedDim / headDim, rows), blockDim = min(256, ceil(headDim / 32) * 32).
// When `updateWindow` is nonzero (every run in the batch has one row), each thread shifts the
// channel's convolution history in place, saving a separate delta_window launch.
extern "C" __global__ void delta_mix(const float* mixed, float* out, const Run* runs, int runCount, size_t inputsAt,
                                     const float* taps, int first, int mixedDim, int headDim, int unitHeads, int kernel,
                                     float eps, int updateWindow) {
    __shared__ NormPartial partial;
    const int row = first + blockIdx.y;
    const Run run = run_of(runs, runCount, row);
    const size_t base = (size_t)row * mixedDim + (size_t)blockIdx.x * headDim;
    if (headDim <= blockDim.x) {
        const int i = threadIdx.x;
        const bool live = i < headDim;
        const int c = blockIdx.x * headDim + i;
        float v = live ? silu(convolved<false>(mixed, run, inputsAt, taps, row, mixedDim, kernel, c)) : 0.0f;
        if (updateWindow && live && kernel > 1) {
            float* kept = layer_of(run.inputs, inputsAt);
            for (int j = 0; j < kernel - 2; j++) kept[(size_t)j * mixedDim + c] = kept[(size_t)(j + 1) * mixedDim + c];
            kept[(size_t)(kernel - 2) * mixedDim + c] = mixed[(size_t)row * mixedDim + c];
        }
        if (blockIdx.x < unitHeads) {
            const float ss = block_sum(v * v, partial.f);
            if (isinf(ss)) {
                const double scale = 1.0 / sqrt(block_sum_f64((double)v * (double)v, partial.d) + (double)eps);
                v = (float)((double)v * scale);
            } else {
                v *= rsqrtf(ss + eps);
            }
        }
        if (live) out[base + i] = v;
        return;
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < headDim; i += blockDim.x) {
        const int c = blockIdx.x * headDim + i;
        const float v = silu(convolved<false>(mixed, run, inputsAt, taps, row, mixedDim, kernel, c));
        if (updateWindow && kernel > 1) {
            float* kept = layer_of(run.inputs, inputsAt);
            for (int j = 0; j < kernel - 2; j++) kept[(size_t)j * mixedDim + c] = kept[(size_t)(j + 1) * mixedDim + c];
            kept[(size_t)(kernel - 2) * mixedDim + c] = mixed[(size_t)row * mixedDim + c];
        }
        out[base + i] = v;
        ss += v * v;
    }
    if (blockIdx.x < unitHeads) {
        ss = block_sum(ss, partial.f);
        if (isinf(ss)) {
            double ss64 = 0.0;
            for (int i = threadIdx.x; i < headDim; i += blockDim.x) { const double v = (double)out[base + i]; ss64 += v * v; }
            const double scale = 1.0 / sqrt(block_sum_f64(ss64, partial.d) + (double)eps);
            for (int i = threadIdx.x; i < headDim; i += blockDim.x) out[base + i] = (float)((double)out[base + i] * scale);
        } else {
            const float scale = rsqrtf(ss + eps);
            for (int i = threadIdx.x; i < headDim; i += blockDim.x) out[base + i] *= scale;
        }
    }
}

extern "C" __global__ void delta_window(const float* mixed, const Run* runs, size_t inputsAt, int mixedDim, int kernel) {
    keep_window<false>(mixed, runs, inputsAt, mixedDim, kernel);
}

// Checking proposals also leaves the window after `firstAt` inputs, and after `secondAt`, in separate buffers.
extern "C" __global__ void delta_window_check(const float* mixed, const Run* runs, size_t inputsAt, int mixedDim, int kernel,
                                               float* first, int firstAt, float* second, int secondAt) {
    keep_window<false>(mixed, runs, inputsAt, mixedDim, kernel, first, firstAt, second, secondAt);
}

// A column of a head's matrix is held by LANES neighbouring threads, PER values each, in
// registers for all tokens in a run.
#define LANES 8

__device__ __forceinline__ float lanes_sum(float v) {
    for (int o = LANES / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// For each token in a run, use key k, query q and value v of the head (unit
// keys and queries from delta_mix), decay g and update gate b (sigmoid of beta).
//     error  = (v - g * S'k) * b
//     S      = g * S + k error'
//     out    = S'q / sqrt(headDim)
// Column c of S only needs component c of the value, so columns are independent, and a block
// takes blockDim / LANES of them. grid = (headDim * LANES / blockDim, valueHeads * runs).
// Value head h goes with key head h mod keyHeads.
template <int PER>
__device__ __forceinline__ void delta_column(const float* mixed, const float* beta, const float* alpha, Run run,
                                             size_t mapsAt, const float* decayBias, const float* decayFactor, float* out,
                                             int keyHeads, int valueHeads, int h, int col,
                                             float* first = nullptr, int firstAt = 0, float* second = nullptr, int secondAt = 0) {
    const int headDim = PER * LANES;
    const int lane = threadIdx.x % LANES;
    const int keyDim = keyHeads * headDim, valueDim = valueHeads * headDim, mixedDim = 2 * keyDim + valueDim;
    float* column = layer_of(run.maps, mapsAt) + ((size_t)h * headDim + col) * headDim;
    float s[PER];
#pragma unroll
    for (int r = 0; r < PER; r++) s[r] = column[r * LANES + lane];
    const float bias = decayBias[h], factor = decayFactor[h], scale = rsqrtf((float)headDim);
    for (int t = 0; t < run.n; t++) {
        const size_t row = run.row0 + t;
        const float* q = mixed + row * mixedDim + (h % keyHeads) * headDim;
        const float* k = q + keyDim;
        const float value = mixed[row * mixedDim + 2 * keyDim + h * headDim + col];
        const float share = 1.0f / (1.0f + expf(-beta[row * valueHeads + h]));
        const float lift = alpha[row * valueHeads + h] + bias;
        const float decay = expf((lift > 20.0f ? lift : log1pf(expf(lift))) * factor);
        float kr[PER], qr[PER], stored = 0.0f;
#pragma unroll
        for (int r = 0; r < PER; r++) {
            kr[r] = k[r * LANES + lane];
            qr[r] = q[r * LANES + lane];
            stored += s[r] * kr[r];
        }
        const float error = (value - decay * lanes_sum(stored)) * share;
        float read = 0.0f;
#pragma unroll
        for (int r = 0; r < PER; r++) {
            s[r] = decay * s[r] + kr[r] * error;
            read += s[r] * qr[r];
        }
        // In a verification the last inputs may be discarded.
        // Save the recurrent state after `firstAt` and `secondAt` of them, without reading it back.
        if (float* state = t + 1 == firstAt ? first : t + 1 == secondAt ? second : nullptr) {
            float* keep = state + ((size_t)h * headDim + col) * headDim;
#pragma unroll
            for (int r = 0; r < PER; r++) keep[r * LANES + lane] = s[r];
        }
        read = lanes_sum(read);
        if (lane == 0) out[row * valueDim + h * headDim + col] = read * scale;
    }
#pragma unroll
    for (int r = 0; r < PER; r++) column[r * LANES + lane] = s[r];
}

// One entry point per head size: PER * LANES.
#define DELTA_RULE(PER)                                                                                             \
    extern "C" __global__ void delta_rule_p##PER(const float* mixed, const float* beta, const float* alpha,         \
                                                 const Run* runs, size_t mapsAt, const float* decayBias,            \
                                                 const float* decayFactor, float* out, int keyHeads, int valueHeads) {\
        const int col = blockIdx.x * (blockDim.x / LANES) + threadIdx.x / LANES;                                    \
        delta_column<PER>(mixed, beta, alpha, runs[blockIdx.y / valueHeads], mapsAt, decayBias, decayFactor, out,   \
                          keyHeads, valueHeads, blockIdx.y % valueHeads, col);                                      \
    }                                                                                                               \
    extern "C" __global__ void delta_check_p##PER(const float* mixed, const float* beta, const float* alpha,        \
                                                   const Run* runs, size_t mapsAt, const float* bias,               \
                                                   const float* factor, float* out, int keyHeads, int valueHeads,   \
                                                   float* first, int firstAt, float* second, int secondAt) {        \
        const int col = blockIdx.x * (blockDim.x / LANES) + threadIdx.x / LANES;                                    \
        delta_column<PER>(mixed, beta, alpha, runs[0], mapsAt, bias, factor, out, keyHeads, valueHeads,             \
                          blockIdx.y, col, first, firstAt, second, secondAt);                                       \
    }

DELTA_RULE(4)
DELTA_RULE(8)
DELTA_RULE(10)
DELTA_RULE(12)
DELTA_RULE(16)
DELTA_RULE(32)
#undef DELTA_RULE

// Chunked WY gated delta rule for prompts of 64+ tokens on Ampere and later (headDim == 128).
// Breaks the token-by-token recurrence into chunks of DELTA_CHUNK = 64 tokens so intra-chunk
// products and inter-chunk state updates run on FP16 tensor cores while keeping state S in FP32
// registers across chunks and rescaling dynamically per chunk for full FP32 dynamic range.
#define DELTA_CHUNK 64

struct DeltaChunkDecay {
    float g_init[DELTA_CHUNK];
    float g_end[DELTA_CHUNK];
    float g_chunk;
    float w_scale;
    float u_scale;
    int len;
};

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void delta_mma_f16(float* d, const unsigned* a, const unsigned* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void delta_ldm_x4(unsigned* r, const void* p) {
    unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void delta_ldm_x2(unsigned* r, const void* p) {
    unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}

__device__ __forceinline__ void delta_ldm_x2_trans(unsigned* r, const void* p) {
    unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}

__device__ __forceinline__ void delta_ldm_x4_trans(unsigned* r, const void* p) {
    unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

// fmaxf(0, NaN) is zero. Keep a NaN through both reductions so the scan
// retries the strip even if only one element of a tile is NaN.
__device__ __forceinline__ float delta_max(float a, float b) {
    float m;
    asm("max.NaN.f32 %0, %1, %2;" : "=f"(m) : "f"(a), "f"(b));
    return m;
}

// Unsigned bits order nonnegative magnitudes numerically, with NaNs above infinity.
template <int Warps>
__device__ __forceinline__ float delta_block_max(float v, float (&partial)[Warps]) {
    v = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(v)));
    if (threadIdx.x % WARP == 0) partial[threadIdx.x / WARP] = v;
    __syncthreads();
    float m = 0.0f;
    #pragma unroll
    for (int i = 0; i < Warps; i++) m = delta_max(m, partial[i]);
    __syncthreads();
    return m;
}

__device__ __forceinline__ float delta_f16_scale(float amax) {
    // Both the scale and its reciprocal must fit in float, even for tiny nonzero values.
    return (!(amax <= 1024.0f) || (amax > 0.0f && amax < 1e-2f)) ? delta_max(0x1p-126f, amax / 1024.0f) : 1.0f;
}
#endif

// Stage 1: fully parallel over (chunk, valueHead). Computes W = (I + M)^{-1} (share * g_init * K),
// U = (I + M)^{-1} (share * V), and causal A = tril(g * Q K^T) using 16x16->32x32->64x64
// block-recursive lower-triangular inversion. grid = (numChunks, valueHeads), blockDim = 128.
// Shared memory: 45,584 B (fits default 48 KiB on every sm_80+ card).
extern "C" __global__ void delta_prep_tc(
    const float* __restrict__ mixed, const float* __restrict__ beta, const float* __restrict__ alpha,
    const float* __restrict__ decayBias, const float* __restrict__ decayFactor,
    int row0, int n, int keyHeads, int valueHeads, int headDim,
    __half* __restrict__ W_out, __half* __restrict__ U_out, __half* __restrict__ A_out,
    DeltaChunkDecay* __restrict__ decays_out) {
#if __CUDA_ARCH__ >= 800
    const int cid = blockIdx.x, h = blockIdx.y;
    const int cStart = cid * DELTA_CHUNK, L = min(DELTA_CHUNK, n - cStart);
    if (L <= 0) return;

    const int keyDim = keyHeads * headDim, valueDim = valueHeads * headDim, mixedDim = 2 * keyDim + valueDim;
    const int kh = h % keyHeads, numChunks = (n + DELTA_CHUNK - 1) / DELTA_CHUNK;
    const size_t chunkIdx = (size_t)h * numChunks + cid;

    __shared__ float s_g[DELTA_CHUNK], s_share[DELTA_CHUNK], s_ginit[DELTA_CHUNK], s_partial[4];
    __shared__ int   s_seg[DELTA_CHUNK];
    __shared__ __half s_X[DELTA_CHUNK][136];
    __shared__ union {
        __half Q[DELTA_CHUNK][136];
        struct { __half M[DELTA_CHUNK][72]; __half T[DELTA_CHUNK][72]; } inv;
    } u;
    __shared__ float s_diagM[4][16][17];
    __shared__ float s_diagT[4][16][17];

    const int tid = threadIdx.x, warp = tid / WARP, lane = tid % WARP, g = lane / 4, t = lane % 4;
    const int vecPerRow = headDim / 4;
    const float bias = decayBias[h], factor = decayFactor[h];

    if (tid < DELTA_CHUNK) {
        if (tid < L) {
            const size_t row = (size_t)row0 + cStart + tid;
            s_share[tid] = 1.0f / (1.0f + expf(-beta[row * valueHeads + h]));
            const float lift = alpha[row * valueHeads + h] + bias;
            s_g[tid] = (lift > 20.0f ? lift : log1pf(expf(lift))) * factor;
        } else {
            s_share[tid] = 0.0f;
            s_g[tid] = 0.0f;
            s_seg[tid] = 0;
        }
    }
    for (int idx = tid; idx < DELTA_CHUNK * vecPerRow; idx += 128) {
        const int r = idx / vecPerRow, c4 = (idx % vecPerRow) * 4;
        if (r < L) {
            const size_t row = (size_t)row0 + cStart + r;
            const float4 qv = *reinterpret_cast<const float4*>(mixed + row * mixedDim + kh * headDim + c4);
            const float4 kv = *reinterpret_cast<const float4*>(mixed + row * mixedDim + keyDim + kh * headDim + c4);
            *reinterpret_cast<half2*>(&u.Q[r][c4 + 0]) = __floats2half2_rn(qv.x, qv.y);
            *reinterpret_cast<half2*>(&u.Q[r][c4 + 2]) = __floats2half2_rn(qv.z, qv.w);
            *reinterpret_cast<half2*>(&s_X[r][c4 + 0]) = __floats2half2_rn(kv.x, kv.y);
            *reinterpret_cast<half2*>(&s_X[r][c4 + 2]) = __floats2half2_rn(kv.z, kv.w);
        } else {
            *reinterpret_cast<uint2*>(&u.Q[r][c4]) = make_uint2(0, 0);
            *reinterpret_cast<uint2*>(&s_X[r][c4]) = make_uint2(0, 0);
        }
    }
    __syncthreads();

    // Segment-safe log-decay prefix sum: a token with gamma <= -90 resets decay to 0 without losing precision.
    if (tid == 0) {
        float acc = 0.0f;
        int seg = 0;
        for (int i = 0; i < L; i++) {
            const float gam = s_g[i];
            if (gam <= -90.0f) { seg++; acc = 0.0f; } else acc += gam;
            s_seg[i] = seg;
            s_g[i] = acc;
        }
    }
    __syncthreads();
    if (tid < DELTA_CHUNK) {
        DeltaChunkDecay* cd = decays_out + chunkIdx;
        const int lastSeg = s_seg[L - 1];
        const float lastG = s_g[L - 1];
        if (tid < L) {
            const float gi = (s_seg[tid] == 0) ? expf(s_g[tid]) : 0.0f;
            s_ginit[tid] = gi;
            cd->g_init[tid] = gi;
            cd->g_end[tid] = (s_seg[tid] == lastSeg) ? expf(lastG - s_g[tid]) : 0.0f;
        } else {
            s_ginit[tid] = 0.0f;
            cd->g_init[tid] = 0.0f;
            cd->g_end[tid] = 0.0f;
        }
        if (tid == 0) {
            cd->len = L;
            cd->g_chunk = (lastSeg == 0) ? expf(lastG) : 0.0f;
        }
    }

    // KK^T and QK^T (64 x 64) via FP16 MMA
    float kk[8][4], qk[8][4];
    #pragma unroll
    for (int j = 0; j < 8; j++)
        #pragma unroll
        for (int e = 0; e < 4; e++) { kk[j][e] = 0.0f; qk[j][e] = 0.0f; }
    const int rowBase = warp * 16;
    for (int k0 = 0; k0 < headDim; k0 += 16) {
        unsigned ak[4], aq[4];
        delta_ldm_x4(ak, &s_X[rowBase + (lane & 7) + ((lane >> 3) & 1) * 8][k0 + ((lane >> 4) & 1) * 8]);
        delta_ldm_x4(aq, &u.Q[rowBase + (lane & 7) + ((lane >> 3) & 1) * 8][k0 + ((lane >> 4) & 1) * 8]);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            unsigned bk[2];
            delta_ldm_x2(bk, &s_X[j * 8 + (lane & 7)][k0 + ((lane >> 3) & 1) * 8]);
            delta_mma_f16(kk[j], ak, bk);
            delta_mma_f16(qk[j], aq, bk);
        }
    }
    __syncthreads();

    __half* A_dst = A_out + chunkIdx * (DELTA_CHUNK * DELTA_CHUNK);
    const int r0 = rowBase + g, r1 = rowBase + g + 8;
    const float gr0 = s_g[r0], gr1 = s_g[r1], sh0 = s_share[r0], sh1 = s_share[r1];
    const int seg0 = s_seg[r0], seg1 = s_seg[r1];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        const int c0 = j * 8 + 2 * t, c1 = c0 + 1;
        const float d00 = (r0 < L && c0 <= r0 && seg0 == s_seg[c0]) ? (c0 == r0 ? 1.0f : expf(gr0 - s_g[c0])) : 0.0f;
        const float d01 = (r0 < L && c1 <= r0 && seg0 == s_seg[c1]) ? (c1 == r0 ? 1.0f : expf(gr0 - s_g[c1])) : 0.0f;
        const float d10 = (r1 < L && c0 <= r1 && seg1 == s_seg[c0]) ? (c0 == r1 ? 1.0f : expf(gr1 - s_g[c0])) : 0.0f;
        const float d11 = (r1 < L && c1 <= r1 && seg1 == s_seg[c1]) ? (c1 == r1 ? 1.0f : expf(gr1 - s_g[c1])) : 0.0f;
        *reinterpret_cast<half2*>(&A_dst[r0 * DELTA_CHUNK + c0]) = __floats2half2_rn(d00 * qk[j][0], d01 * qk[j][1]);
        *reinterpret_cast<half2*>(&A_dst[r1 * DELTA_CHUNK + c0]) = __floats2half2_rn(d10 * qk[j][2], d11 * qk[j][3]);
        const float m00 = (r0 < L && c0 < r0) ? (sh0 * d00 * kk[j][0]) : 0.0f;
        const float m01 = (r0 < L && c1 < r0) ? (sh0 * d01 * kk[j][1]) : 0.0f;
        const float m10 = (r1 < L && c0 < r1) ? (sh1 * d10 * kk[j][2]) : 0.0f;
        const float m11 = (r1 < L && c1 < r1) ? (sh1 * d11 * kk[j][3]) : 0.0f;
        *reinterpret_cast<half2*>(&u.inv.M[r0][c0]) = __floats2half2_rn(m00, m01);
        *reinterpret_cast<half2*>(&u.inv.M[r1][c0]) = __floats2half2_rn(m10, m11);
        *reinterpret_cast<half2*>(&u.inv.T[r0][c0]) = make_half2(__float2half(0.0f), __float2half(0.0f));
        *reinterpret_cast<half2*>(&u.inv.T[r1][c0]) = make_half2(__float2half(0.0f), __float2half(0.0f));
        if (j / 2 == warp) {
            const int lc0 = c0 - rowBase;
            s_diagM[warp][g][lc0] = m00;
            s_diagM[warp][g][lc0 + 1] = m01;
            s_diagM[warp][g + 8][lc0] = m10;
            s_diagM[warp][g + 8][lc0 + 1] = m11;
        }
    }
    __syncthreads();

    // Parallel inversion of the four 16x16 diagonal blocks (1 warp each, 16 active lanes)
    if (lane < 16) {
        const int j = lane;
        for (int r = 0; r < 16; r++) s_diagT[warp][r][j] = (r == j) ? 1.0f : 0.0f;
        for (int r = j + 1; r < 16; r++) {
            float sum = 0.0f;
            for (int m = j; m < r; m++) sum += s_diagM[warp][r][m] * s_diagT[warp][m][j];
            s_diagT[warp][r][j] = -sum;
        }
    }
    __syncwarp();
    for (int idx = lane; idx < 16 * 8; idx += WARP) {
        const int lr = idx / 8, lc2 = (idx % 8) * 2;
        *reinterpret_cast<half2*>(&u.inv.T[rowBase + lr][rowBase + lc2]) =
            __floats2half2_rn(s_diagT[warp][lr][lc2], s_diagT[warp][lr][lc2 + 1]);
    }
    __syncthreads();

    // Merge 16x16 diagonal blocks into two 32x32 blocks: T_{b,b-1} = -T_{b,b} M_{b,b-1} T_{b-1,b-1}
    if (warp == 1 || warp == 3) {
        const int b = warp * 16, p = (warp - 1) * 16;
        unsigned am[4], bt0[2], bt1[2];
        delta_ldm_x4(am, &u.inv.M[b + (lane & 7) + ((lane >> 3) & 1) * 8][p + ((lane >> 4) & 1) * 8]);
        delta_ldm_x2_trans(bt0, &u.inv.T[p + (lane & 7) + ((lane >> 3) & 1) * 8][p + 0]);
        delta_ldm_x2_trans(bt1, &u.inv.T[p + (lane & 7) + ((lane >> 3) & 1) * 8][p + 8]);
        float p0[4] = {0, 0, 0, 0}, p1[4] = {0, 0, 0, 0};
        delta_mma_f16(p0, am, bt0);
        delta_mma_f16(p1, am, bt1);
        *reinterpret_cast<half2*>(&u.inv.M[b + g][p + 2 * t])         = __floats2half2_rn(p0[0], p0[1]);
        *reinterpret_cast<half2*>(&u.inv.M[b + g + 8][p + 2 * t])     = __floats2half2_rn(p0[2], p0[3]);
        *reinterpret_cast<half2*>(&u.inv.M[b + g][p + 8 + 2 * t])     = __floats2half2_rn(p1[0], p1[1]);
        *reinterpret_cast<half2*>(&u.inv.M[b + g + 8][p + 8 + 2 * t]) = __floats2half2_rn(p1[2], p1[3]);
        __syncwarp();
        unsigned at[4], bp0[2], bp1[2];
        delta_ldm_x4(at, &u.inv.T[b + (lane & 7) + ((lane >> 3) & 1) * 8][b + ((lane >> 4) & 1) * 8]);
        delta_ldm_x2_trans(bp0, &u.inv.M[b + (lane & 7) + ((lane >> 3) & 1) * 8][p + 0]);
        delta_ldm_x2_trans(bp1, &u.inv.M[b + (lane & 7) + ((lane >> 3) & 1) * 8][p + 8]);
        float t0[4] = {0, 0, 0, 0}, t1[4] = {0, 0, 0, 0};
        delta_mma_f16(t0, at, bp0);
        delta_mma_f16(t1, at, bp1);
        *reinterpret_cast<half2*>(&u.inv.T[b + g][p + 2 * t])         = __floats2half2_rn(-t0[0], -t0[1]);
        *reinterpret_cast<half2*>(&u.inv.T[b + g + 8][p + 2 * t])     = __floats2half2_rn(-t0[2], -t0[3]);
        *reinterpret_cast<half2*>(&u.inv.T[b + g][p + 8 + 2 * t])     = __floats2half2_rn(-t1[0], -t1[1]);
        *reinterpret_cast<half2*>(&u.inv.T[b + g + 8][p + 8 + 2 * t]) = __floats2half2_rn(-t1[2], -t1[3]);
    }
    __syncthreads();

    // Merge the two 32x32 blocks into the full 64x64 inverse: T_BL = -T_BR M_BL T_TL
    {
        const int wr = (warp / 2) * 16, wc = (warp % 2) * 16;
        float p0[4] = {0, 0, 0, 0}, p1[4] = {0, 0, 0, 0};
        for (int k0 = wc; k0 < 32; k0 += 16) {
            unsigned am[4], bt0[2], bt1[2];
            delta_ldm_x4(am, &u.inv.M[32 + wr + (lane & 7) + ((lane >> 3) & 1) * 8][k0 + ((lane >> 4) & 1) * 8]);
            delta_ldm_x2_trans(bt0, &u.inv.T[k0 + (lane & 7) + ((lane >> 3) & 1) * 8][wc + 0]);
            delta_ldm_x2_trans(bt1, &u.inv.T[k0 + (lane & 7) + ((lane >> 3) & 1) * 8][wc + 8]);
            delta_mma_f16(p0, am, bt0);
            delta_mma_f16(p1, am, bt1);
        }
        // Scratch in the unused upper-right quadrant of u.inv.M
        *reinterpret_cast<half2*>(&u.inv.M[wr + g][32 + wc + 2 * t])         = __floats2half2_rn(p0[0], p0[1]);
        *reinterpret_cast<half2*>(&u.inv.M[wr + g + 8][32 + wc + 2 * t])     = __floats2half2_rn(p0[2], p0[3]);
        *reinterpret_cast<half2*>(&u.inv.M[wr + g][32 + wc + 8 + 2 * t])     = __floats2half2_rn(p1[0], p1[1]);
        *reinterpret_cast<half2*>(&u.inv.M[wr + g + 8][32 + wc + 8 + 2 * t]) = __floats2half2_rn(p1[2], p1[3]);
    }
    __syncthreads();
    {
        const int wr = (warp / 2) * 16, wc = (warp % 2) * 16;
        float t0[4] = {0, 0, 0, 0}, t1[4] = {0, 0, 0, 0};
        for (int k0 = 0; k0 <= wr; k0 += 16) {
            unsigned at[4], bp0[2], bp1[2];
            delta_ldm_x4(at, &u.inv.T[32 + wr + (lane & 7) + ((lane >> 3) & 1) * 8][32 + k0 + ((lane >> 4) & 1) * 8]);
            delta_ldm_x2_trans(bp0, &u.inv.M[k0 + (lane & 7) + ((lane >> 3) & 1) * 8][32 + wc + 0]);
            delta_ldm_x2_trans(bp1, &u.inv.M[k0 + (lane & 7) + ((lane >> 3) & 1) * 8][32 + wc + 8]);
            delta_mma_f16(t0, at, bp0);
            delta_mma_f16(t1, at, bp1);
        }
        *reinterpret_cast<half2*>(&u.inv.T[32 + wr + g][wc + 2 * t])         = __floats2half2_rn(-t0[0], -t0[1]);
        *reinterpret_cast<half2*>(&u.inv.T[32 + wr + g + 8][wc + 2 * t])     = __floats2half2_rn(-t0[2], -t0[3]);
        *reinterpret_cast<half2*>(&u.inv.T[32 + wr + g][wc + 8 + 2 * t])     = __floats2half2_rn(-t1[0], -t1[1]);
        *reinterpret_cast<half2*>(&u.inv.T[32 + wr + g + 8][wc + 8 + 2 * t]) = __floats2half2_rn(-t1[2], -t1[3]);
    }

    // Scale K in place in s_X by share * g_init, avoiding a second DRAM read of K
    const int h2PerRow = headDim / 2;
    for (int idx = tid; idx < DELTA_CHUNK * h2PerRow; idx += 128) {
        const int r = idx / h2PerRow, c2 = (idx % h2PerRow) * 2;
        const float wf = s_share[r] * s_ginit[r];
        const float2 kv = __half22float2(*reinterpret_cast<const half2*>(&s_X[r][c2]));
        *reinterpret_cast<half2*>(&s_X[r][c2]) = __floats2half2_rn(kv.x * wf, kv.y * wf);
    }
    __syncthreads();

    // W = T @ K_scaled
    __half* W_dst = W_out + chunkIdx * (DELTA_CHUNK * headDim);
    for (int d0 = 0; d0 < headDim; d0 += 64) {
        float acc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) acc[j][e] = 0.0f;
        const int kEnd = min(DELTA_CHUNK, rowBase + 16);
        for (int k0 = 0; k0 < kEnd; k0 += 16) {
            unsigned a[4];
            delta_ldm_x4(a, &u.inv.T[rowBase + (lane & 7) + ((lane >> 3) & 1) * 8][k0 + ((lane >> 4) & 1) * 8]);
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                unsigned b[2];
                delta_ldm_x2_trans(b, &s_X[k0 + (lane & 7) + ((lane >> 3) & 1) * 8][d0 + j * 8]);
                delta_mma_f16(acc[j], a, b);
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const int c0 = d0 + j * 8 + 2 * t;
            *reinterpret_cast<half2*>(&W_dst[r0 * headDim + c0]) = __floats2half2_rn(acc[j][0], acc[j][1]);
            *reinterpret_cast<half2*>(&W_dst[r1 * headDim + c0]) = __floats2half2_rn(acc[j][2], acc[j][3]);
        }
    }
    __syncthreads();

    // Load V * share into s_X with dynamic per-chunk FP16 scaling if values leave [1e-2, 1024]
    float v_amax = 0.0f;
    for (int idx = tid; idx < DELTA_CHUNK * vecPerRow; idx += 128) {
        const int r = idx / vecPerRow, c4 = (idx % vecPerRow) * 4;
        if (r < L) {
            const size_t row = (size_t)row0 + cStart + r;
            const float sh = s_share[r];
            const float4 vv = *reinterpret_cast<const float4*>(mixed + row * mixedDim + 2 * keyDim + h * headDim + c4);
            const float x0 = vv.x * sh, x1 = vv.y * sh, x2 = vv.z * sh, x3 = vv.w * sh;
            v_amax = delta_max(v_amax, delta_max(delta_max(fabsf(x0), fabsf(x1)), delta_max(fabsf(x2), fabsf(x3))));
            *reinterpret_cast<half2*>(&s_X[r][c4 + 0]) = __floats2half2_rn(x0, x1);
            *reinterpret_cast<half2*>(&s_X[r][c4 + 2]) = __floats2half2_rn(x2, x3);
        } else {
            *reinterpret_cast<uint2*>(&s_X[r][c4]) = make_uint2(0, 0);
        }
    }
    v_amax = delta_block_max(v_amax, s_partial);
    const float v_scale = delta_f16_scale(v_amax);
    if (v_scale != 1.0f) {
        const float v_inv = 1.0f / v_scale;
        for (int idx = tid; idx < L * vecPerRow; idx += 128) {
            const int r = idx / vecPerRow, c4 = (idx % vecPerRow) * 4;
            const size_t row = (size_t)row0 + cStart + r;
            const float vf = s_share[r] * v_inv;
            const float4 vv = *reinterpret_cast<const float4*>(mixed + row * mixedDim + 2 * keyDim + h * headDim + c4);
            *reinterpret_cast<half2*>(&s_X[r][c4 + 0]) = __floats2half2_rn(vv.x * vf, vv.y * vf);
            *reinterpret_cast<half2*>(&s_X[r][c4 + 2]) = __floats2half2_rn(vv.z * vf, vv.w * vf);
        }
        __syncthreads();
    }

    // U = T @ V_scaled
    __half* U_dst = U_out + chunkIdx * (DELTA_CHUNK * headDim);
    for (int d0 = 0; d0 < headDim; d0 += 64) {
        float acc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) acc[j][e] = 0.0f;
        const int kEnd = min(DELTA_CHUNK, rowBase + 16);
        for (int k0 = 0; k0 < kEnd; k0 += 16) {
            unsigned a[4];
            delta_ldm_x4(a, &u.inv.T[rowBase + (lane & 7) + ((lane >> 3) & 1) * 8][k0 + ((lane >> 4) & 1) * 8]);
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                unsigned b[2];
                delta_ldm_x2_trans(b, &s_X[k0 + (lane & 7) + ((lane >> 3) & 1) * 8][d0 + j * 8]);
                delta_mma_f16(acc[j], a, b);
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const int c0 = d0 + j * 8 + 2 * t;
            *reinterpret_cast<half2*>(&U_dst[r0 * headDim + c0]) = __floats2half2_rn(acc[j][0], acc[j][1]);
            *reinterpret_cast<half2*>(&U_dst[r1 * headDim + c0]) = __floats2half2_rn(acc[j][2], acc[j][3]);
        }
    }
    if (tid == 0) {
        decays_out[chunkIdx].w_scale = 1.0f;
        decays_out[chunkIdx].u_scale = v_scale;
    }
#endif
}

// Stage 2: sequential over chunks, parallel over (64-col tile, valueHead).
// A single unusually large value can make ordinary earlier rows round to zero in
// the chunk's shared FP16 scale. Recompute this block's columns in token order.
// The scan has not yet committed any state, even when the outlier is in a later
// chunk. Each block owns its own columns of both the state and the output.
__device__ __forceinline__ void delta_precise_strip(const float* mixed, const float* beta, const float* alpha,
        const float* bias, const float* factor, float* maps, size_t mapsAt, float* out,
        int row0, int n, int keyHeads, int valueHeads) {
    const Run run = {maps, nullptr, row0, n, nullptr};
    for (int c = threadIdx.x / LANES; c < 64; c += blockDim.x / LANES)
        delta_column<128 / LANES>(mixed, beta, alpha, run, mapsAt, bias, factor, out,
                                  keyHeads, valueHeads, blockIdx.y, blockIdx.x * 64 + c);
}

// Holds S_tile (128 x 64) in FP32 registers (32 floats/thread) across all chunks of a strip.
// Two blocks fit in 100 KiB of shared memory. Keep the fallback from pushing
// the scan past 128 registers per thread and limiting it to a single block.
extern "C" __global__ void __launch_bounds__(256, 2) delta_scan_tc(
    const float* __restrict__ mixed, float* __restrict__ maps, size_t mapsAt,
    const __half* __restrict__ W_in, const __half* __restrict__ U_in, const __half* __restrict__ A_in,
    const DeltaChunkDecay* __restrict__ decays_in, float* __restrict__ out,
    int row0, int n, int keyHeads, int valueHeads, int headDim,
    const float* beta, const float* alpha, const float* bias, const float* factor) {
#if __CUDA_ARCH__ >= 800
    // Only 128-wide heads enter this scan. Keep the tile loops static so the
    // compiler can schedule the matrix loads across the inner products.
    constexpr int D = 128;
    const int cBase = blockIdx.x * 64, h = blockIdx.y, kh = h % keyHeads;
    const int keyDim = keyHeads * headDim, valueDim = valueHeads * headDim, mixedDim = 2 * keyDim + valueDim;
    const int numChunks = (n + DELTA_CHUNK - 1) / DELTA_CHUNK;
    const float scale = rsqrtf((float)headDim);

    __shared__ __half s_S[128][72];
    __shared__ __half s_E[DELTA_CHUNK][72];
    __shared__ __half s_X[DELTA_CHUNK][136];
    __shared__ float s_ginit[DELTA_CHUNK], s_gend[DELTA_CHUNK], s_partial[8];

    const int tid = threadIdx.x, warp = tid / WARP, lane = tid % WARP, g = lane / 4, t = lane % 4;
    const int wy = warp / 2, wx = warp % 2, vecPerRow = D / 4, h8PerRow = D / 8;

    float S_reg[2][4][4];
    float* headMap = layer_of(maps, mapsAt) + (size_t)h * headDim * headDim;
    const int sRowBase = wy * 32, sColOff = wx * 32;
    #pragma unroll
    for (int mr = 0; mr < 2; mr++) {
        const int r0 = sRowBase + mr * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int nc = 0; nc < 4; nc++) {
            const int c0 = cBase + sColOff + nc * 8 + 2 * t, c1 = c0 + 1;
            S_reg[mr][nc][0] = headMap[(size_t)c0 * headDim + r0];
            S_reg[mr][nc][1] = headMap[(size_t)c1 * headDim + r0];
            S_reg[mr][nc][2] = headMap[(size_t)c0 * headDim + r1];
            S_reg[mr][nc][3] = headMap[(size_t)c1 * headDim + r1];
        }
    }

    const int rowBase = wy * 16, cr0 = rowBase + g, cr1 = cr0 + 8;
    for (int cid = 0; cid < numChunks; cid++) {
        const int cStart = cid * DELTA_CHUNK;
        const size_t chunkIdx = (size_t)h * numChunks + cid;
        const DeltaChunkDecay* cd = decays_in + chunkIdx;
        const int L = cd->len;
        const float gc = cd->g_chunk, w_scale = cd->w_scale, u_scale = cd->u_scale;
        if (tid < DELTA_CHUNK) {
            s_ginit[tid] = cd->g_init[tid];
            s_gend[tid] = cd->g_end[tid];
        }

        float smax = 0.0f;
        #pragma unroll
        for (int mr = 0; mr < 2; mr++)
            #pragma unroll
            for (int nc = 0; nc < 4; nc++)
                #pragma unroll
                for (int e = 0; e < 4; e++) smax = delta_max(smax, fabsf(S_reg[mr][nc][e]));
        smax = delta_block_max(smax, s_partial);
        if (!(u_scale <= 1.0f && smax <= 1024.0f)) {
            delta_precise_strip(mixed, beta, alpha, bias, factor, maps, mapsAt, out, row0, n, keyHeads, valueHeads);
            return;
        }
        const float s_scale = delta_f16_scale(smax), s_inv = 1.0f / s_scale;
        #pragma unroll
        for (int mr = 0; mr < 2; mr++) {
            const int r0 = sRowBase + mr * 16 + g, r1 = r0 + 8;
            #pragma unroll
            for (int nc = 0; nc < 4; nc++) {
                const int c0 = sColOff + nc * 8 + 2 * t;
                *reinterpret_cast<half2*>(&s_S[r0][c0]) = __floats2half2_rn(S_reg[mr][nc][0] * s_inv, S_reg[mr][nc][1] * s_inv);
                *reinterpret_cast<half2*>(&s_S[r1][c0]) = __floats2half2_rn(S_reg[mr][nc][2] * s_inv, S_reg[mr][nc][3] * s_inv);
            }
        }
        const __half* W_c = W_in + chunkIdx * (DELTA_CHUNK * headDim);
        for (int idx = tid; idx < DELTA_CHUNK * h8PerRow; idx += 256) {
            const int r = idx / h8PerRow, c8 = (idx % h8PerRow) * 8;
            *reinterpret_cast<uint4*>(&s_X[r][c8]) = *reinterpret_cast<const uint4*>(&W_c[r * headDim + c8]);
        }
        __syncthreads();

        float ws[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) ws[j][e] = 0.0f;
        for (int k0 = 0; k0 < D; k0 += 16) {
            unsigned a[4];
            delta_ldm_x4(a, &s_X[rowBase + (lane & 7) + ((lane >> 3) & 1) * 8][k0 + ((lane >> 4) & 1) * 8]);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                unsigned b[2];
                delta_ldm_x2_trans(b, &s_S[k0 + (lane & 7) + ((lane >> 3) & 1) * 8][sColOff + j * 8]);
                delta_mma_f16(ws[j], a, b);
            }
        }

        const __half* U_c = U_in + chunkIdx * (DELTA_CHUNK * headDim);
        const float ws_mul = w_scale * s_scale;
        float e_reg[4][4], emax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const int c0 = sColOff + j * 8 + 2 * t;
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&U_c[cr0 * headDim + cBase + c0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&U_c[cr1 * headDim + cBase + c0]));
            e_reg[j][0] = u_scale * f0.x - ws_mul * ws[j][0];
            e_reg[j][1] = u_scale * f0.y - ws_mul * ws[j][1];
            e_reg[j][2] = u_scale * f1.x - ws_mul * ws[j][2];
            e_reg[j][3] = u_scale * f1.y - ws_mul * ws[j][3];
            #pragma unroll
            for (int e = 0; e < 4; e++) emax = delta_max(emax, fabsf(e_reg[j][e]));
        }
        __syncthreads();

        emax = delta_block_max(emax, s_partial);
        if (!(emax <= 1024.0f)) {
            delta_precise_strip(mixed, beta, alpha, bias, factor, maps, mapsAt, out, row0, n, keyHeads, valueHeads);
            return;
        }
        const float e_scale = delta_f16_scale(emax), e_inv = 1.0f / e_scale;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const int c0 = sColOff + j * 8 + 2 * t;
            *reinterpret_cast<half2*>(&s_E[cr0][c0]) = __floats2half2_rn(e_reg[j][0] * e_inv, e_reg[j][1] * e_inv);
            *reinterpret_cast<half2*>(&s_E[cr1][c0]) = __floats2half2_rn(e_reg[j][2] * e_inv, e_reg[j][3] * e_inv);
        }

        for (int idx = tid; idx < DELTA_CHUNK * vecPerRow; idx += 256) {
            const int r = idx / vecPerRow, c4 = (idx % vecPerRow) * 4;
            if (r < L) {
                const size_t row = (size_t)row0 + cStart + r;
                const float4 qv = *reinterpret_cast<const float4*>(mixed + row * mixedDim + kh * headDim + c4);
                *reinterpret_cast<half2*>(&s_X[r][c4 + 0]) = __floats2half2_rn(qv.x, qv.y);
                *reinterpret_cast<half2*>(&s_X[r][c4 + 2]) = __floats2half2_rn(qv.z, qv.w);
            } else {
                *reinterpret_cast<uint2*>(&s_X[r][c4]) = make_uint2(0, 0);
            }
        }
        __syncthreads();

        float oacc[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) oacc[j][e] = 0.0f;
        for (int k0 = 0; k0 < D; k0 += 16) {
            unsigned a[4];
            delta_ldm_x4(a, &s_X[rowBase + (lane & 7) + ((lane >> 3) & 1) * 8][k0 + ((lane >> 4) & 1) * 8]);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                unsigned b[2];
                delta_ldm_x2_trans(b, &s_S[k0 + (lane & 7) + ((lane >> 3) & 1) * 8][sColOff + j * 8]);
                delta_mma_f16(oacc[j], a, b);
            }
        }
        const float gi0 = s_ginit[cr0] * s_scale, gi1 = s_ginit[cr1] * s_scale;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            oacc[j][0] *= gi0; oacc[j][1] *= gi0;
            oacc[j][2] *= gi1; oacc[j][3] *= gi1;
        }
        __syncthreads();

        const __half* A_c = A_in + chunkIdx * (DELTA_CHUNK * DELTA_CHUNK);
        for (int idx = tid; idx < DELTA_CHUNK * 8; idx += 256) {
            const int r = idx / 8, c8 = (idx % 8) * 8;
            *reinterpret_cast<uint4*>(&s_X[r][c8]) = *reinterpret_cast<const uint4*>(&A_c[r * DELTA_CHUNK + c8]);
        }
        __syncthreads();

        float ae[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) ae[j][e] = 0.0f;
        const int aEnd = min(DELTA_CHUNK, rowBase + 16);
        for (int k0 = 0; k0 < aEnd; k0 += 16) {
            unsigned a[4];
            delta_ldm_x4(a, &s_X[rowBase + (lane & 7) + ((lane >> 3) & 1) * 8][k0 + ((lane >> 4) & 1) * 8]);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                unsigned b[2];
                delta_ldm_x2_trans(b, &s_E[k0 + (lane & 7) + ((lane >> 3) & 1) * 8][sColOff + j * 8]);
                delta_mma_f16(ae[j], a, b);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const int c0 = cBase + sColOff + j * 8 + 2 * t;
            if (cr0 < L) *reinterpret_cast<float2*>(out + ((size_t)row0 + cStart + cr0) * valueDim + h * headDim + c0) =
                make_float2((oacc[j][0] + e_scale * ae[j][0]) * scale, (oacc[j][1] + e_scale * ae[j][1]) * scale);
            if (cr1 < L) *reinterpret_cast<float2*>(out + ((size_t)row0 + cStart + cr1) * valueDim + h * headDim + c0) =
                make_float2((oacc[j][2] + e_scale * ae[j][2]) * scale, (oacc[j][3] + e_scale * ae[j][3]) * scale);
        }
        __syncthreads();

        for (int idx = tid; idx < DELTA_CHUNK * vecPerRow; idx += 256) {
            const int r = idx / vecPerRow, c4 = (idx % vecPerRow) * 4;
            if (r < L) {
                const size_t row = (size_t)row0 + cStart + r;
                const float ge = s_gend[r];
                const float4 kv = *reinterpret_cast<const float4*>(mixed + row * mixedDim + keyDim + kh * headDim + c4);
                *reinterpret_cast<half2*>(&s_X[r][c4 + 0]) = __floats2half2_rn(kv.x * ge, kv.y * ge);
                *reinterpret_cast<half2*>(&s_X[r][c4 + 2]) = __floats2half2_rn(kv.z * ge, kv.w * ge);
            } else {
                *reinterpret_cast<uint2*>(&s_X[r][c4]) = make_uint2(0, 0);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int mr = 0; mr < 2; mr++) {
            float dS[4][4];
            #pragma unroll
            for (int nc = 0; nc < 4; nc++)
                #pragma unroll
                for (int e = 0; e < 4; e++) dS[nc][e] = 0.0f;
            const int sRow = sRowBase + mr * 16;
            for (int k0 = 0; k0 < L; k0 += 16) {
                unsigned a[4];
                delta_ldm_x4_trans(a, &s_X[k0 + (lane & 7) + ((lane >> 4) & 1) * 8][sRow + ((lane >> 3) & 1) * 8]);
                #pragma unroll
                for (int nc = 0; nc < 4; nc++) {
                    unsigned b[2];
                    delta_ldm_x2_trans(b, &s_E[k0 + (lane & 7) + ((lane >> 3) & 1) * 8][sColOff + nc * 8]);
                    delta_mma_f16(dS[nc], a, b);
                }
            }
            #pragma unroll
            for (int nc = 0; nc < 4; nc++)
                #pragma unroll
                for (int e = 0; e < 4; e++) S_reg[mr][nc][e] = gc * S_reg[mr][nc][e] + e_scale * dS[nc][e];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mr = 0; mr < 2; mr++) {
        const int r0 = sRowBase + mr * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int nc = 0; nc < 4; nc++) {
            const int c0 = cBase + sColOff + nc * 8 + 2 * t, c1 = c0 + 1;
            headMap[(size_t)c0 * headDim + r0] = S_reg[mr][nc][0];
            headMap[(size_t)c1 * headDim + r0] = S_reg[mr][nc][1];
            headMap[(size_t)c0 * headDim + r1] = S_reg[mr][nc][2];
            headMap[(size_t)c1 * headDim + r1] = S_reg[mr][nc][3];
        }
    }
#endif
}

// What was read, per head: brought to root mean square one, times the gain, times silu(gate).
// In place. One block per head of a row: grid = (valueHeads, rows), blockDim as in delta_mix.
extern "C" __global__ void delta_finish(float* out, const float* gate, const float* gain, int valueHeads, int headDim,
                                        float eps, int sigmoidGate) {
    __shared__ NormPartial partial;
    const size_t base = ((size_t)blockIdx.y * valueHeads + blockIdx.x) * headDim;
    if (headDim <= blockDim.x) {
        const int i = threadIdx.x;
        const bool live = i < headDim;
        const float v = live ? out[base + i] : 0.0f;
        const float ss = block_sum(v * v, partial.f);
        float scaled;
        if (isinf(ss)) {
            const double scale = 1.0 / sqrt(block_sum_f64((double)v * (double)v, partial.d) / (double)headDim + (double)eps);
            scaled = (float)((double)v * scale);
        } else {
            scaled = v * rsqrtf(ss / (float)headDim + eps);
        }
        if (live) out[base + i] = scaled * gain[i] * (sigmoidGate ? 1.0f / (1.0f + expf(-gate[base + i])) : silu(gate[base + i]));
        return;
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < headDim; i += blockDim.x) { const float v = out[base + i]; ss += v * v; }
    ss = block_sum(ss, partial.f);
    if (isinf(ss)) {
        double ss64 = 0.0;
        for (int i = threadIdx.x; i < headDim; i += blockDim.x) { const double v = (double)out[base + i]; ss64 += v * v; }
        const double scale = 1.0 / sqrt(block_sum_f64(ss64, partial.d) / (double)headDim + (double)eps);
        for (int i = threadIdx.x; i < headDim; i += blockDim.x) {
            const float g = gate[base + i];
            out[base + i] = (float)((double)out[base + i] * scale) * gain[i] * (sigmoidGate ? 1.0f / (1.0f + expf(-g)) : silu(g));
        }
    } else {
        const float scale = rsqrtf(ss / (float)headDim + eps);
        for (int i = threadIdx.x; i < headDim; i += blockDim.x) {
            const float g = gate[base + i];
            out[base + i] = out[base + i] * scale * gain[i] * (sigmoidGate ? 1.0f / (1.0f + expf(-g)) : silu(g));
        }
    }
}

// ---- LFM ----

// For the rows `first` onwards: per channel, the convolution of the products b * x, times c.
// When the entire run is available (`centred`), align the middle tap with the current
// row. Ignore inputs outside the run and the saved history.
// One thread per channel of a row: grid = (dim / blockDim, rows).
extern "C" __global__ void short_conv(const float* bcx, float* out, const Run* runs, int runCount, size_t inputsAt,
                                      const float* taps, int first, int dim, int kernel, int centred, int updateWindow) {
    const int row = first + blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    const Run run = run_of(runs, runCount, row);
    float acc = 0.0f;
    if (centred) {
        for (int j = 0; j < kernel; j++) {
            const int at = row + j - (kernel - 1) / 2;
            if (at >= run.row0 && at < run.row0 + run.n) acc += conv_input<true>(bcx, at, dim, c) * taps[(size_t)c * kernel + j];
        }
    } else {
        acc = convolved<true>(bcx, run, inputsAt, taps, row, dim, kernel, c);
        if (updateWindow && kernel > 1) {
            float* kept = layer_of(run.inputs, inputsAt);
            for (int j = 0; j < kernel - 2; j++) kept[(size_t)j * dim + c] = kept[(size_t)(j + 1) * dim + c];
            kept[(size_t)(kernel - 2) * dim + c] = conv_input<true>(bcx, row, dim, c);
        }
    }
    out[(size_t)row * dim + c] = bcx[(size_t)row * 3 * dim + dim + c] * acc;
}

// As `delta_window_check` where there are proposals to check, and with no buffers where there are none.
extern "C" __global__ void short_window(const float* bcx, const Run* runs, size_t inputsAt, int dim, int kernel,
                                        float* first, int firstAt, float* second, int secondAt) {
    keep_window<true>(bcx, runs, inputsAt, dim, kernel, first, firstAt, second, secondAt);
}
