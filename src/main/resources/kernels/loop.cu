// The operations of a looped model (Inkling 2), as scallama.backend.LoopOps describes them and
// CpuLoop computes them. Compiled when a model first has such layers.
//   loop_mix            attention over depth: a row's saved states and what it is now
//   loop_move           a vector of every row from one place in its row to another
//   loop_pair, _gate    the gate between passes, around its three small products
//   loop_clip           heads shortened to a threshold
//   loop_conv, _keep    causal convolution and saved inputs for the next pass
//   loop_attend_*       attention with weights by distance, a sink, and a score that reads nothing

#include "quantize_rows.cuh"
#include "normalization.cuh"

#define MIX_STATES 8  // the most states a row reads: its saved blocks and what it is now
#define MIX_QUERIES 4 // and the most queries that read them
#define MIX_REG_CHUNKS 3 // 3 float4s per thread at blockDim = 512 covers up to 6,144 floats
#define STATE_EPS 1e-6f

union LoopNormPartial {
    float f[16];
    double d[16];
};

// Scores `count` saved states and `now` against one query vector in a single float4-vectorized
// pass with two barriers total (no barrier inside the state loop). blockDim <= 512 (<= 16 warps).
__device__ __forceinline__ void mix_shares(const float* saved, int count, const float* now, const float* query, int dim,
                                           float* shares, float (&partial)[2 * MIX_STATES][16]) {
    const int tid = threadIdx.x, B = blockDim.x, warp = tid / WARP, lane = tid % WARP, warps = B / WARP;
    float sq[MIX_STATES], dt[MIX_STATES];
    #pragma unroll
    for (int s = 0; s < MIX_STATES; s++) { sq[s] = 0.0f; dt[s] = 0.0f; }
    const bool vec = (dim & 3) == 0 && ((((count > 0 ? (size_t)saved : 0) | (size_t)now | (size_t)query) & 15) == 0);
    if (vec) {
        const int n4 = dim >> 2;
        const float4* q4 = reinterpret_cast<const float4*>(query);
        for (int i = tid; i < n4; i += B) {
            const float4 qv = q4[i];
            #pragma unroll
            for (int s = 0; s < MIX_STATES; s++) if (s <= count) {
                const float4 sv = reinterpret_cast<const float4*>(s < count ? saved + (size_t)s * dim : now)[i];
                sq[s] += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
                dt[s] += sv.x * qv.x + sv.y * qv.y + sv.z * qv.z + sv.w * qv.w;
            }
        }
    } else {
        for (int i = tid; i < dim; i += B) {
            const float qv = query[i];
            #pragma unroll
            for (int s = 0; s < MIX_STATES; s++) if (s <= count) {
                const float sv = (s < count ? saved + (size_t)s * dim : now)[i];
                sq[s] += sv * sv;
                dt[s] += sv * qv;
            }
        }
    }
    #pragma unroll
    for (int s = 0; s < MIX_STATES; s++) if (s <= count) {
        const float vs = warp_sum(sq[s]), vd = warp_sum(dt[s]);
        if (lane == 0) { partial[2 * s][warp] = vs; partial[2 * s + 1][warp] = vd; }
    }
    __syncthreads();
    if (tid < MIX_STATES) {
        const bool active = tid <= count;
        float ss = 0.0f, dd = 0.0f;
        if (active) {
            for (int w = 0; w < warps; w++) { ss += partial[2 * tid][w]; dd += partial[2 * tid + 1][w]; }
        }
        const float unit = active ? (1.0f / sqrtf(ss / (float)dim + STATE_EPS)) : 0.0f;
        const float score = active ? (dd * unit * rsqrtf((float)dim)) : -3.402823466e38f;
        float top = score;
        top = fmaxf(top, __shfl_xor_sync(0xffu, top, 4));
        top = fmaxf(top, __shfl_xor_sync(0xffu, top, 2));
        top = fmaxf(top, __shfl_xor_sync(0xffu, top, 1));
        const float ex = active ? expf(score - top) : 0.0f;
        float all = ex;
        all += __shfl_xor_sync(0xffu, all, 4);
        all += __shfl_xor_sync(0xffu, all, 2);
        all += __shfl_xor_sync(0xffu, all, 1);
        if (active) shares[tid] = ex * unit / all;
    }
    __syncthreads();
}

// Writes the weighted combination of `saved[0..count-1]` and `now` to `out` (may alias `now`).
__device__ __forceinline__ void mix_write(const float* saved, int count, const float* now, const float* shares, float* out, int dim) {
    const int tid = threadIdx.x, B = blockDim.x;
    const bool vec = (dim & 3) == 0 && ((((count > 0 ? (size_t)saved : 0) | (size_t)now | (size_t)out) & 15) == 0);
    if (vec) {
        const int n4 = dim >> 2;
        float4* o4 = reinterpret_cast<float4*>(out);
        for (int i = tid; i < n4; i += B) {
            float4 m = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s <= count; s++) {
                const float sh = shares[s];
                const float4 sv = reinterpret_cast<const float4*>(s < count ? saved + (size_t)s * dim : now)[i];
                m.x += sh * sv.x; m.y += sh * sv.y; m.z += sh * sv.z; m.w += sh * sv.w;
            }
            o4[i] = m;
        }
    } else {
        for (int i = tid; i < dim; i += B) {
            float m = 0.0f;
            for (int s = 0; s <= count; s++) m += shares[s] * (s < count ? saved + (size_t)s * dim : now)[i];
            out[i] = m;
        }
    }
}

// Attention over depth for one query of one row: grid = (queryCount, rows), blockDim = 512.
// `out0` may alias `cur` when `queryCount == 1`.
extern "C" __global__ void loop_mix(const float* blocks, int blockStride, int blockAt, int count, const float* cur, int curStride, int curAt,
                                    const float* __restrict__ queries, int queryCount, float* out0, float* out1, float* out2, float* out3, int dim) {
    __shared__ float partial[2 * MIX_STATES][16];
    __shared__ float shares[MIX_STATES];
    const int q = blockIdx.x;
    const size_t row = blockIdx.y;
    const float* saved = blocks + row * blockStride + blockAt;
    const float* now = cur + row * curStride + curAt;
    float* dst = q == 0 ? out0 : (q == 1 ? out1 : (q == 2 ? out2 : out3));
    mix_shares(saved, count, now, queries + (size_t)q * dim, dim, shares, partial);
    mix_write(saved, count, now, shares, dst + row * dim, dim);
}

// Mix two sets of states over depth in one launch. Blocks with blockIdx.x in [0, 4)
// mix messages from the previous pass. Blocks in [4, 4 + inpCount) mix the layer's
// inputs from saved blocks and cur.
// grid = (4 + inpCount, rows), blockDim = 512.
extern "C" __global__ void loop_mix_pair(const float* __restrict__ blocks, int blockStride, int blockAt, int blockCount, const float* __restrict__ cur,
                                         int heardAt, int heardCount, int heardEndAt, const float* __restrict__ msgQueries, const float* __restrict__ inpQueries,
                                         float* msg0, float* msg1, float* msg2, float* msg3,
                                         float* out0, float* out1, float* out2, int dim) {
    __shared__ float partial[2 * MIX_STATES][16];
    __shared__ float shares[MIX_STATES];
    const int bid = blockIdx.x;
    const size_t row = blockIdx.y;
    if (bid < 4) {
        const float* saved = blocks + row * blockStride + heardAt;
        const float* now = blocks + row * blockStride + heardEndAt;
        float* dst = bid == 0 ? msg0 : (bid == 1 ? msg1 : (bid == 2 ? msg2 : msg3));
        mix_shares(saved, heardCount, now, msgQueries + (size_t)bid * dim, dim, shares, partial);
        mix_write(saved, heardCount, now, shares, dst + row * dim, dim);
    } else {
        const int q = bid - 4;
        const float* saved = blocks + row * blockStride + blockAt;
        const float* now = cur + row * dim;
        float* dst = q == 0 ? out0 : (q == 1 ? out1 : out2);
        mix_shares(saved, blockCount, now, inpQueries + (size_t)q * dim, dim, shares, partial);
        mix_write(saved, blockCount, now, shares, dst + row * dim, dim);
    }
}

// Fused depth mix + RMS norm + integer quantization (with optional normalized float output `keepOut`
// for the FFN router). One block per (query, row): grid = (queryCount, n), blockDim = 512;
// dim a multiple of 32, dim <= 512 * 4 * MIX_REG_CHUNKS, 16-byte aligned pointers.
extern "C" __global__ void loop_mix_norm_quant(const float* __restrict__ blocks, int blockStride, int blockAt, int count,
                                               const float* __restrict__ cur, int curStride, int curAt, const float* __restrict__ queries,
                                               const float* __restrict__ gain0, const float* __restrict__ gain1, const float* __restrict__ gain2, float* keepOut,
                                               RowCode* __restrict__ xq, float* __restrict__ xd, float* __restrict__ xs, int n, int dim, float eps) {
    __shared__ float partial[2 * MIX_STATES][16];
    __shared__ float shares[MIX_STATES];
    __shared__ LoopNormPartial normPartial;
    const int tid = threadIdx.x, B = blockDim.x;
    const int q = blockIdx.x;
    const size_t row = blockIdx.y;
    const float* saved = blocks + row * blockStride + blockAt;
    const float* now = cur + row * curStride + curAt;
    mix_shares(saved, count, now, queries + (size_t)q * dim, dim, shares, partial);

    const float* gain = q == 0 ? gain0 : (q == 1 ? gain1 : gain2);
    const int n4 = dim >> 2;
    float4 reg[MIX_REG_CHUNKS];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < MIX_REG_CHUNKS; k++) {
        const int i = tid + k * B;
        if (i < n4) {
            float4 m = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s <= count; s++) {
                const float sh = shares[s];
                const float4 sv = reinterpret_cast<const float4*>(s < count ? saved + (size_t)s * dim : now)[i];
                m.x += sh * sv.x; m.y += sh * sv.y; m.z += sh * sv.z; m.w += sh * sv.w;
            }
            reg[k] = m;
            ss += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
        }
    }
    ss = block_sum(ss, normPartial.f);
    RowCode* xqQ = xq + (size_t)q * n * dim;
    float* xdQ = xd + (size_t)q * n * (dim / WARP);
    float* xsQ = xs + (size_t)q * n * (dim / WARP);
    const float4* g4 = reinterpret_cast<const float4*>(gain);
    float4* keep4 = (keepOut && q == 0) ? reinterpret_cast<float4*>(keepOut + row * dim) : nullptr;
    if (isinf(ss)) {
        double ss64 = 0.0;
        #pragma unroll
        for (int k = 0; k < MIX_REG_CHUNKS; k++) {
            const int i = tid + k * B;
            if (i < n4) {
                const float4 m = reg[k];
                ss64 += (double)m.x * m.x + (double)m.y * m.y + (double)m.z * m.z + (double)m.w * m.w;
            }
        }
        const double scale = 1.0 / sqrt(block_sum_f64(ss64, normPartial.d) / (double)dim + (double)eps);
        #pragma unroll
        for (int k = 0; k < MIX_REG_CHUNKS; k++) {
            const int i = tid + k * B;
            if (i < n4) {
                const float4 m = reg[k], gv = g4[i];
                const float4 nv = make_float4((float)((double)m.x * scale) * gv.x, (float)((double)m.y * scale) * gv.y,
                                              (float)((double)m.z * scale) * gv.z, (float)((double)m.w * scale) * gv.w);
                if (keep4) keep4[i] = nv;
                quantize_group4(nv, row, i, dim, xqQ, xdQ, xsQ);
            }
        }
        return;
    }
    const float scale = rsqrtf(ss / (float)dim + eps);
    #pragma unroll
    for (int k = 0; k < MIX_REG_CHUNKS; k++) {
        const int i = tid + k * B;
        if (i < n4) {
            const float4 m = reg[k], gv = g4[i];
            const float4 nv = make_float4(m.x * scale * gv.x, m.y * scale * gv.y, m.z * scale * gv.z, m.w * scale * gv.w);
            if (keep4) keep4[i] = nv;
            quantize_group4(nv, row, i, dim, xqQ, xdQ, xsQ);
        }
    }
}

// Fused RMS norm + integer quantization of the three inputs (q, k, v) after listening gates.
// grid = (3, n), blockDim = 512; dim a multiple of 32, dim <= 512 * 4 * MIX_REG_CHUNKS.
extern "C" __global__ void loop_norm_quant_3(const float* __restrict__ in0, const float* __restrict__ in1, const float* __restrict__ in2,
                                             const float* __restrict__ gain0, const float* __restrict__ gain1, const float* __restrict__ gain2,
                                             RowCode* __restrict__ xq, float* __restrict__ xd, float* __restrict__ xs, int n, int dim, float eps) {
    __shared__ LoopNormPartial normPartial;
    const int tid = threadIdx.x, B = blockDim.x;
    const int q = blockIdx.x;
    const size_t row = blockIdx.y;
    const float* x = (q == 0 ? in0 : (q == 1 ? in1 : in2)) + row * dim;
    const float* g = q == 0 ? gain0 : (q == 1 ? gain1 : gain2);
    const int n4 = dim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* g4 = reinterpret_cast<const float4*>(g);
    float4 reg[MIX_REG_CHUNKS];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < MIX_REG_CHUNKS; k++) {
        const int i = tid + k * B;
        if (i < n4) {
            const float4 v = x4[i];
            reg[k] = v;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    ss = block_sum(ss, normPartial.f);
    RowCode* xqQ = xq + (size_t)q * n * dim;
    float* xdQ = xd + (size_t)q * n * (dim / WARP);
    float* xsQ = xs + (size_t)q * n * (dim / WARP);
    if (isinf(ss)) {
        const double scale = rms_scale_f64(x, dim, eps, normPartial.d);
        #pragma unroll
        for (int k = 0; k < MIX_REG_CHUNKS; k++) {
            const int i = tid + k * B;
            if (i < n4) {
                const float4 v = reg[k], gv = g4[i];
                const float4 nv = make_float4((float)((double)v.x * scale) * gv.x, (float)((double)v.y * scale) * gv.y,
                                              (float)((double)v.z * scale) * gv.z, (float)((double)v.w * scale) * gv.w);
                quantize_group4(nv, row, i, dim, xqQ, xdQ, xsQ);
            }
        }
        return;
    }
    const float scale = rsqrtf(ss / (float)dim + eps);
    #pragma unroll
    for (int k = 0; k < MIX_REG_CHUNKS; k++) {
        const int i = tid + k * B;
        if (i < n4) {
            const float4 v = reg[k], gv = g4[i];
            const float4 nv = make_float4(v.x * scale * gv.x, v.y * scale * gv.y, v.z * scale * gv.z, v.w * scale * gv.w);
            quantize_group4(nv, row, i, dim, xqQ, xdQ, xsQ);
        }
    }
}

// A vector of `dim` values of every row, from `fromAt` of the row's `fromStride` values in
// `from` to `toAt` of its `toStride` values in `to`. grid = elems / blockDim.
extern "C" __global__ void loop_move(const float* from, int fromStride, int fromAt, float* to, int toStride, int toAt, size_t elems, int dim) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elems) to[i / dim * toStride + toAt + i % dim] = from[i / dim * fromStride + fromAt + i % dim];
}

// Three row-vector moves at a pass boundary in one launch, reading all three before writing any.
extern "C" __global__ void loop_move_3(const float* f0, int fs0, int fa0, float* t0, int ts0, int ta0,
                                       const float* f1, int fs1, int fa1, float* t1, int ts1, int ta1,
                                       const float* f2, int fs2, int fa2, float* t2, int ts2, int ta2,
                                       size_t elems, int dim) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elems) return;
    const size_t r = i / dim, c = i % dim;
    const float v0 = f0[r * fs0 + fa0 + c];
    const float v1 = f1[r * fs1 + fa1 + c];
    const float v2 = f2[r * fs2 + fa2 + c];
    t0[r * ts0 + ta0 + c] = v0;
    t1[r * ts1 + ta1 + c] = v1;
    t2[r * ts2 + ta2 + c] = v2;
}

// What the gate between passes reads of a row: the row and what the pass before tells it,
// each divided by its root mean square, side by side in `both`. grid = 2 * rows: a block for
// each of the two, blockDim in whole warps.
extern "C" __global__ void loop_pair(const float* cur, const float* message, float* both, int dim) {
    __shared__ float partial[32];
    const int tid = threadIdx.x, B = blockDim.x;
    const size_t row = blockIdx.x / 2, which = blockIdx.x % 2;
    const float* from = (which == 0 ? cur : message) + row * dim;
    float* to = both + (row * 2 + which) * dim;
    float square = 0.0f;
    for (int i = tid; i < dim; i += B) square += from[i] * from[i];
    const float unit = 1.0f / sqrtf(block_sum(square, partial) / dim + STATE_EPS);
    for (int i = tid; i < dim; i += B) to[i] = from[i] * unit;
}

// The gate itself: out = (1 - tanh(forget)) * cur + tanh(gain) * message, value by value.
// `out` may be `cur`. grid = elems / blockDim.
extern "C" __global__ void loop_gate(const float* cur, const float* message, const float* gain, const float* forget, float* out, size_t elems) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elems) out[i] = (1.0f - tanhf(forget[i])) * cur[i] + tanhf(gain[i]) * message[i];
}

// Fused single-pass pair + down projection of one or three gates between passes, for up to MAXN rows:
// reads down weights, cur and msg once across all n rows with coalesced float4 loads and one barrier,
// applying the per-row root-mean-square scales after the dot products (dot(w, x*u) = u * dot(w, x)).
// grid = G * rank, blockDim = 256.
template <int MAXN>
__device__ __forceinline__ void ctrl_down_row(const float* __restrict__ cur, const float* __restrict__ msg,
                                              const float* __restrict__ down, float* __restrict__ low,
                                              int n, int dim, int rank, int r) {
    __shared__ float partial[4 * MAXN][8];
    const int tid = threadIdx.x, B = blockDim.x, warp = tid / WARP, lane = tid % WARP, warps = B / WARP;
    const float* wCur = down + (size_t)r * 2 * dim;
    const float* wMsg = wCur + dim;
    const bool vec = (dim & 3) == 0 && ((((size_t)cur | (size_t)msg | (size_t)wCur | (size_t)wMsg) & 15) == 0);
    float sc[MAXN], sm[MAXN], dc[MAXN], dm[MAXN];
    #pragma unroll
    for (int t = 0; t < MAXN; t++) { sc[t] = 0.0f; sm[t] = 0.0f; dc[t] = 0.0f; dm[t] = 0.0f; }
    if (vec) {
        const int n4 = dim >> 2;
        const float4* wc4 = reinterpret_cast<const float4*>(wCur);
        const float4* wm4 = reinterpret_cast<const float4*>(wMsg);
        for (int i = tid; i < n4; i += B) {
            const float4 wc = wc4[i], wm = wm4[i];
            #pragma unroll
            for (int t = 0; t < MAXN; t++) if (t < n) {
                const float4 cv = reinterpret_cast<const float4*>(cur + (size_t)t * dim)[i];
                const float4 mv = reinterpret_cast<const float4*>(msg + (size_t)t * dim)[i];
                sc[t] += cv.x * cv.x + cv.y * cv.y + cv.z * cv.z + cv.w * cv.w;
                sm[t] += mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
                dc[t] += wc.x * cv.x + wc.y * cv.y + wc.z * cv.z + wc.w * cv.w;
                dm[t] += wm.x * mv.x + wm.y * mv.y + wm.z * mv.z + wm.w * mv.w;
            }
        }
    } else {
        for (int i = tid; i < dim; i += B) {
            const float wc = wCur[i], wm = wMsg[i];
            #pragma unroll
            for (int t = 0; t < MAXN; t++) if (t < n) {
                const float cv = cur[(size_t)t * dim + i], mv = msg[(size_t)t * dim + i];
                sc[t] += cv * cv;
                sm[t] += mv * mv;
                dc[t] += wc * cv;
                dm[t] += wm * mv;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MAXN; t++) if (t < n) {
        const float vsc = warp_sum(sc[t]), vsm = warp_sum(sm[t]);
        const float vdc = warp_sum(dc[t]), vdm = warp_sum(dm[t]);
        if (lane == 0) {
            partial[4 * t][warp] = vsc;
            partial[4 * t + 1][warp] = vsm;
            partial[4 * t + 2][warp] = vdc;
            partial[4 * t + 3][warp] = vdm;
        }
    }
    __syncthreads();
    if (tid < n) {
        float ssC = 0.0f, ssM = 0.0f, sumDC = 0.0f, sumDM = 0.0f;
        for (int w = 0; w < warps; w++) {
            ssC += partial[4 * tid][w];
            ssM += partial[4 * tid + 1][w];
            sumDC += partial[4 * tid + 2][w];
            sumDM += partial[4 * tid + 3][w];
        }
        const float uc = 1.0f / sqrtf(ssC / (float)dim + STATE_EPS);
        const float um = 1.0f / sqrtf(ssM / (float)dim + STATE_EPS);
        low[(size_t)tid * rank + r] = sumDC * uc + sumDM * um;
    }
}

// Fused gain + forget projections and tanh gate for G gates (1 or 3) and up to MAXN rows.
// Dynamic shared memory holds G * n * rank floats of `low`. One half-warp (16 lanes) computes
// one column `col` across all G gates and all n rows, reading `cur` (and `msg` for G == 1)
// before writing any `out` so inputs may alias outputs without races.
// grid = ceil(dim / 8), blockDim = 128.
template <int G, int MAXN>
__device__ __forceinline__ void ctrl_up_gate(const float* const (&curs)[G], const float* const (&msgs)[G], const float* low,
                                             const float* const (&gains)[G], const float* const (&forgets)[G], float* const (&outs)[G],
                                             int n, int dim, int rank) {
    extern __shared__ float sLow[];
    const int totalLow = G * n * rank;
    for (int k = threadIdx.x; k < totalLow; k += blockDim.x) sLow[k] = low[k];
    __syncthreads();
    const int col = blockIdx.x * 8 + (threadIdx.x >> 4);
    if (col >= dim) return;
    const int h = threadIdx.x & 15;
    const unsigned mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    float c[G][MAXN];
    float m0[MAXN];
    if (h == 0) {
        #pragma unroll
        for (int g = 0; g < G; g++) {
            #pragma unroll
            for (int t = 0; t < MAXN; t++) if (t < n) c[g][t] = curs[g][(size_t)t * dim + col];
        }
        if (G == 1) {
            #pragma unroll
            for (int t = 0; t < MAXN; t++) if (t < n) m0[t] = msgs[0][(size_t)t * dim + col];
        }
    }
    #pragma unroll
    for (int g = 0; g < G; g++) {
        const float* wg = gains[g] + (size_t)col * rank;
        const float* wf = forgets[g] + (size_t)col * rank;
        const float* sl = sLow + g * n * rank;
        float ag[MAXN], af[MAXN];
        #pragma unroll
        for (int t = 0; t < MAXN; t++) { ag[t] = 0.0f; af[t] = 0.0f; }
        if ((rank & 3) == 0 && ((((size_t)wg | (size_t)wf) & 15) == 0)) {
            const int r4 = rank >> 2;
            const float4* wg4 = reinterpret_cast<const float4*>(wg);
            const float4* wf4 = reinterpret_cast<const float4*>(wf);
            for (int k = h; k < r4; k += 16) {
                const float4 gv = wg4[k], fv = wf4[k];
                #pragma unroll
                for (int t = 0; t < MAXN; t++) if (t < n) {
                    const float4 lv = reinterpret_cast<const float4*>(sl + t * rank)[k];
                    ag[t] += gv.x * lv.x + gv.y * lv.y + gv.z * lv.z + gv.w * lv.w;
                    af[t] += fv.x * lv.x + fv.y * lv.y + fv.z * lv.z + fv.w * lv.w;
                }
            }
        } else {
            for (int k = h; k < rank; k += 16) {
                const float gv = wg[k], fv = wf[k];
                #pragma unroll
                for (int t = 0; t < MAXN; t++) if (t < n) {
                    const float lv = sl[t * rank + k];
                    ag[t] += gv * lv;
                    af[t] += fv * lv;
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < MAXN; t++) if (t < n) {
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                ag[t] += __shfl_xor_sync(mask, ag[t], o);
                af[t] += __shfl_xor_sync(mask, af[t], o);
            }
            if (h == 0) {
                const float mv = G == 1 ? m0[t] : msgs[g][(size_t)t * dim + col];
                outs[g][(size_t)t * dim + col] = (1.0f - tanhf(af[t])) * c[g][t] + tanhf(ag[t]) * mv;
            }
        }
    }
}

#define LOOP_CTRL_KERNELS(MAXN)                                                                                                   \
    extern "C" __global__ void loop_ctrl_down_1_n##MAXN(const float* cur, const float* msg, const float* down, float* low,        \
                                                        int n, int dim, int rank) {                                               \
        ctrl_down_row<MAXN>(cur, msg, down, low, n, dim, rank, blockIdx.x);                                                       \
    }                                                                                                                             \
    extern "C" __global__ void loop_ctrl_down_3_n##MAXN(const float* cur0, const float* msg0, const float* down0,                 \
                                                        const float* cur1, const float* msg1, const float* down1,                 \
                                                        const float* cur2, const float* msg2, const float* down2,                 \
                                                        float* low, int n, int dim, int rank) {                                   \
        const int g = blockIdx.x / rank, r = blockIdx.x % rank;                                                                   \
        const float* cur = g == 0 ? cur0 : (g == 1 ? cur1 : cur2);                                                                \
        const float* msg = g == 0 ? msg0 : (g == 1 ? msg1 : msg2);                                                                \
        const float* down = g == 0 ? down0 : (g == 1 ? down1 : down2);                                                            \
        ctrl_down_row<MAXN>(cur, msg, down, low + (size_t)g * n * rank, n, dim, rank, r);                                         \
    }                                                                                                                             \
    extern "C" __global__ void loop_ctrl_up_1_n##MAXN(const float* cur, const float* msg, const float* low, const float* gain,    \
                                                      const float* forget, float* out, int n, int dim, int rank) {                \
        const float* curs[1] = {cur}; const float* msgs[1] = {msg};                                                               \
        const float* gains[1] = {gain}; const float* forgets[1] = {forget}; float* outs[1] = {out};                               \
        ctrl_up_gate<1, MAXN>(curs, msgs, low, gains, forgets, outs, n, dim, rank);                                               \
    }                                                                                                                             \
    extern "C" __global__ void loop_ctrl_up_3_n##MAXN(const float* cur0, const float* cur1, const float* cur2,                    \
                                                      const float* msg0, const float* msg1, const float* msg2, const float* low,  \
                                                      const float* gain0, const float* gain1, const float* gain2,                 \
                                                      const float* forget0, const float* forget1, const float* forget2,           \
                                                      float* out0, float* out1, float* out2, int n, int dim, int rank) {          \
        const float* curs[3] = {cur0, cur1, cur2}; const float* msgs[3] = {msg0, msg1, msg2};                                     \
        const float* gains[3] = {gain0, gain1, gain2}; const float* forgets[3] = {forget0, forget1, forget2};                     \
        float* outs[3] = {out0, out1, out2};                                                                                      \
        ctrl_up_gate<3, MAXN>(curs, msgs, low, gains, forgets, outs, n, dim, rank);                                               \
    }

LOOP_CTRL_KERNELS(1)
LOOP_CTRL_KERNELS(4)
LOOP_CTRL_KERNELS(8)
#undef LOOP_CTRL_KERNELS

// Every vector of `width`, of `heads` a row, times `scale` value by value where there is one
// (heads x width), and shortened to the length `threshold` if it is longer. In place; a warp
// a vector: grid = vectors / (blockDim / WARP).
extern "C" __global__ void loop_clip(float* x, const float* scale, size_t vectors, int heads, int width, float threshold) {
    const size_t vector = (size_t)blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (vector >= vectors) return;
    const int lane = threadIdx.x % WARP;
    float* v = x + vector * width;
    const float* s = scale ? scale + (vector % heads) * width : nullptr;
    float square = 0.0f;
    for (int i = lane; i < width; i += WARP) {
        const float y = s ? v[i] * s[i] : v[i];
        square += y * y;
    }
    const float length = sqrtf(__shfl_sync(0xffffffffu, warp_sum(square), 0));
    const float shrink = threshold / fmaxf(length, threshold);
    for (int i = lane; i < width; i += WARP) v[i] = (s ? v[i] * s[i] : v[i]) * shrink;
}

// Read input j of channel c. The first `past` inputs come from `kept`, stored
// by channel, oldest first. The rest come from the current run starting at `row0`.
__device__ __forceinline__ float conv_read(const float* x, const float* kept, int row0, int channels, int past, int c, int j) {
    return j < past ? kept[(size_t)c * past + j] : x[((size_t)row0 + j - past) * channels + c];
}

// Compute the causal convolution for row `first + blockIdx.y` of the run, one thread
// per channel. Add the row itself and the convolution over the last `kernel` rows,
// including this one. The fixed `taps` array has shape channels x kernel, current row
// last. If present, `own` adds a convolution over the same rows using this row's taps
// per head of `headDim` channels, current row first. Multiply the sum by `scale`.
// grid = (channels / blockDim, rows).
extern "C" __global__ void loop_conv(const float* x, float* out, const float* kept, const float* taps, const float* own,
                                     int row0, int first, int channels, int kernel, int headDim, float scale) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int t = first + blockIdx.y, past = kernel - 1;
    const size_t row = (size_t)row0 + t;
    const float* mine = own ? own + (row * (channels / headDim) + c / headDim) * kernel : nullptr;
    float fixed = 0.0f, made = 0.0f, self = 0.0f;
    for (int k = 0; k < kernel; k++) {
        self = conv_read(x, kept, row0, channels, past, c, t + k);
        fixed += taps[(size_t)c * kernel + k] * self;
        if (mine) made += mine[past - k] * self;
    }
    out[row * channels + c] = (self + fixed + made) * scale;
}

// Each thread owns one channel. For a checkpoint after r rows, saved input i comes
// from r + i in the old history followed by this run. Since r > 0, no later read
// needs old input i once this thread writes the live history at i.
extern "C" __global__ void loop_conv_keep(const float* x, float* kept, int row0, int n, int channels, int kernel,
                                          float* first, int firstAt, float* second, int secondAt) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int past = kernel - 1;
    for (int i = 0; i < past; i++) {
        const size_t at = (size_t)c * past + i;
        if (first) first[at] = conv_read(x, kept, row0, channels, past, c, firstAt + i);
        if (second) second[at] = conv_read(x, kept, row0, channels, past, c, secondAt + i);
        kept[at] = conv_read(x, kept, row0, channels, past, c, n + i);
    }
}

// One sequence's data for a pass includes its convolution memory, KV planes, row range,
// position offset relative to `basePos0` (constant across consecutive decode steps so the
// device table is uploaded once), its cache capacity, and its byte stride per layer in k and v.
struct LoopRun {
    float* inputs;
    void* k;
    void* v;
    int row0;
    int n;
    int deltaPos;
    int capacity;
    size_t kvLayerStride;
};

__device__ __forceinline__ LoopRun loop_run_of(const LoopRun* runs, int runCount, int row) {
    int r = 0;
    while (r < runCount - 1 && row >= runs[r].row0 + runs[r].n) r++;
    return runs[r];
}

// Fused pre-attention QKV preparation for one layer pass across all sequences in `runs`
//   bid in [0, heads)                      : clip q head in place
//   bid in [heads, 2*heads)                : clip relative head in place
//   bid in [2*heads, 2*heads + kvHeads)    : convolve k (+ updateWindow), clip, store to cache k
//   bid in [2*heads + kvHeads, ...)        : convolve v (+ updateWindow), unit rmsNorm, store to cache v
// grid = (2 * heads + 2 * kvHeads, rows), blockDim = 32 (one warp per head; headDim, relWidth <= 256).
template <bool FP16>
__device__ __forceinline__ void prepare_qkv(float* q, float* relative, const float* k, const float* v,
                                            const float* qScale, const float* relScale, const float* kTaps, const float* vTaps,
                                            const float* kOwn, const float* vOwn, const LoopRun* runs, size_t inputsAt,
                                            int basePos0, int slotFlags, int headsPacked, int dimsPacked, int runCount,
                                            float qkThresh, float relThresh, float normEps) {
    const int lane = threadIdx.x;
    const int bid = blockIdx.x, row = blockIdx.y;
    const int heads = headsPacked & 0xffff, kvHeads = headsPacked >> 16;
    const int headDim = dimsPacked & 0xffff, relWidth = dimsPacked >> 16;
    if (bid < 2 * heads) {
        const bool isQ = bid < heads;
        const int h = isQ ? bid : bid - heads;
        const int width = isQ ? headDim : relWidth;
        float* vec = (isQ ? q : relative) + ((size_t)row * heads + h) * width;
        const float* sc = (isQ ? qScale : relScale) + (size_t)h * width;
        const float thresh = isQ ? qkThresh : relThresh;
        float vals[8], sq = 0.0f;
        #pragma unroll
        for (int idx = 0; idx < 8; idx++) {
            const int i = lane + idx * WARP;
            if (i < width) {
                const float y = vec[i] * sc[i];
                vals[idx] = y;
                sq += y * y;
            }
        }
        const float length = sqrtf(__shfl_sync(0xffffffffu, warp_sum(sq), 0));
        const float shrink = thresh / fmaxf(length, thresh);
        #pragma unroll
        for (int idx = 0; idx < 8; idx++) {
            const int i = lane + idx * WARP;
            if (i < width) vec[i] = vals[idx] * shrink;
        }
        return;
    }
    const int slot = slotFlags & 0xffff;
    const int kernel = (slotFlags >> 16) & 0xff;
    const int updateWindow = slotFlags >> 24;
    const int past = kernel - 1;
    const bool isK = bid < 2 * heads + kvHeads;
    const int h = isK ? bid - 2 * heads : bid - 2 * heads - kvHeads;
    const int channels = kvHeads * headDim;
    const LoopRun run = loop_run_of(runs, runCount, row);
    const int t = row - run.row0;
    const float* x = isK ? k : v;
    const float* taps = isK ? kTaps : vTaps;
    const float* own = isK ? kOwn : vOwn;
    float* kept = reinterpret_cast<float*>(reinterpret_cast<char*>(run.inputs) + inputsAt) + (isK ? 0 : (size_t)channels * past);
    const float* mine = own ? own + ((size_t)row * kvHeads + h) * kernel : nullptr;
    const float convScale = 1.0f / sqrtf((own ? 2.0f : 1.0f) * (float)kernel + 1.0f);
    float vals[8], sq = 0.0f;
    #pragma unroll
    for (int idx = 0; idx < 8; idx++) {
        const int i = lane + idx * WARP;
        if (i < headDim) {
            const int c = h * headDim + i;
            float fixed = 0.0f, made = 0.0f, self = 0.0f;
            for (int kIdx = 0; kIdx < kernel; kIdx++) {
                self = conv_read(x, kept, run.row0, channels, past, c, t + kIdx);
                fixed += taps[(size_t)c * kernel + kIdx] * self;
                if (mine) made += mine[past - kIdx] * self;
            }
            if (updateWindow && past > 0) {
                for (int p = 0; p < past - 1; p++) kept[(size_t)c * past + p] = kept[(size_t)c * past + p + 1];
                kept[(size_t)c * past + past - 1] = self;
            }
            const float val = (self + fixed + made) * convScale;
            vals[idx] = val;
            sq += val * val;
        }
    }
    const float ss = __shfl_sync(0xffffffffu, warp_sum(sq), 0);
    float factor;
    if (isK) {
        const float length = sqrtf(ss);
        factor = qkThresh / fmaxf(length, qkThresh);
    } else if (isinf(ss)) {
        double ss64 = 0.0;
        #pragma unroll
        for (int idx = 0; idx < 8; idx++) {
            const int i = lane + idx * WARP;
            if (i < headDim) ss64 += (double)vals[idx] * (double)vals[idx];
        }
        for (int o = WARP / 2; o > 0; o >>= 1) ss64 += __shfl_down_sync(0xffffffffu, ss64, o);
        factor = (float)(1.0 / sqrt(__shfl_sync(0xffffffffu, ss64, 0) / (double)headDim + (double)normEps));
    } else {
        factor = rsqrtf(ss / (float)headDim + normEps);
    }
    const int pos = basePos0 + run.deltaPos + t;
    const size_t cell = (size_t)(pos < run.capacity ? pos : pos % run.capacity);
    char* plane = reinterpret_cast<char*>(isK ? run.k : run.v) + (size_t)slot * run.kvLayerStride;
    #pragma unroll
    for (int idx = 0; idx < 8; idx++) {
        const int i = lane + idx * WARP;
        if (i < headDim) {
            const float outVal = vals[idx] * factor;
            const size_t elem = cell * channels + (size_t)h * headDim + i;
            if (FP16) reinterpret_cast<__half*>(plane)[elem] = saturated(outVal);
            else      reinterpret_cast<float*>(plane)[elem] = outVal;
        }
    }
}

extern "C" __global__ void loop_prepare_qkv_f16(float* q, float* relative, const float* k, const float* v,
                                                const float* qScale, const float* relScale, const float* kTaps, const float* vTaps,
                                                const float* kOwn, const float* vOwn, const LoopRun* runs, size_t inputsAt,
                                                int basePos0, int slotFlags, int headsPacked, int dimsPacked, int runCount,
                                                float qkThresh, float relThresh, float normEps) {
    prepare_qkv<true>(q, relative, k, v, qScale, relScale, kTaps, vTaps, kOwn, vOwn, runs, inputsAt, basePos0, slotFlags,
                      headsPacked, dimsPacked, runCount, qkThresh, relThresh, normEps);
}

extern "C" __global__ void loop_prepare_qkv_f32(float* q, float* relative, const float* k, const float* v,
                                                const float* qScale, const float* relScale, const float* kTaps, const float* vTaps,
                                                const float* kOwn, const float* vOwn, const LoopRun* runs, size_t inputsAt,
                                                int basePos0, int slotFlags, int headsPacked, int dimsPacked, int runCount,
                                                float qkThresh, float relThresh, float normEps) {
    prepare_qkv<false>(q, relative, k, v, qScale, relScale, kTaps, vTaps, kOwn, vOwn, runs, inputsAt, basePos0, slotFlags,
                       headsPacked, dimsPacked, runCount, qkThresh, relThresh, normEps);
}

// Updates both k (offset 0) and v (offset channels) convolution histories for every run in `runs`.
// grid = (ceil(channels / 256), 2 * runCount), blockDim = 256.
extern "C" __global__ void loop_conv_keep_pair(const float* k, const float* v, const LoopRun* runs, size_t inputsAt, int channels, int kernel) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int which = blockIdx.y & 1;
    const LoopRun run = runs[blockIdx.y >> 1];
    const int past = kernel - 1;
    const float* x = which == 0 ? k : v;
    float* kept = reinterpret_cast<float*>(reinterpret_cast<char*>(run.inputs) + inputsAt) + (which == 0 ? 0 : (size_t)channels * past);
    for (int i = 0; i < past; i++) kept[(size_t)c * past + i] = conv_read(x, kept, run.row0, channels, past, c, run.n + i);
}

// One sequence's row range and saved inputs for post-attention and post-expert convolutions.
struct ConvRun {
    float* inputs;
    int row0;
    int n;
};

__device__ __forceinline__ ConvRun conv_run_of(const ConvRun* runs, int runCount, int row) {
    int r = 0;
    while (r < runCount - 1 && row >= runs[r].row0 + runs[r].n) r++;
    return runs[r];
}

// Causal convolution without own taps, fused with residual update (and optional block save) and
// optional single-row window update. grid = (ceil(channels / 256), rows), blockDim = 256.
extern "C" __global__ void loop_conv_residual(const float* x, float* residual, float* saveTo, int saveStride, int saveAt,
                                              const ConvRun* runs, int runCount, size_t inputsAt, int offset, const float* taps,
                                              int channels, int kernel, int updateWindow) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int row = blockIdx.y;
    const ConvRun run = conv_run_of(runs, runCount, row);
    const int t = row - run.row0, past = kernel - 1;
    float* kept = reinterpret_cast<float*>(reinterpret_cast<char*>(run.inputs) + inputsAt) + (size_t)offset * past;
    float fixed = 0.0f, self = 0.0f;
    for (int k = 0; k < kernel; k++) {
        self = conv_read(x, kept, run.row0, channels, past, c, t + k);
        fixed += taps[(size_t)c * kernel + k] * self;
    }
    if (updateWindow && past > 0) {
        for (int p = 0; p < past - 1; p++) kept[(size_t)c * past + p] = kept[(size_t)c * past + p + 1];
        kept[(size_t)c * past + past - 1] = self;
    }
    const float y = (self + fixed) / sqrtf((float)kernel + 1.0f);
    const size_t idx = (size_t)row * channels + c;
    if (saveTo) {
        saveTo[(size_t)row * saveStride + saveAt + c] = residual[idx];
        residual[idx] = y;
    } else {
        residual[idx] += y;
    }
}

// Updates one convolution channel slice for every run in `runs`.
// grid = (ceil(channels / 256), runCount), blockDim = 256.
extern "C" __global__ void loop_conv_keep_one(const float* x, const ConvRun* runs, size_t inputsAt, int offset, int channels, int kernel) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const ConvRun run = runs[blockIdx.y];
    const int past = kernel - 1;
    float* kept = reinterpret_cast<float*>(reinterpret_cast<char*>(run.inputs) + inputsAt) + (size_t)offset * past;
    for (int i = 0; i < past; i++) kept[(size_t)c * past + i] = conv_read(x, kept, run.row0, channels, past, c, run.n + i);
}

// Sigmoid gate x / (1 + exp(-gate)) quantized straight into integer codes for the output product.
// One warp per 32 values: grid = (ceil(dim / 256), n), blockDim = 256; dim a multiple of 32.
extern "C" __global__ void loop_gate_quant(const float* __restrict__ x, const float* __restrict__ gate,
                                           RowCode* __restrict__ xq, float* __restrict__ xd, float* __restrict__ xs, int dim) {
    const int grp = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    const int at = grp * WARP + threadIdx.x % WARP;
    if (at >= dim) return;
    const size_t t = blockIdx.y;
    const size_t idx = t * dim + at;
    const float v = x[idx] / (1.0f + expf(-gate[idx]));
    quantize_group(v, t, at, dim, xq, xd, xs);
}

// Multi-row coalesced float4 F32 router product: one 8-warp block per expert row reads weights once
// across all n input rows (n <= MAXN). grid = (rows, 1), blockDim = 256.
template <int MAXN>
__device__ __forceinline__ void router_f32(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                                           int n, int rows, int cols) {
    __shared__ float partial[MAXN][8];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x, warp = tid / WARP, lane = tid % WARP;
    const float* wr = w + (size_t)r * cols;
    float acc[MAXN];
    #pragma unroll
    for (int t = 0; t < MAXN; t++) acc[t] = 0.0f;
    if ((cols & 3) == 0 && ((((size_t)w | (size_t)x) & 15) == 0)) {
        const int n4 = cols >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(wr);
        for (int i = tid; i < n4; i += 256) {
            const float4 wv = w4[i];
            #pragma unroll
            for (int t = 0; t < MAXN; t++) if (t < n) {
                const float4 xv = reinterpret_cast<const float4*>(x + (size_t)t * cols)[i];
                acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
    } else {
        for (int i = tid; i < cols; i += 256) {
            const float wv = wr[i];
            #pragma unroll
            for (int t = 0; t < MAXN; t++) if (t < n) acc[t] += wv * x[(size_t)t * cols + i];
        }
    }
    #pragma unroll
    for (int t = 0; t < MAXN; t++) if (t < n) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) partial[t][warp] = v;
    }
    __syncthreads();
    if (tid < n) {
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) s += partial[tid][k];
        y[(size_t)tid * rows + r] = s;
    }
}

#define LOOP_ROUTER_KERNEL(MAXN)                                                                                      \
    extern "C" __global__ void loop_router_f32_n##MAXN(const float* __restrict__ w, const float* __restrict__ x,      \
                                                       float* __restrict__ y, int n, int rows, int cols) {            \
        router_f32<MAXN>(w, x, y, n, rows, cols);                                                                     \
    }

LOOP_ROUTER_KERNEL(1)
LOOP_ROUTER_KERNEL(4)
LOOP_ROUTER_KERNEL(8)
#undef LOOP_ROUTER_KERNEL

#define ATTEND_CELLS 1024 // the keys a block scores before it reads their values

// A cache's rows of `width` values a position, in floats or in halves.
struct LoopFloats {
    const float* p;
    int width;
    __device__ __forceinline__ float operator()(size_t cell, int i) const { return p[cell * width + i]; }
};
struct LoopHalves {
    const __half* p;
    int width;
    __device__ __forceinline__ float operator()(size_t cell, int i) const { return __half2float(p[cell * width + i]); }
};

// Attention of one head of one row over the keys and values its layer has stored of the
// sequence, its own included: the `window` positions up to the row's. A key `distance` back
// scores growth * (q · k / sqrt(headDim) + bias[distance] · r) - sink, where r is the head's
// `numbers` of `relative`, a key `extent` or more back has no weights, and growth is
// 1 + alpha * ln(max(1, (position + 1) / floor)). The softmax has one more score, zero, that
// reads nothing: the largest so far and a share of one before the first key. A position is
// kept in row `position`, or `position % capacity` from `capacity` on. The keys go by in
// groups of ATTEND_CELLS: a warp scores a key, and each of blockDim / headDim groups of
// threads takes every such key's values, one thread per value of the head.
// grid = (heads, rows), blockDim in whole warps, at least headDim.
template <typename Rows>
__device__ __forceinline__ void attend_relative(const float* q, const float* relative, const float* sinks, Rows keys, Rows values, const float* bias,
                                                float* out, int row0, int pos0, int heads, int kvHeads, int headDim, int numbers, int extent,
                                                int window, int capacity, float floor, float alpha) {
    __shared__ float s[ATTEND_CELLS];
    __shared__ float partial[32];
    __shared__ float sums[1024];
    const int tid = threadIdx.x, B = blockDim.x, lane = tid % WARP, warps = B / WARP;
    const int head = blockIdx.x, position = pos0 + blockIdx.y;
    const size_t vector = ((size_t)row0 + blockIdx.y) * heads + head;
    const float* query = q + vector * headDim;
    const float* weigh = relative + vector * numbers;
    const int kv = head / (heads / kvHeads) * headDim;
    const int first = max(0, position - window + 1), count = position - first + 1;
    const float growth = 1.0f + alpha * logf(fmaxf(1.0f, (float)(position + 1) / floor));
    const float sink = sinks[vector], scale = 1.0f / sqrtf((float)headDim);
    const int groups = B / headDim, d = tid % headDim, group = tid / headDim;
    float top = 0.0f, sum = 1.0f, acc = 0.0f;
    for (int from = 0; from < count; from += ATTEND_CELLS) {
        const int cells = min(ATTEND_CELLS, count - from);
        float most = -3.402823466e38f;
        for (int i = tid / WARP; i < cells; i += warps) {
            const int key = first + from + i, distance = position - key;
            const size_t cell = key < capacity ? key : key % capacity;
            float part = 0.0f;
            for (int j = lane; j < headDim; j += WARP) part += query[j] * keys(cell, kv + j);
            part *= scale;
            if (distance < extent)
                for (int r = lane; r < numbers; r += WARP) part += bias[(size_t)distance * numbers + r] * weigh[r];
            const float score = growth * warp_sum(part) - sink;
            if (lane == 0) {
                s[i] = score;
                most = fmaxf(most, score);
            }
        }
        // The largest score moves up: what was summed so far is carried to it.
        const float next = fmaxf(top, block_max(most, partial)), carried = expf(top - next);
        top = next;
        float added = 0.0f;
        for (int i = tid; i < cells; i += B) {
            s[i] = expf(s[i] - top);
            added += s[i];
        }
        sum = sum * carried + block_sum(added, partial);
        acc *= carried;
        if (group < groups)
            for (int i = group; i < cells; i += groups) {
                const int key = first + from + i;
                acc += s[i] * values(key < capacity ? key : key % capacity, kv + d);
            }
        __syncthreads();
    }
    sums[tid] = acc;
    __syncthreads();
    if (group == 0) {
        for (int g = 1; g < groups; g++) acc += sums[g * headDim + d];
        out[vector * headDim + d] = acc / sum;
    }
}

extern "C" __global__ void loop_attend_f16(const float* q, const float* relative, const float* sinks, const __half* keys, const __half* values,
                                           const float* bias, float* out, int row0, int pos0, int heads, int kvHeads, int headDim, int numbers,
                                           int extent, int window, int capacity, int width, float floor, float alpha) {
    attend_relative(q, relative, sinks, LoopHalves{keys, width}, LoopHalves{values, width}, bias, out, row0, pos0, heads, kvHeads, headDim, numbers,
                    extent, window, capacity, floor, alpha);
}

extern "C" __global__ void loop_attend_f32(const float* q, const float* relative, const float* sinks, const float* keys, const float* values,
                                           const float* bias, float* out, int row0, int pos0, int heads, int kvHeads, int headDim, int numbers,
                                           int extent, int window, int capacity, int width, float floor, float alpha) {
    attend_relative(q, relative, sinks, LoopFloats{keys, width}, LoopFloats{values, width}, bias, out, row0, pos0, heads, kvHeads, headDim, numbers,
                    extent, window, capacity, floor, alpha);
}
