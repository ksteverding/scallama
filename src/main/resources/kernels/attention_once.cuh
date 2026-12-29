// Causal grouped-query attention for a few query rows, reading the cached keys and values in
// whole rows. This is the kernel of ordinary decoding on a float16 cache, on every target
// from Pascal (6.0) on.
//
// One block serves G query heads that share a key/value head, for one query row and one slice
// of the cached positions. A key head with more query heads than a block takes is shared by
// `share` blocks of G each: grid = (kvHeads * share * slices, n). G and E = headDim / 32 are
// compile-time constants; the entry points below are chosen by `Kernels.attentionOnce`.
//
// Each sub-warp of LANES lanes (8 for D=64, 16 for D=128, 32 for D>=256) processes its strided
// share of the slice's positions in a single online-softmax pass: every key and value row is
// loaded once in 16-byte vectors (`uint4`) and shared across all G query heads with no
// block barrier inside the position loop and no hard cap on positions per slice. At the end
// of the slice, sub-warps merge in registers via warp shuffles, then the ONCE_WARPS warps
// merge once in shared memory.
//
// Every sum is formed in a fixed order, so the result does not depend on scheduling. With one
// slice the block writes `out`. Otherwise it writes to `partial`, per (row, block): for each
// head the largest score of every slice and then the weight sum of every slice, followed by
// the G * headDim value sums of each slice; `attention_merge` combines them.
#define AG_NEG -3.402823466e+38f
#define ONCE_WARPS 4

#define ONCE_BATCH(G, E) ((ONCE_WARPS * (G) * 32 * (E) <= 4096) ? (G) : (4096 / (ONCE_WARPS * 32 * (E)) > 0 ? 4096 / (ONCE_WARPS * 32 * (E)) : 1))
#define ONCE_SHMEM(G, E) (ONCE_WARPS * (3 * (G) + ONCE_BATCH(G, E) * 32 * (E)))

struct HalfPair {
    const __half* k;
    const __half* v;
};

template <int N>
__device__ __forceinline__ void load_halves(const __half* p, float* out) {
    if constexpr (N % 8 == 0) {
        #pragma unroll
        for (int i = 0; i < N / 8; i++) {
            const uint4 v = reinterpret_cast<const uint4*>(p)[i];
            const unsigned w[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                out[8 * i + 2 * k] = __half2float(__ushort_as_half((unsigned short)(w[k] & 0xffffu)));
                out[8 * i + 2 * k + 1] = __half2float(__ushort_as_half((unsigned short)(w[k] >> 16)));
            }
        }
    } else if constexpr (N == 6) {
        const unsigned* w = reinterpret_cast<const unsigned*>(p);
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            const unsigned u = w[k];
            out[2 * k] = __half2float(__ushort_as_half((unsigned short)(u & 0xffffu)));
            out[2 * k + 1] = __half2float(__ushort_as_half((unsigned short)(u >> 16)));
        }
    } else if constexpr (N == 4) {
        const unsigned long long v = *reinterpret_cast<const unsigned long long*>(p);
        #pragma unroll
        for (int k = 0; k < 4; k++) out[k] = __half2float(__ushort_as_half((unsigned short)((v >> (16 * k)) & 0xffffu)));
    } else if constexpr (N == 3) {
        const unsigned v = load32(reinterpret_cast<const u8*>(p));
        out[0] = __half2float(__ushort_as_half((unsigned short)(v & 0xffffu)));
        out[1] = __half2float(__ushort_as_half((unsigned short)(v >> 16)));
        out[2] = __half2float(p[2]);
    } else {
        const unsigned v = *reinterpret_cast<const unsigned*>(p);
        out[0] = __half2float(__ushort_as_half((unsigned short)(v & 0xffffu)));
        out[1] = __half2float(__ushort_as_half((unsigned short)(v >> 16)));
    }
}

__device__ __forceinline__ float once_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

template <int G, int E, typename Cache>
__device__ __forceinline__ void attention_once(float* shReduce, const float* __restrict__ q,
                                               Cache cache, float* __restrict__ partial,
                                               float* __restrict__ out, unsigned len, int heads, int kvHeads,
                                               float scale, int window, int slices, int share, const float* sinks) {
    constexpr int D = 32 * E, GH = G * D;
    constexpr int LANES = (E == 2) ? 8 : (E == 3 || E == 4) ? 16 : 32;
    constexpr int EL = D / LANES;
    constexpr int SUB = WARP / LANES;
    constexpr int BATCH = ONCE_BATCH(G, E);
    constexpr float LOG2E = 1.4426950408889634f;

    const int part = blockIdx.x / slices, kvh = part / share, p = blockIdx.x % slices, t = blockIdx.y;
    const int tid = threadIdx.x, B = blockDim.x, lane = tid & (LANES - 1);
    const int sw = tid / LANES, S = B / LANES;
    const int warp = tid >> 5, W = B >> 5;
    const size_t kvw = (size_t)kvHeads * D;
    // The final slice or its last sub-warp can step past INT_MAX for a valid cache position.
    const unsigned visible = min(len, (unsigned)window);
    const unsigned chunk = (visible + (unsigned)slices - 1) / (unsigned)slices;
    const unsigned from = len - visible + p * chunk, to = min(len, from + chunk);
    const size_t head0 = (size_t)t * heads + (size_t)part * G;

    float qr[G][EL];
    #pragma unroll
    for (int g = 0; g < G; g++) {
        const float* qg = q + (head0 + g) * D + lane * EL;
        #pragma unroll
        for (int e = 0; e < EL; e++) qr[g][e] = qg[e] * scale;
    }

    float mx[G], sm[G];
    float acc[G][EL];
    #pragma unroll
    for (int g = 0; g < G; g++) {
        mx[g] = AG_NEG;
        sm[g] = 0.0f;
        #pragma unroll
        for (int e = 0; e < EL; e++) acc[g][e] = 0.0f;
    }

    const size_t laneOff = (size_t)kvh * D + lane * EL;
    const unsigned subMask = LANES == WARP ? 0xffffffffu : (((1u << LANES) - 1u) << ((tid & 31) & ~(LANES - 1)));
    for (unsigned j = from + sw; j < to; j += S) {
        const HalfPair row = cache.pair(j, kvw);
        float kf[EL], vf[EL];
        load_halves<EL>(row.k + laneOff, kf);
        load_halves<EL>(row.v + laneOff, vf);
        #pragma unroll
        for (int g = 0; g < G; g++) {
            float s = 0.0f;
            #pragma unroll
            for (int e = 0; e < EL; e++) s += qr[g][e] * kf[e];
            #pragma unroll
            for (int o = LANES / 2; o > 0; o >>= 1) s += __shfl_xor_sync(subMask, s, o);
            s = CAPPED(s);
            if (sm[g] == 0.0f) {
                mx[g] = s;
                sm[g] = 1.0f;
                #pragma unroll
                for (int e = 0; e < EL; e++) acc[g][e] = vf[e];
            } else if (s > mx[g]) {
                const float alpha = once_exp2((mx[g] - s) * LOG2E);
                mx[g] = s;
                sm[g] = sm[g] * alpha + 1.0f;
                #pragma unroll
                for (int e = 0; e < EL; e++) acc[g][e] = acc[g][e] * alpha + vf[e];
            } else {
                const float w = s == mx[g] ? 1.0f : once_exp2((s - mx[g]) * LOG2E);
                sm[g] += w;
                #pragma unroll
                for (int e = 0; e < EL; e++) acc[g][e] = fmaf(w, vf[e], acc[g][e]);
            }
        }
    }

    // Intra-warp merge across sub-warps in registers.
    if constexpr (SUB > 1) {
        #pragma unroll
        for (int g = 0; g < G; g++) {
            #pragma unroll
            for (int o = LANES; o < WARP; o <<= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, mx[g], o);
                const float os = __shfl_xor_sync(0xffffffffu, sm[g], o);
                const float mNew = sm[g] > 0.0f ? (os > 0.0f ? fmaxf(mx[g], om) : mx[g]) : (os > 0.0f ? om : AG_NEG);
                const float a0 = sm[g] > 0.0f ? (mx[g] == mNew ? 1.0f : once_exp2((mx[g] - mNew) * LOG2E)) : 0.0f;
                const float a1 = os > 0.0f ? (om == mNew ? 1.0f : once_exp2((om - mNew) * LOG2E)) : 0.0f;
                mx[g] = mNew;
                sm[g] = sm[g] * a0 + os * a1;
                #pragma unroll
                for (int e = 0; e < EL; e++) {
                    const float ov = __shfl_xor_sync(0xffffffffu, acc[g][e], o);
                    acc[g][e] = acc[g][e] * a0 + ov * a1;
                }
            }
        }
    }

    // Cross-warp reduction in shared memory.
    float* shM = shReduce;
    float* shSum = shM + W * G;
    float* shFac = shSum + W * G;
    float* shV = shFac + W * G;
    if ((tid & 31) == 0) {
        #pragma unroll
        for (int g = 0; g < G; g++) {
            shM[warp * G + g] = mx[g];
            shSum[warp * G + g] = sm[g];
        }
    }
    __syncthreads();

    float* partBase = slices > 1 ? partial + ((size_t)t * kvHeads * share + part) * slices * (size_t)(GH + 2 * G) : nullptr;
    if (tid < G) {
        const int g = tid;
        float mAll = AG_NEG;
        bool any = false;
        for (int w = 0; w < W; w++) {
            if (shSum[w * G + g] > 0.0f) {
                const float mw = shM[w * G + g];
                mAll = any ? fmaxf(mAll, mw) : mw;
                any = true;
            }
        }
        float sAll = 0.0f;
        for (int w = 0; w < W; w++) {
            const float sw = shSum[w * G + g];
            const float mw = shM[w * G + g];
            const float fac = sw > 0.0f ? (mw == mAll ? 1.0f : expf(mw - mAll)) : 0.0f;
            shFac[w * G + g] = fac;
            sAll += fac * sw;
        }
        shM[g] = mAll;
        shSum[g] = sAll;
        if (slices > 1) {
            partBase[(2 * g) * slices + p] = mAll;
            partBase[(2 * g + 1) * slices + p] = sAll;
        }
    }

    #pragma unroll
    for (int g0 = 0; g0 < G; g0 += BATCH) {
        const int gb = (g0 + BATCH <= G) ? BATCH : (G - g0);
        if ((tid & 31) < LANES) {
            #pragma unroll
            for (int j = 0; j < BATCH; j++) if (g0 + j < G) {
                float* dst = shV + ((warp * gb + j) * D) + lane * EL;
                #pragma unroll
                for (int e = 0; e < EL; e++) dst[e] = acc[g0 + j][e];
            }
        }
        __syncthreads();

        for (int idx = tid; idx < gb * D; idx += B) {
            const int j = idx / D, d = idx % D, g = g0 + j;
            float vAll = 0.0f;
            for (int w = 0; w < W; w++) vAll += shFac[w * G + g] * shV[(w * gb + j) * D + d];
            if (slices == 1) out[(head0 + g) * D + d] = sink_div(vAll, shSum[g], shM[g], sinks, part * G + g);
            else partBase[(size_t)2 * G * slices + (size_t)p * GH + g * D + d] = vAll;
        }
        if (g0 + BATCH < G) __syncthreads();
    }
}

// (query heads per block, head size / 32); keep in step with Kernels.OnceShapes.
#define ONCE_SHAPES(F) \
    F(1, 2) F(2, 2) F(3, 2) F(4, 2) \
    F(1, 3) F(2, 3) F(3, 3) F(4, 3) \
    F(1, 4) F(2, 4) F(3, 4) F(4, 4) F(5, 4) \
    F(1, 8) F(2, 8) F(4, 8) \
    F(1, 16) F(2, 16) F(4, 16)
