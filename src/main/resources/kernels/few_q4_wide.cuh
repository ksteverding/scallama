// Q4_K and Q5_K tiles of few_q4.cuh for 16-bit inputs: the same products, sums and order,
// sized to hold two 256-thread blocks per multiprocessor (<= 128 registers on sm_86/sm_89)
// while keeping the cold weight loads ahead of the first `mma`.
//
// Preloading every weight, 16-bit input (`uint4` x 8) and scale/sum vector (`float4` x 8)
// of a block at once pushed `few_q4_k_i16` to 140 registers (one block per SM) and
// `few_q4_k_i16_t4` to 148–152 registers (one block per SM). Loading the block's weight
// words up front and reading the L1/L2-cached inputs and scales per pair of sub-blocks
// fits in 128 registers with two resident blocks per SM and preserves bit-identical results.
// Clamping tail input indices (`min(8 * k + g, n - 1)`) removes the per-tile branch inside
// `few_q4_k_wide_many`, recovering the one-warp `few_q4_k_i16_grouped_t4` time while
// keeping two resident blocks and improving two-warp throughput.

template <bool Q5 = false, typename Code = short>
__device__ __forceinline__ void few_q4_k_wide(const u8* w, const Code* xq, const float* xd, const float* xs, float* y, int rows, int cols,
                                              int n, bool adding, int shared, int block) {
    FEW_PROLOGUE(1)
    const bool has = g < n;
    typedef unsigned long long u64;
    constexpr int BLK = Q5 ? 176 : 144, QOFF = Q5 ? 48 : 16;
    const int nb = cols / 256, groups = cols / 32;
    const u8* rowA = w + (size_t)rA * nb * BLK;
    const u8* rowB = w + (size_t)rB * nb * BLK;
    const Code* x = xq + (size_t)(has ? g : 0) * cols + 8 * t;
    const float* d0 = xd + (size_t)min(2 * t, n - 1) * groups;
    const float* d1 = xd + (size_t)min(2 * t + 1, n - 1) * groups;
    const float* s0 = xs + (size_t)min(2 * t, n - 1) * groups;
    const float* s1 = xs + (size_t)min(2 * t + 1, n - 1) * groups;
    const unsigned M = 0x0F0F0F0Fu, H = 0x01010101u;
    using In = decltype(q4_input(x, has));
    for (int ib = warp % shared; live && ib < nb; ib += shared) {
        const u8* bA = rowA + (size_t)ib * BLK;
        const u8* bB = rowB + (size_t)ib * BLK;
        const uint4 hA = *reinterpret_cast<const uint4*>(bA);
        const uint4 hB = *reinterpret_cast<const uint4*>(bB);
        [[maybe_unused]] const u64 qhA = Q5 ? *reinterpret_cast<const u64*>(bA + 16 + 8 * t) : 0ull;
        [[maybe_unused]] const u64 qhB = Q5 ? *reinterpret_cast<const u64*>(bB + 16 + 8 * t) : 0ull;
        u64 qa[4], qb[4];
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            qa[p] = *reinterpret_cast<const u64*>(bA + QOFF + 32 * p + 8 * t);
            qb[p] = *reinterpret_cast<const u64*>(bB + QOFF + 32 * p + 8 * t);
        }
        [[maybe_unused]] const unsigned qhal = (unsigned)qhA, qhah = (unsigned)(qhA >> 32), qhbl = (unsigned)qhB, qhbh = (unsigned)(qhB >> 32);
        const float dA = __half2float(__ushort_as_half((unsigned short)(hA.x & 0xFFFF))), mA = __half2float(__ushort_as_half((unsigned short)(hA.x >> 16)));
        const float dB = __half2float(__ushort_as_half((unsigned short)(hB.x & 0xFFFF))), mB = __half2float(__ushort_as_half((unsigned short)(hB.x >> 16)));
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            const In xa = q4_input(x + 256 * ib + 64 * p, has);
            const In xb = q4_input(x + 256 * ib + 64 * p + 32, has);
            const float2 xd0 = *reinterpret_cast<const float2*>(d0 + 8 * ib + 2 * p);
            const float2 xd1 = *reinterpret_cast<const float2*>(d1 + 8 * ib + 2 * p);
            const float2 xs0 = *reinterpret_cast<const float2*>(s0 + 8 * ib + 2 * p);
            const float2 xs1 = *reinterpret_cast<const float2*>(s1 + 8 * ib + 2 * p);
            const float e0[2] = {xd0.x, xd0.y}, e1[2] = {xd1.x, xd1.y};
            const float u0[2] = {xs0.x, xs0.y}, u1[2] = {xs1.x, xs1.y};
            const unsigned al = (unsigned)qa[p], ah = (unsigned)(qa[p] >> 32), bl = (unsigned)qb[p], bh = (unsigned)(qb[p] >> 32);
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                const int j = 2 * p + half, sh = 4 * half;
                float scA, mnA, scB, mnB;
                q4_k_scales(hA, j, scA, mnA);
                q4_k_scales(hB, j, scB, mnB);
                const int a[4] = {
                    (int)(((al >> sh) & M) | (Q5 ? (((qhal >> j) & H) << 4) : 0u)),
                    (int)(((bl >> sh) & M) | (Q5 ? (((qhbl >> j) & H) << 4) : 0u)),
                    (int)(((ah >> sh) & M) | (Q5 ? (((qhah >> j) & H) << 4) : 0u)),
                    (int)(((bh >> sh) & M) | (Q5 ? (((qhbh >> j) & H) << 4) : 0u))
                };
                int c[4] = {0, 0, 0, 0};
                q4_mma(c, a, half ? xb : xa);
                const float fA = dA * scA, oA = mA * mnA, fB = dB * scB, oB = mB * mnB;
                acc[0][0] += fA * (float)c[0] * e0[half] - oA * u0[half];
                acc[0][1] += fA * (float)c[1] * e1[half] - oA * u1[half];
                acc[0][2] += fB * (float)c[2] * e0[half] - oB * u0[half];
                acc[0][3] += fB * (float)c[3] * e1[half] - oB * u1[half];
            }
        }
    }
    FEW_EPILOGUE(1)
}

// NT tiles of eight inputs: for two tiles keep all block weights up front and load both
// input tiles ahead of their IMMAs; for four tiles Q4_K reads weights per pair with two
// input tiles at a time, while Q5_K keeps all block weights up front and processes one
// input tile at a time to keep local memory spills minimal at two resident blocks per SM.
template <int NT, bool Q5 = false, typename Code = short>
__device__ __forceinline__ void few_q4_k_wide_many(const u8* w, const Code* xq, const float* xd, const float* xs, float* y, int rows, int cols,
                                                   int n, bool adding, int shared, int block) {
    FEW_PROLOGUE(NT)
    typedef unsigned long long u64;
    constexpr int BLK = Q5 ? 176 : 144, QOFF = Q5 ? 48 : 16;
    constexpr bool ALLW = (NT <= 2) || Q5;
    constexpr bool PAIR = (NT <= 2) || !Q5;
    const int nb = cols / 256, groups = cols / 32;
    const u8* rowA = w + (size_t)rA * nb * BLK;
    const u8* rowB = w + (size_t)rB * nb * BLK;
    const unsigned M = 0x0F0F0F0Fu, H = 0x01010101u;
    using In = decltype(q4_input(xq, true));
    for (int ib = warp % shared; live && ib < nb; ib += shared) {
        const u8* bA = rowA + (size_t)ib * BLK;
        const u8* bB = rowB + (size_t)ib * BLK;
        const uint4 hA = *reinterpret_cast<const uint4*>(bA);
        const uint4 hB = *reinterpret_cast<const uint4*>(bB);
        [[maybe_unused]] const u64 qhA = Q5 ? *reinterpret_cast<const u64*>(bA + 16 + 8 * t) : 0ull;
        [[maybe_unused]] const u64 qhB = Q5 ? *reinterpret_cast<const u64*>(bB + 16 + 8 * t) : 0ull;
        u64 qa[4], qb[4];
        if constexpr (ALLW) {
            #pragma unroll
            for (int p = 0; p < 4; p++) {
                qa[p] = *reinterpret_cast<const u64*>(bA + QOFF + 32 * p + 8 * t);
                qb[p] = *reinterpret_cast<const u64*>(bB + QOFF + 32 * p + 8 * t);
            }
        }
        [[maybe_unused]] const unsigned qhal = (unsigned)qhA, qhah = (unsigned)(qhA >> 32), qhbl = (unsigned)qhB, qhbh = (unsigned)(qhB >> 32);
        const float dA = __half2float(__ushort_as_half((unsigned short)(hA.x & 0xFFFF))), mA = __half2float(__ushort_as_half((unsigned short)(hA.x >> 16)));
        const float dB = __half2float(__ushort_as_half((unsigned short)(hB.x & 0xFFFF))), mB = __half2float(__ushort_as_half((unsigned short)(hB.x >> 16)));
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            const u64 qap = ALLW ? qa[p] : *reinterpret_cast<const u64*>(bA + QOFF + 32 * p + 8 * t);
            const u64 qbp = ALLW ? qb[p] : *reinterpret_cast<const u64*>(bB + QOFF + 32 * p + 8 * t);
            const int G = 8 * ib + 2 * p;
            const unsigned al = (unsigned)qap, ah = (unsigned)(qap >> 32), bl = (unsigned)qbp, bh = (unsigned)(qbp >> 32);
            const int sh0 = 2 * p, sh1 = 2 * p + 1;
            const int a0[4] = {
                (int)((al & M) | (Q5 ? (((qhal >> sh0) & H) << 4) : 0u)),
                (int)((bl & M) | (Q5 ? (((qhbl >> sh0) & H) << 4) : 0u)),
                (int)((ah & M) | (Q5 ? (((qhah >> sh0) & H) << 4) : 0u)),
                (int)((bh & M) | (Q5 ? (((qhbh >> sh0) & H) << 4) : 0u))
            };
            const int a1[4] = {
                (int)(((al >> 4) & M) | (Q5 ? (((qhal >> sh1) & H) << 4) : 0u)),
                (int)(((bl >> 4) & M) | (Q5 ? (((qhbl >> sh1) & H) << 4) : 0u)),
                (int)(((ah >> 4) & M) | (Q5 ? (((qhah >> sh1) & H) << 4) : 0u)),
                (int)(((bh >> 4) & M) | (Q5 ? (((qhbh >> sh1) & H) << 4) : 0u))
            };
            float scA0, mnA0, scB0, mnB0, scA1, mnA1, scB1, mnB1;
            q4_k_scales(hA, 2 * p, scA0, mnA0);
            q4_k_scales(hB, 2 * p, scB0, mnB0);
            q4_k_scales(hA, 2 * p + 1, scA1, mnA1);
            q4_k_scales(hB, 2 * p + 1, scB1, mnB1);
            const float fA0 = dA * scA0, oA0 = mA * mnA0, fB0 = dB * scB0, oB0 = mB * mnB0;
            const float fA1 = dA * scA1, oA1 = mA * mnA1, fB1 = dB * scB1, oB1 = mB * mnB1;
            if constexpr (PAIR) {
                #pragma unroll
                for (int k0 = 0; k0 < NT; k0 += 2) {
                    In xa[2], xb[2];
                    float2 e0[2], e1[2], u0[2], u1[2];
                    #pragma unroll
                    for (int r = 0; r < 2; r++) {
                        const int k = k0 + r;
                        const int in = min(8 * k + g, n - 1), i0 = min(8 * k + 2 * t, n - 1), i1 = min(8 * k + 2 * t + 1, n - 1);
                        const Code* x = xq + (size_t)in * cols + 8 * t + 32 * G;
                        xa[r] = *reinterpret_cast<const In*>(x);
                        xb[r] = *reinterpret_cast<const In*>(x + 32);
                        e0[r] = *reinterpret_cast<const float2*>(xd + (size_t)i0 * groups + G);
                        e1[r] = *reinterpret_cast<const float2*>(xd + (size_t)i1 * groups + G);
                        u0[r] = *reinterpret_cast<const float2*>(xs + (size_t)i0 * groups + G);
                        u1[r] = *reinterpret_cast<const float2*>(xs + (size_t)i1 * groups + G);
                    }
                    #pragma unroll
                    for (int r = 0; r < 2; r++) {
                        const int k = k0 + r;
                        int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
                        q4_mma(c0, a0, xa[r]);
                        q4_mma(c1, a1, xb[r]);
                        acc[k][0] = fmaf(fA1 * (float)c1[0], e0[r].y, fmaf(-oA1, u0[r].y, fmaf(fA0 * (float)c0[0], e0[r].x, fmaf(-oA0, u0[r].x, acc[k][0]))));
                        acc[k][1] = fmaf(fA1 * (float)c1[1], e1[r].y, fmaf(-oA1, u1[r].y, fmaf(fA0 * (float)c0[1], e1[r].x, fmaf(-oA0, u1[r].x, acc[k][1]))));
                        acc[k][2] = fmaf(fB1 * (float)c1[2], e0[r].y, fmaf(-oB1, u0[r].y, fmaf(fB0 * (float)c0[2], e0[r].x, fmaf(-oB0, u0[r].x, acc[k][2]))));
                        acc[k][3] = fmaf(fB1 * (float)c1[3], e1[r].y, fmaf(-oB1, u1[r].y, fmaf(fB0 * (float)c0[3], e1[r].x, fmaf(-oB0, u1[r].x, acc[k][3]))));
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < NT; k++) {
                    const int in = min(8 * k + g, n - 1), i0 = min(8 * k + 2 * t, n - 1), i1 = min(8 * k + 2 * t + 1, n - 1);
                    const Code* x = xq + (size_t)in * cols + 8 * t + 32 * G;
                    const In xa = *reinterpret_cast<const In*>(x);
                    const In xb = *reinterpret_cast<const In*>(x + 32);
                    const float2 e0 = *reinterpret_cast<const float2*>(xd + (size_t)i0 * groups + G);
                    const float2 e1 = *reinterpret_cast<const float2*>(xd + (size_t)i1 * groups + G);
                    const float2 u0 = *reinterpret_cast<const float2*>(xs + (size_t)i0 * groups + G);
                    const float2 u1 = *reinterpret_cast<const float2*>(xs + (size_t)i1 * groups + G);
                    int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
                    q4_mma(c0, a0, xa);
                    q4_mma(c1, a1, xb);
                    acc[k][0] = fmaf(fA1 * (float)c1[0], e0.y, fmaf(-oA1, u0.y, fmaf(fA0 * (float)c0[0], e0.x, fmaf(-oA0, u0.x, acc[k][0]))));
                    acc[k][1] = fmaf(fA1 * (float)c1[1], e1.y, fmaf(-oA1, u1.y, fmaf(fA0 * (float)c0[1], e1.x, fmaf(-oA0, u1.x, acc[k][1]))));
                    acc[k][2] = fmaf(fB1 * (float)c1[2], e0.y, fmaf(-oB1, u0.y, fmaf(fB0 * (float)c0[2], e0.x, fmaf(-oB0, u0.x, acc[k][2]))));
                    acc[k][3] = fmaf(fB1 * (float)c1[3], e1.y, fmaf(-oB1, u1.y, fmaf(fB0 * (float)c0[3], e1.x, fmaf(-oB0, u1.x, acc[k][3]))));
                }
            }
        }
    }
    FEW_EPILOGUE(NT)
}

template <int NT>
__device__ __forceinline__ void few_q5_k_wide_many(const u8* w, const short* xq, const float* xd, const float* xs, float* y, int rows, int cols,
                                                   int n, bool adding, int shared, int block) {
    few_q4_k_wide_many<NT, true>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
}
