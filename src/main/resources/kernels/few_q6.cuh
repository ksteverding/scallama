// Q6_K tiles share the row mapping and reduction in few_q4.cuh.
// Each sub-block has sixteen signed weights after subtracting 32.
// Split a signed short x as 256 * high(x) + low(x), with an unsigned
// low byte. Each dot is at most 16 * 32 * 32768 in magnitude.

__device__ __forceinline__ void mma_k16(int* c, const int* a, const int* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]));
}

__device__ __forceinline__ void q6_mma(int* c, const int* a, const s8* x, bool has) {
    const int b = has ? *reinterpret_cast<const int*>(x) : 0;
    mma_k16(c, a, &b);
}

#ifdef WIDE_INPUT
__device__ __forceinline__ void q6_mma_v(int* c, const int* a, uint2 b) {
    const int hi = (int)__byte_perm(b.x, b.y, 0x7531);
    const int lo = (int)__byte_perm(b.x, b.y, 0x6420);
    int h[4] = {};
    mma_k16(h, a, &hi);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.u8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(lo));
    for (int i = 0; i < 4; i++) c[i] += 256 * h[i];
}
#endif

__device__ __forceinline__ void q6_mma(int* c, const int* a, const short* x, bool has) {
    const uint2 b = has ? *reinterpret_cast<const uint2*>(x) : make_uint2(0, 0);
    const int hi = (int)__byte_perm(b.x, b.y, 0x7531);
    const int lo = (int)__byte_perm(b.x, b.y, 0x6420);
    int h[4] = {};
    mma_k16(h, a, &hi);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.u8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(lo));
    for (int i = 0; i < 4; i++) c[i] += 256 * h[i];
}

template<typename Code>
__device__ __forceinline__ void few_q6_k(const u8* w, const Code* xq, const float* xd, const float*, float* y, int rows, int cols,
                                         int n, bool adding, int shared, int block) {
    FEW_PROLOGUE(1)
    const bool has = g < n;
    const int nb = cols / 256, groups = cols / 32;
    const u8* rowA = w + (size_t)rA * nb * 210;
    const u8* rowB = w + (size_t)rB * nb * 210;
    const Code* x = xq + (size_t)(has ? g : 0) * cols + 4 * t;
    const float* d0 = xd + (size_t)min(2 * t, n - 1) * groups;
    const float* d1 = xd + (size_t)min(2 * t + 1, n - 1) * groups;
    const unsigned LO = 0x0F0F0F0Fu, TOP = 0x80808080u, BIAS = 0x20202020u;
    for (int ib = warp % shared; live && ib < nb; ib += shared) {
        const u8* bA = rowA + (size_t)ib * 210;
        const u8* bB = rowB + (size_t)ib * 210;
        const float dA = __half2float(*reinterpret_cast<const __half*>(bA + 208)), dB = __half2float(*reinterpret_cast<const __half*>(bB + 208));
        const float4 ea = *reinterpret_cast<const float4*>(d0 + 8 * ib), eb = *reinterpret_cast<const float4*>(d0 + 8 * ib + 4);
        const float4 fa = *reinterpret_cast<const float4*>(d1 + 8 * ib), fb = *reinterpret_cast<const float4*>(d1 + 8 * ib + 4);
        const float e0[8] = {ea.x, ea.y, ea.z, ea.w, eb.x, eb.y, eb.z, eb.w};
        const float e1[8] = {fa.x, fa.y, fa.z, fa.w, fb.x, fb.y, fb.z, fb.w};
        for (int half = 0; half < 2; half++) {
            // The scales of the half's eight sub-blocks, of both rows.
            const unsigned sAl = load32(bA + 192 + 8 * half), sAh = load32(bA + 196 + 8 * half);
            const unsigned sBl = load32(bB + 192 + 8 * half), sBh = load32(bB + 196 + 8 * half);
#ifdef WIDE_INPUT
            // Preload both 16-column weight halves and each half's 16-bit inputs ahead of the IMMAs.
            unsigned qaA[2], qbA[2], qhA[2], qaB[2], qbB[2], qhB[2];
            #pragma unroll
            for (int is = 0; is < 2; is++) {
                const int o = 64 * half + 16 * is + 4 * t, oh = 128 + 32 * half + 16 * is + 4 * t;
                qaA[is] = load32(bA + o); qbA[is] = load32(bA + o + 32); qhA[is] = load32(bA + oh);
                qaB[is] = load32(bB + o); qbB[is] = load32(bB + o + 32); qhB[is] = load32(bB + oh);
            }
            #pragma unroll
            for (int is = 0; is < 2; is++) {
                const unsigned uA[4] = {(qaA[is] & LO) | ((qhA[is] & 0x03030303u) << 4), (qbA[is] & LO) | ((qhA[is] & 0x0C0C0C0Cu) << 2),
                                        ((qaA[is] >> 4) & LO) | (qhA[is] & 0x30303030u), ((qbA[is] >> 4) & LO) | ((qhA[is] & 0xC0C0C0C0u) >> 2)};
                const unsigned uB[4] = {(qaB[is] & LO) | ((qhB[is] & 0x03030303u) << 4), (qbB[is] & LO) | ((qhB[is] & 0x0C0C0C0Cu) << 2),
                                        ((qaB[is] >> 4) & LO) | (qhB[is] & 0x30303030u), ((qbB[is] >> 4) & LO) | ((qhB[is] & 0xC0C0C0C0u) >> 2)};
                uint2 bx[4];
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    const short* px = reinterpret_cast<const short*>(x + 256 * ib + 128 * half + 32 * q + 16 * is);
                    bx[q] = has ? *reinterpret_cast<const uint2*>(px) : make_uint2(0, 0);
                }
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    // Each byte less 32, in two's complement.
                    const int a[2] = {(int)(((uA[q] | TOP) - BIAS) ^ TOP), (int)(((uB[q] | TOP) - BIAS) ^ TOP)};
                    int c[4] = {};
                    q6_mma_v(c, a, bx[q]);
                    const int j = 2 * q + is; // the sub-block among the half's eight
                    const float fA = dA * (float)(s8)(((j < 4 ? sAl : sAh) >> (8 * (j & 3))) & 0xFFu);
                    const float fB = dB * (float)(s8)(((j < 4 ? sBl : sBh) >> (8 * (j & 3))) & 0xFFu);
                    const float x0 = e0[4 * half + q], x1 = e1[4 * half + q];
                    acc[0][0] += fA * (float)c[0] * x0;
                    acc[0][1] += fA * (float)c[1] * x1;
                    acc[0][2] += fB * (float)c[2] * x0;
                    acc[0][3] += fB * (float)c[3] * x1;
                }
            }
#else
            for (int is = 0; is < 2; is++) {
                const int o = 64 * half + 16 * is + 4 * t, oh = 128 + 32 * half + 16 * is + 4 * t;
                const unsigned qaA = load32(bA + o), qbA = load32(bA + o + 32), qhA = load32(bA + oh);
                const unsigned qaB = load32(bB + o), qbB = load32(bB + o + 32), qhB = load32(bB + oh);
                const unsigned uA[4] = {(qaA & LO) | ((qhA & 0x03030303u) << 4), (qbA & LO) | ((qhA & 0x0C0C0C0Cu) << 2),
                                        ((qaA >> 4) & LO) | (qhA & 0x30303030u), ((qbA >> 4) & LO) | ((qhA & 0xC0C0C0C0u) >> 2)};
                const unsigned uB[4] = {(qaB & LO) | ((qhB & 0x03030303u) << 4), (qbB & LO) | ((qhB & 0x0C0C0C0Cu) << 2),
                                        ((qaB >> 4) & LO) | (qhB & 0x30303030u), ((qbB >> 4) & LO) | ((qhB & 0xC0C0C0C0u) >> 2)};
                for (int q = 0; q < 4; q++) {
                    // Each byte less 32, in two's complement.
                    const int a[2] = {(int)(((uA[q] | TOP) - BIAS) ^ TOP), (int)(((uB[q] | TOP) - BIAS) ^ TOP)};
                    int c[4] = {};
                    q6_mma(c, a, x + 256 * ib + 128 * half + 32 * q + 16 * is, has);
                    const int j = 2 * q + is; // the sub-block among the half's eight
                    const float fA = dA * (float)(s8)(((j < 4 ? sAl : sAh) >> (8 * (j & 3))) & 0xFFu);
                    const float fB = dB * (float)(s8)(((j < 4 ? sBl : sBh) >> (8 * (j & 3))) & 0xFFu);
                    const float x0 = e0[4 * half + q], x1 = e1[4 * half + q];
                    acc[0][0] += fA * (float)c[0] * x0;
                    acc[0][1] += fA * (float)c[1] * x1;
                    acc[0][2] += fB * (float)c[2] * x0;
                    acc[0][3] += fB * (float)c[3] * x1;
                }
            }
#endif
        }
    }
    FEW_EPILOGUE(1)
}

template <int NT, typename Code>
__device__ __forceinline__ void few_q6_k_many(const u8* w, const Code* xq, const float* xd, const float*, float* y, int rows, int cols,
                                              int n, bool adding, int shared, int block) {
    FEW_PROLOGUE(NT)
    const int nb = cols / 256, groups = cols / 32;
    const u8* rowA = w + (size_t)rA * nb * 210;
    const u8* rowB = w + (size_t)rB * nb * 210;
    const unsigned LO = 0x0F0F0F0Fu;
    for (int ib = warp % shared; live && ib < nb; ib += shared) {
        const u8* bA = rowA + (size_t)ib * 210;
        const u8* bB = rowB + (size_t)ib * 210;
        const float dA = __half2float(*reinterpret_cast<const __half*>(bA + 208)), dB = __half2float(*reinterpret_cast<const __half*>(bB + 208));
        for (int half = 0; half < 2; half++) {
            const unsigned sAl = load32(bA + 192 + 8 * half), sAh = load32(bA + 196 + 8 * half);
            const unsigned sBl = load32(bB + 192 + 8 * half), sBh = load32(bB + 196 + 8 * half);
            // Pair both 16-column sub-blocks of each 32-column input group so xd is loaded once per group.
            const int o0 = 64 * half + 4 * t, oh0 = 128 + 32 * half + 4 * t;
            const unsigned qaA0 = load32(bA + o0), qbA0 = load32(bA + o0 + 32), qhA0 = load32(bA + oh0);
            const unsigned qaB0 = load32(bB + o0), qbB0 = load32(bB + o0 + 32), qhB0 = load32(bB + oh0);
            const unsigned qaA1 = load32(bA + o0 + 16), qbA1 = load32(bA + o0 + 48), qhA1 = load32(bA + oh0 + 16);
            const unsigned qaB1 = load32(bB + o0 + 16), qbB1 = load32(bB + o0 + 48), qhB1 = load32(bB + oh0 + 16);
            const unsigned uA0[4] = {(qaA0 & LO) | ((qhA0 & 0x03030303u) << 4), (qbA0 & LO) | ((qhA0 & 0x0C0C0C0Cu) << 2),
                                     ((qaA0 >> 4) & LO) | (qhA0 & 0x30303030u), ((qbA0 >> 4) & LO) | ((qhA0 & 0xC0C0C0C0u) >> 2)};
            const unsigned uB0[4] = {(qaB0 & LO) | ((qhB0 & 0x03030303u) << 4), (qbB0 & LO) | ((qhB0 & 0x0C0C0C0Cu) << 2),
                                     ((qaB0 >> 4) & LO) | (qhB0 & 0x30303030u), ((qbB0 >> 4) & LO) | ((qhB0 & 0xC0C0C0C0u) >> 2)};
            const unsigned uA1[4] = {(qaA1 & LO) | ((qhA1 & 0x03030303u) << 4), (qbA1 & LO) | ((qhA1 & 0x0C0C0C0Cu) << 2),
                                     ((qaA1 >> 4) & LO) | (qhA1 & 0x30303030u), ((qbA1 >> 4) & LO) | ((qhA1 & 0xC0C0C0C0u) >> 2)};
            const unsigned uB1[4] = {(qaB1 & LO) | ((qhB1 & 0x03030303u) << 4), (qbB1 & LO) | ((qhB1 & 0x0C0C0C0Cu) << 2),
                                     ((qaB1 >> 4) & LO) | (qhB1 & 0x30303030u), ((qbB1 >> 4) & LO) | ((qhB1 & 0xC0C0C0C0u) >> 2)};
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                const int a0[2] = {(int)((uA0[q] + 0x60606060u) ^ 0x80808080u), (int)((uB0[q] + 0x60606060u) ^ 0x80808080u)};
                const int a1[2] = {(int)((uA1[q] + 0x60606060u) ^ 0x80808080u), (int)((uB1[q] + 0x60606060u) ^ 0x80808080u)};
                const int j0 = 2 * q, j1 = 2 * q + 1;
                const unsigned sA = j0 < 4 ? sAl : sAh, sB = j0 < 4 ? sBl : sBh;
                const float fA0 = dA * (float)(s8)((sA >> (8 * (j0 & 3))) & 0xFFu);
                const float fA1 = dA * (float)(s8)((sA >> (8 * (j1 & 3))) & 0xFFu);
                const float fB0 = dB * (float)(s8)((sB >> (8 * (j0 & 3))) & 0xFFu);
                const float fB1 = dB * (float)(s8)((sB >> (8 * (j1 & 3))) & 0xFFu);
                const int G = 8 * ib + 4 * half + q, at = 256 * ib + 128 * half + 32 * q + 4 * t;
#ifdef WIDE_INPUT
                #pragma unroll
                for (int k0 = 0; k0 < NT; k0 += 2) {
                    uint2 bx0[2], bx1[2];
                    float vx0[2], vx1[2];
                    #pragma unroll
                    for (int r = 0; r < 2; r++) {
                        const int k = k0 + r;
                        const int in = 8 * k + g, i0 = min(8 * k + 2 * t, n - 1), i1 = min(8 * k + 2 * t + 1, n - 1);
                        const bool has = in < n;
                        const short* p = reinterpret_cast<const short*>(xq + (size_t)(has ? in : 0) * cols + at);
                        bx0[r] = has ? *reinterpret_cast<const uint2*>(p) : make_uint2(0, 0);
                        bx1[r] = has ? *reinterpret_cast<const uint2*>(p + 16) : make_uint2(0, 0);
                        vx0[r] = xd[(size_t)i0 * groups + G];
                        vx1[r] = xd[(size_t)i1 * groups + G];
                    }
                    #pragma unroll
                    for (int r = 0; r < 2; r++) {
                        const int k = k0 + r;
                        if (8 * k >= n) break;
                        int c0[4] = {}, c1[4] = {};
                        q6_mma_v(c0, a0, bx0[r]);
                        q6_mma_v(c1, a1, bx1[r]);
                        acc[k][0] = fmaf(vx0[r], fmaf(fA0, (float)c0[0], fA1 * (float)c1[0]), acc[k][0]);
                        acc[k][1] = fmaf(vx1[r], fmaf(fA0, (float)c0[1], fA1 * (float)c1[1]), acc[k][1]);
                        acc[k][2] = fmaf(vx0[r], fmaf(fB0, (float)c0[2], fB1 * (float)c1[2]), acc[k][2]);
                        acc[k][3] = fmaf(vx1[r], fmaf(fB0, (float)c0[3], fB1 * (float)c1[3]), acc[k][3]);
                    }
                }
#else
                #pragma unroll
                for (int k = 0; k < NT; k++) {
                    if (8 * k >= n) break;
                    const int in = 8 * k + g, i0 = min(8 * k + 2 * t, n - 1), i1 = min(8 * k + 2 * t + 1, n - 1);
                    const Code* p = xq + (size_t)(in < n ? in : 0) * cols + at;
                    int c0[4] = {}, c1[4] = {};
                    q6_mma(c0, a0, p, in < n);
                    q6_mma(c1, a1, p + 16, in < n);
                    const float x0 = xd[(size_t)i0 * groups + G], x1 = xd[(size_t)i1 * groups + G];
                    acc[k][0] = fmaf(x0, fmaf(fA0, (float)c0[0], fA1 * (float)c1[0]), acc[k][0]);
                    acc[k][1] = fmaf(x1, fmaf(fA0, (float)c0[1], fA1 * (float)c1[1]), acc[k][1]);
                    acc[k][2] = fmaf(x0, fmaf(fB0, (float)c0[2], fB1 * (float)c1[2]), acc[k][2]);
                    acc[k][3] = fmaf(x1, fmaf(fB0, (float)c0[3], fB1 * (float)c1[3]), acc[k][3]);
                }
#endif
            }
        }
    }
    FEW_EPILOGUE(NT)
}
