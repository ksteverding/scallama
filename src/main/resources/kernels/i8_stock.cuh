// The integer products of one weight row against up to N input rows that kernels.cu and
// streams.cu (a mixer's products, fused with what comes before and after them) share: the
// prologue and epilogue every one of them has, and the stock Q4_K and Q6_K rows. The
// macros are explained where kernels.cu includes this.

#define MATMUL_I8_PROLOGUE_MODE(ALLOW_SINGLE)                    \
    __shared__ float parts[N * WARP];                            \
    const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP; \
    const int r = (ALLOW_SINGLE && shared == 1) ? block * (blockDim.x / WARP) + warp : block * (blockDim.x / WARP / shared) + warp / shared; \
    const int within = (ALLOW_SINGLE && shared == 1) ? lane : (warp % shared) * WARP + lane; \
    const bool live = r < rows;                                  \
    if constexpr (ALLOW_SINGLE) { if (!live && shared == 1) return; } /* with others, it is still waited for below */ \
    const int groups = cols / WARP;                              \
    if (n > N || N == 1) n = N; /* for one row the count is a constant and the row loops go away */ \
    float s[N];                                                  \
    for (int t = 0; t < N; t++) s[t] = 0.0f;

#define MATMUL_I8_PROLOGUE MATMUL_I8_PROLOGUE_MODE(true)

#define MATMUL_I8_EPILOGUE_MODE(ALLOW_SINGLE)                    \
    if (ALLOW_SINGLE && shared == 1) {                           \
        for (int t = 0; t < n; t++) {                            \
            const float v = warp_sum(s[t]);                      \
            if (lane == 0) y[(size_t)t * rows + r] = adding ? y[(size_t)t * rows + r] + v : v; \
        }                                                        \
    } else {                                                     \
        for (int t = 0; t < n; t++) {                            \
            const float v = warp_sum(s[t]);                      \
            if (lane == 0) parts[t * WARP + warp] = v;           \
        }                                                        \
        __syncthreads();                                         \
        if (live && lane == 0 && warp % shared == 0)             \
            for (int t = 0; t < n; t++) {                        \
                float v = 0.0f;                                  \
                for (int k = 0; k < shared; k++) v += parts[t * WARP + warp + k]; \
                y[(size_t)t * rows + r] = adding ? y[(size_t)t * rows + r] + v : v; \
            }                                                    \
    }

#define MATMUL_I8_EPILOGUE MATMUL_I8_EPILOGUE_MODE(true)

// Both widths use the same weights, scales and lane reductions. Only
// the input words and their integer dot products differ.
__device__ __forceinline__ int dot16_bytes(uint4 w, const s8* x) {
    const int4 a = *reinterpret_cast<const int4*>(x);
    int d = dot4_i8(w.x, a.x, 0);
    d = dot4_i8(w.y, a.y, d);
    d = dot4_i8(w.z, a.z, d);
    return dot4_i8(w.w, a.w, d);
}

// Center four unsigned 6-bit weights. Adding 96 to each cannot carry.
// Flipping the top bit then gives signed bytes in -32..31.
__device__ __forceinline__ int centered_q6(unsigned word) {
    return (int)((word + 0x60606060u) ^ 0x80808080u);
}

__device__ __forceinline__ int dot4_q6(int word, const s8* x) {
    return dot4_i8(centered_q6(word), *reinterpret_cast<const int*>(x), 0);
}

#ifdef WIDE_INPUT
// Streaming loads for weight quant words read once per warp: keeping streaming
// weights out of L1 leaves the wider 16-bit input rows resident across warps.
__device__ __forceinline__ uint4 ldg_cs_u4(const u8* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ unsigned load32_cs(const u8* p) {
    unsigned short lo, hi;
    asm("ld.global.cs.u16 %0, [%1];" : "=h"(lo) : "l"(p));
    asm("ld.global.cs.u16 %0, [%1];" : "=h"(hi) : "l"(p + 2));
    return (unsigned)lo | ((unsigned)hi << 16);
}

// Signed int16 activations times four signed 8-bit weights. Each partial
// contains at most sixteen products. An 8-bit weight gives an integer
// below 2^26 in magnitude. With Q4 and Q6 even the float conversion is exact.
__device__ __forceinline__ int dot4_i16(int w, int2 x, int acc) {
#if __CUDA_ARCH__ >= 610
    int lo, sum;
    asm("dp2a.lo.s32.s32 %0, %1, %2, %3;" : "=r"(lo) : "r"(x.x), "r"(w), "r"(acc));
    asm("dp2a.hi.s32.s32 %0, %1, %2, %3;" : "=r"(sum) : "r"(x.y), "r"(w), "r"(lo));
    return sum;
#else
    return acc + (short)x.x*(s8)w + (short)(x.x>>16)*(s8)(w>>8) +
            (short)x.y*(s8)(w>>16) + (short)(x.y>>16)*(s8)(w>>24);
#endif
}

__device__ __forceinline__ int dot16_bytes(uint4 w, const short* x) {
    const int4 a = *reinterpret_cast<const int4*>(x);
    const int4 b = *reinterpret_cast<const int4*>(x + 8);
    int d = dot4_i16(w.x, make_int2(a.x, a.y), 0);
    d = dot4_i16(w.y, make_int2(a.z, a.w), d);
    d = dot4_i16(w.z, make_int2(b.x, b.y), d);
    return dot4_i16(w.w, make_int2(b.z, b.w), d);
}

__device__ __forceinline__ int dot4_q6(int word, const short* x) {
    return dot4_i16(centered_q6(word), *reinterpret_cast<const int2*>(x), 0);
}
#endif

template <typename Code>
__device__ __forceinline__ int dot16_q4(unsigned shift, uint4 w, const Code* x) {
    const unsigned mask = 0x0f0f0f0fu;
    const uint4 bytes = make_uint4((w.x >> shift) & mask, (w.y >> shift) & mask, (w.z >> shift) & mask, (w.w >> shift) & mask);
    return dot16_bytes(bytes, x);
}

// g selects a pair of consecutive 32-weight groups. Pairs 0 and 1 use
// the low six bits of each byte of h.y (scales) and h.z (minima).
// Pairs 2 and 3 use the upper two bits there and the nibbles of h.w.
__device__ __forceinline__ void q4_group_pair(uint4 h, int g, float& s1, float& m1, float& s2, float& m2) {
    const int shift = 16 * (g & 1);
    const unsigned sc = h.y >> shift, mn = h.z >> shift, low = h.w >> shift;
    const unsigned scales = g < 2 ? sc & 0x3f3fu : (low & 0x0f0fu) | ((sc >> 2) & 0x3030u);
    const unsigned mins = g < 2 ? mn & 0x3f3fu : ((low >> 4) & 0x0f0fu) | ((mn >> 2) & 0x3030u);
    s1 = (float)(scales & 255);
    s2 = (float)(scales >> 8);
    m1 = (float)(mins & 255);
    m2 = (float)(mins >> 8);
}

// Same lane layout as matmul_q4_k. The low nibbles of a chunk fall in 32-group 2g of the block
// and the high nibbles in group 2g + 1. Two lanes share each group pair; the one with the first
// half-chunk adds the offset (min) term.
template <int N, typename Code, bool AllowSingle = true>
__device__ __forceinline__ void q4_stock_i8(const u8* w, const Code* xq, const float* xd, const float* xs,
                                        float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    MATMUL_I8_PROLOGUE_MODE(AllowSingle)
    const int nb = cols / 256;
    const u8* row = w + (size_t)r * nb * 144;
    const int c = within % 8, g = c / 2;
    const int xo = 64 * g + 16 * (c % 2);
    for (int ib = within / 8; live && ib < nb; ib += 4 * shared) {
        const u8* b = row + (size_t)ib * 144;
        const uint4 q = *reinterpret_cast<const uint4*>(b + 16 + 16 * c);
        const uint4 h = *reinterpret_cast<const uint4*>(b);
        const float d = __half2float(__ushort_as_half((unsigned short)h.x));
        const float dmin = __half2float(__ushort_as_half((unsigned short)(h.x >> 16)));
        float s1, m1, s2, m2;
        q4_group_pair(h, g, s1, m1, s2, m2);
        const float ds1 = d * s1, ds2 = d * s2, om1 = dmin * m1, om2 = dmin * m2;
        const int G = 8 * ib + 2 * g;
        #pragma unroll
        for (int t = 0; t < N; t++) {
            if (t >= n) break;
            const Code* x = xq + (size_t)t * cols + 256 * ib + xo;
            const int ia = dot16_q4(0, q, x);
            const int jb = dot16_q4(4, q, x + 32);
            const float2 dx = *reinterpret_cast<const float2*>(xd + (size_t)t * groups + G);
            float acc = ds1 * (float)ia * dx.x + ds2 * (float)jb * dx.y;
            if (c % 2 == 0) {
                const float2 sx = *reinterpret_cast<const float2*>(xs + (size_t)t * groups + G);
                acc -= om1 * sx.x + om2 * sx.y;
            }
            s[t] += acc;
        }
    }
    MATMUL_I8_EPILOGUE_MODE(AllowSingle)
}

// Same lane layout as matmul_q6_k. The four weight runs of a lane fall in four consecutive
// 32-groups. Each dot centers its four weights before multiplying them.
template <int N, typename Code, bool AllowSingle = true, bool StreamWeights = false>
__device__ __forceinline__ void q6_stock_i8(const u8* w, const Code* xq, const float* xd, const float* xs,
                                        float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    MATMUL_I8_PROLOGUE_MODE(AllowSingle)
    const int nb = cols / 256;
    const u8* row = w + (size_t)r * nb * 210;
    const int half = (within / 8) % 2;
    const int k = within % 8;
    const int is = k / 4;
    // For two inputs, overlap loads of the next Q6_K block with the current dots.
    // Keep the lane's summation order, including a possible unpaired final block.
    if (live) {
        #pragma unroll (N == 2 ? 2 : 0)
        for (int ib = within / 16; ib < nb; ib += 2 * shared) {
            const u8* b = row + (size_t)ib * 210;
            const float d = h2f(b + 208);
            const s8* sc = reinterpret_cast<const s8*>(b + 192 + 8 * half) + is;
#ifdef WIDE_INPUT
            const unsigned qa = (StreamWeights && sizeof(Code) == 2) ? load32_cs(b + 64 * half + 4 * k)
                                                                     : load32(b + 64 * half + 4 * k);
            const unsigned qb = (StreamWeights && sizeof(Code) == 2) ? load32_cs(b + 64 * half + 4 * k + 32)
                                                                     : load32(b + 64 * half + 4 * k + 32);
            const unsigned qh = (StreamWeights && sizeof(Code) == 2) ? load32_cs(b + 128 + 32 * half + 4 * k)
                                                                     : load32(b + 128 + 32 * half + 4 * k);
#else
            const unsigned qa = load32(b + 64 * half + 4 * k);
            const unsigned qb = load32(b + 64 * half + 4 * k + 32);
            const unsigned qh = load32(b + 128 + 32 * half + 4 * k);
#endif
            const int w0 = (int)((qa & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
            const int w1 = (int)((qb & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2));
            const int w2 = (int)(((qa >> 4) & 0x0F0F0F0Fu) | (qh & 0x30303030u));
            const int w3 = (int)(((qb >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2));
            const float f0 = d * (float)sc[0], f1 = d * (float)sc[2], f2 = d * (float)sc[4], f3 = d * (float)sc[6];
            const int xo = 256 * ib + 128 * half + 4 * k;
            const int G = 8 * ib + 4 * half;
            for (int t = 0; t < n; t++) {
                const Code* x = xq + (size_t)t * cols + xo;
                const int a0 = dot4_q6(w0, x);
                const int a1 = dot4_q6(w1, x + 32);
                const int a2 = dot4_q6(w2, x + 64);
                const int a3 = dot4_q6(w3, x + 96);
                const float4 dx = *reinterpret_cast<const float4*>(xd + (size_t)t * groups + G);
                s[t] += f0 * (float)a0 * dx.x + f1 * (float)a1 * dx.y + f2 * (float)a2 * dx.z + f3 * (float)a3 * dx.w;
            }
        }
    }
    MATMUL_I8_EPILOGUE_MODE(AllowSingle)
}

#ifdef WIDE_INPUT
template <int N>
__device__ __noinline__ void q4_stock_i16_fallback(const u8* w, const short* xq, const float* xd, const float* xs,
                                                   float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    if (shared == 1) {
        q4_stock_i8<N, short, true>(w, xq, xd, xs, y, rows, cols, n, adding, 1, block);
    } else {
        q4_stock_i8<N, short, false>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
    }
}

template <int N>
__device__ __noinline__ void q6_stock_i16_fallback(const u8* w, const short* xq, const float* xd, const float* xs,
                                                   float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    if (shared == 1) {
        q6_stock_i8<N, short, true>(w, xq, xd, xs, y, rows, cols, n, adding, 1, block);
    } else {
        q6_stock_i8<N, short, false>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
    }
}

// Dense 16-bit Q4_K rows for N = 2..8 and shared <= 2: each of four warps handles
// two consecutive weight rows so the 16-bit input loads (which dominate multi-row
// decode) are halved while keeping every integer dot and FP32 addition order identical
// to q4_stock_i8.
template <int N>
__device__ __forceinline__ void q4_k_i16_rows(const u8* w, const short* xq, const float* xd, const float* xs,
                                              float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    if constexpr (N == 1) {
        q4_stock_i8<1>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
        return;
    }
    if (shared > 2 || blockDim.x != 8 * WARP || n != N) {
        q4_stock_i16_fallback<N>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
        return;
    }
    __shared__ float parts[N * 2 * 4];
    const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP;
    if (warp >= 4) return;
    const int r0 = (block * (4 / shared) + warp / shared) * 2;
    const int within = shared == 1 ? lane : (warp % shared) * WARP + lane;
    const bool live0 = r0 < rows;
    if (!live0 && shared == 1) return;
    const int groups = cols / WARP;
    const int nb = cols / 256;
    const int c = within % 8, g = c / 2;
    const int xo = 64 * g + 16 * (c % 2);
    float s0[N], s1[N];
    #pragma unroll
    for (int t = 0; t < N; t++) { s0[t] = 0.0f; s1[t] = 0.0f; }

    const u8* row0 = w + (size_t)(live0 ? r0 : rows - 1) * nb * 144;
    const u8* row1 = w + (size_t)(r0 + 1 < rows ? r0 + 1 : rows - 1) * nb * 144;
    const unsigned mask = 0x0f0f0f0fu;

    if (live0) {
        for (int ib = within / 8; ib < nb; ib += 4 * shared) {
            const u8* b0 = row0 + (size_t)ib * 144;
            const u8* b1 = row1 + (size_t)ib * 144;
            const uint4 q0 = ldg_cs_u4(b0 + 16 + 16 * c);
            const uint4 h0 = *reinterpret_cast<const uint4*>(b0);
            const uint4 q1 = ldg_cs_u4(b1 + 16 + 16 * c);
            const uint4 h1 = *reinterpret_cast<const uint4*>(b1);
            float sc01, mn01, sc02, mn02, sc11, mn11, sc12, mn12;
            q4_group_pair(h0, g, sc01, mn01, sc02, mn02);
            q4_group_pair(h1, g, sc11, mn11, sc12, mn12);
            const float d0 = __half2float(__ushort_as_half((unsigned short)h0.x));
            const float dm0 = __half2float(__ushort_as_half((unsigned short)(h0.x >> 16)));
            const float d1 = __half2float(__ushort_as_half((unsigned short)h1.x));
            const float dm1 = __half2float(__ushort_as_half((unsigned short)(h1.x >> 16)));
            const float ds01 = d0 * sc01, ds02 = d0 * sc02, om01 = dm0 * mn01, om02 = dm0 * mn02;
            const float ds11 = d1 * sc11, ds12 = d1 * sc12, om11 = dm1 * mn11, om12 = dm1 * mn12;
            const int G = 8 * ib + 2 * g;
            #pragma unroll
            for (int t = 0; t < N; t++) {
                const short* x = xq + (size_t)t * cols + 256 * ib + xo;
                const int4 xa0 = *reinterpret_cast<const int4*>(x);
                const int4 xb0 = *reinterpret_cast<const int4*>(x + 8);
                int ia0 = dot4_i16(q0.x & mask, make_int2(xa0.x, xa0.y), 0);
                ia0 = dot4_i16(q0.y & mask, make_int2(xa0.z, xa0.w), ia0);
                ia0 = dot4_i16(q0.z & mask, make_int2(xb0.x, xb0.y), ia0);
                ia0 = dot4_i16(q0.w & mask, make_int2(xb0.z, xb0.w), ia0);
                int ia1 = dot4_i16(q1.x & mask, make_int2(xa0.x, xa0.y), 0);
                ia1 = dot4_i16(q1.y & mask, make_int2(xa0.z, xa0.w), ia1);
                ia1 = dot4_i16(q1.z & mask, make_int2(xb0.x, xb0.y), ia1);
                ia1 = dot4_i16(q1.w & mask, make_int2(xb0.z, xb0.w), ia1);

                const int4 xa1 = *reinterpret_cast<const int4*>(x + 32);
                const int4 xb1 = *reinterpret_cast<const int4*>(x + 40);
                int jb0 = dot4_i16((q0.x >> 4) & mask, make_int2(xa1.x, xa1.y), 0);
                jb0 = dot4_i16((q0.y >> 4) & mask, make_int2(xa1.z, xa1.w), jb0);
                jb0 = dot4_i16((q0.z >> 4) & mask, make_int2(xb1.x, xb1.y), jb0);
                jb0 = dot4_i16((q0.w >> 4) & mask, make_int2(xb1.z, xb1.w), jb0);
                int jb1 = dot4_i16((q1.x >> 4) & mask, make_int2(xa1.x, xa1.y), 0);
                jb1 = dot4_i16((q1.y >> 4) & mask, make_int2(xa1.z, xa1.w), jb1);
                jb1 = dot4_i16((q1.z >> 4) & mask, make_int2(xb1.x, xb1.y), jb1);
                jb1 = dot4_i16((q1.w >> 4) & mask, make_int2(xb1.z, xb1.w), jb1);

                const float2 dx = *reinterpret_cast<const float2*>(xd + (size_t)t * groups + G);
                float acc0 = ds01 * (float)ia0 * dx.x + ds02 * (float)jb0 * dx.y;
                float acc1 = ds11 * (float)ia1 * dx.x + ds12 * (float)jb1 * dx.y;
                if (c % 2 == 0) {
                    const float2 sx = *reinterpret_cast<const float2*>(xs + (size_t)t * groups + G);
                    acc0 -= om01 * sx.x + om02 * sx.y;
                    acc1 -= om11 * sx.x + om12 * sx.y;
                }
                s0[t] += acc0;
                s1[t] += acc1;
            }
        }
    }
    if (shared == 1) {
        #pragma unroll
        for (int t = 0; t < N; t++) {
            const float v0 = warp_sum(s0[t]);
            const float v1 = warp_sum(s1[t]);
            if (lane == 0) {
                y[(size_t)t * rows + r0] = adding ? y[(size_t)t * rows + r0] + v0 : v0;
                if (r0 + 1 < rows) y[(size_t)t * rows + r0 + 1] = adding ? y[(size_t)t * rows + r0 + 1] + v1 : v1;
            }
        }
    } else {
        #pragma unroll
        for (int t = 0; t < N; t++) {
            const float v0 = warp_sum(s0[t]);
            const float v1 = warp_sum(s1[t]);
            if (lane == 0) {
                parts[(t * 2 + 0) * 4 + warp] = v0;
                parts[(t * 2 + 1) * 4 + warp] = v1;
            }
        }
        // Only warps 0..3 (128 threads) remain active; synchronize those 128 threads
        // on named barrier 1 so exited warps 4..7 hold no scheduler slots.
        asm volatile("bar.sync 1, 128;" ::: "memory");
        if (live0 && lane == 0 && warp % 2 == 0) {
            #pragma unroll
            for (int t = 0; t < N; t++) {
                const float v0 = parts[(t * 2 + 0) * 4 + warp] + parts[(t * 2 + 0) * 4 + warp + 1];
                const float v1 = parts[(t * 2 + 1) * 4 + warp] + parts[(t * 2 + 1) * 4 + warp + 1];
                y[(size_t)t * rows + r0] = adding ? y[(size_t)t * rows + r0] + v0 : v0;
                if (r0 + 1 < rows) y[(size_t)t * rows + r0 + 1] = adding ? y[(size_t)t * rows + r0 + 1] + v1 : v1;
            }
        }
    }
}

// Dense 16-bit Q6_K rows for N = 2..8 and shared <= 2: same two-row-per-warp reuse
// and streaming weight loads as q4_k_i16_rows, preserving every dot and addition order.
template <int N>
__device__ __forceinline__ void q6_k_i16_rows(const u8* w, const short* xq, const float* xd, const float* xs,
                                              float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    if constexpr (N == 1) {
        q6_stock_i8<1, short, true, true>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
        return;
    }
    if (shared > 2 || blockDim.x != 8 * WARP || n != N) {
        q6_stock_i16_fallback<N>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
        return;
    }
    __shared__ float parts[N * 2 * 4];
    const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP;
    if (warp >= 4) return;
    const int r0 = (block * (4 / shared) + warp / shared) * 2;
    const int within = shared == 1 ? lane : (warp % shared) * WARP + lane;
    const bool live0 = r0 < rows;
    if (!live0 && shared == 1) return;
    const int groups = cols / WARP;
    const int nb = cols / 256;
    const int half = (within / 8) % 2;
    const int k = within % 8;
    const int is = k / 4;
    float s0[N], s1[N];
    #pragma unroll
    for (int t = 0; t < N; t++) { s0[t] = 0.0f; s1[t] = 0.0f; }

    const u8* row0 = w + (size_t)(live0 ? r0 : rows - 1) * nb * 210;
    const u8* row1 = w + (size_t)(r0 + 1 < rows ? r0 + 1 : rows - 1) * nb * 210;

    if (live0) {
        for (int ib = within / 16; ib < nb; ib += 2 * shared) {
            int wv0[4], wv1[4];
            float f0[4], f1[4];
            {
                const u8* b = row0 + (size_t)ib * 210;
                const float d = h2f(b + 208);
                const s8* sc = reinterpret_cast<const s8*>(b + 192 + 8 * half) + is;
                const unsigned qa = load32_cs(b + 64 * half + 4 * k);
                const unsigned qb = load32_cs(b + 64 * half + 4 * k + 32);
                const unsigned qh = load32_cs(b + 128 + 32 * half + 4 * k);
                wv0[0] = centered_q6((qa & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
                wv0[1] = centered_q6((qb & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2));
                wv0[2] = centered_q6(((qa >> 4) & 0x0F0F0F0Fu) | (qh & 0x30303030u));
                wv0[3] = centered_q6(((qb >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2));
                f0[0] = d * (float)sc[0]; f0[1] = d * (float)sc[2]; f0[2] = d * (float)sc[4]; f0[3] = d * (float)sc[6];
            }
            {
                const u8* b = row1 + (size_t)ib * 210;
                const float d = h2f(b + 208);
                const s8* sc = reinterpret_cast<const s8*>(b + 192 + 8 * half) + is;
                const unsigned qa = load32_cs(b + 64 * half + 4 * k);
                const unsigned qb = load32_cs(b + 64 * half + 4 * k + 32);
                const unsigned qh = load32_cs(b + 128 + 32 * half + 4 * k);
                wv1[0] = centered_q6((qa & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
                wv1[1] = centered_q6((qb & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2));
                wv1[2] = centered_q6(((qa >> 4) & 0x0F0F0F0Fu) | (qh & 0x30303030u));
                wv1[3] = centered_q6(((qb >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2));
                f1[0] = d * (float)sc[0]; f1[1] = d * (float)sc[2]; f1[2] = d * (float)sc[4]; f1[3] = d * (float)sc[6];
            }
            const int xo = 256 * ib + 128 * half + 4 * k;
            const int G = 8 * ib + 4 * half;
            #pragma unroll
            for (int t = 0; t < N; t++) {
                const short* x = xq + (size_t)t * cols + xo;
                const int2 x0 = *reinterpret_cast<const int2*>(x);
                const int a00 = dot4_i16(wv0[0], x0, 0), a10 = dot4_i16(wv1[0], x0, 0);
                const int2 x1 = *reinterpret_cast<const int2*>(x + 32);
                const int a01 = dot4_i16(wv0[1], x1, 0), a11 = dot4_i16(wv1[1], x1, 0);
                const int2 x2 = *reinterpret_cast<const int2*>(x + 64);
                const int a02 = dot4_i16(wv0[2], x2, 0), a12 = dot4_i16(wv1[2], x2, 0);
                const int2 x3 = *reinterpret_cast<const int2*>(x + 96);
                const int a03 = dot4_i16(wv0[3], x3, 0), a13 = dot4_i16(wv1[3], x3, 0);
                const float4 dx = *reinterpret_cast<const float4*>(xd + (size_t)t * groups + G);
                s0[t] += f0[0] * (float)a00 * dx.x + f0[1] * (float)a01 * dx.y + f0[2] * (float)a02 * dx.z + f0[3] * (float)a03 * dx.w;
                s1[t] += f1[0] * (float)a10 * dx.x + f1[1] * (float)a11 * dx.y + f1[2] * (float)a12 * dx.z + f1[3] * (float)a13 * dx.w;
            }
        }
    }
    if (shared == 1) {
        #pragma unroll
        for (int t = 0; t < N; t++) {
            const float v0 = warp_sum(s0[t]);
            const float v1 = warp_sum(s1[t]);
            if (lane == 0) {
                y[(size_t)t * rows + r0] = adding ? y[(size_t)t * rows + r0] + v0 : v0;
                if (r0 + 1 < rows) y[(size_t)t * rows + r0 + 1] = adding ? y[(size_t)t * rows + r0 + 1] + v1 : v1;
            }
        }
    } else {
        #pragma unroll
        for (int t = 0; t < N; t++) {
            const float v0 = warp_sum(s0[t]);
            const float v1 = warp_sum(s1[t]);
            if (lane == 0) {
                parts[(t * 2 + 0) * 4 + warp] = v0;
                parts[(t * 2 + 1) * 4 + warp] = v1;
            }
        }
        asm volatile("bar.sync 1, 128;" ::: "memory");
        if (live0 && lane == 0 && warp % 2 == 0) {
            #pragma unroll
            for (int t = 0; t < N; t++) {
                const float v0 = parts[(t * 2 + 0) * 4 + warp] + parts[(t * 2 + 0) * 4 + warp + 1];
                const float v1 = parts[(t * 2 + 1) * 4 + warp] + parts[(t * 2 + 1) * 4 + warp + 1];
                y[(size_t)t * rows + r0] = adding ? y[(size_t)t * rows + r0] + v0 : v0;
                if (r0 + 1 < rows) y[(size_t)t * rows + r0 + 1] = adding ? y[(size_t)t * rows + r0 + 1] + v1 : v1;
            }
        }
    }
}
#endif
