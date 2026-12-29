#include "mxfp4.cuh"
// The Q4_K and Q6_K products of a few input rows (two to eight) that take R weight rows at
// once, R = 2 or 4: a lane loads each word of the input and its scales once for R weight rows,
// where the kernels of kernels.cu load it again for every row. Compiled only for a card without
// the 8-bit tensor-core tiles (`Kernels`), where these row-wise kernels are what several input
// rows have; whether a stack is faster than a row by itself is measured at load (`RowSharing`).
//
// The sums of a weight row are those of q4_stock_i8 and q6_stock_i8 in kernels.cu, term by
// term and in the same order: which kernel took a row does not change what it makes.

#include "i8_rows.cuh"

// The same for R weight rows at once: a group of `shared` warps takes rows r0 .. r0 + R - 1,
// and loads each input word once for all of them. A row past the end is read as the last row
// and not written. With R = 1 it is the layout of MATMUL_I8_PROLOGUE in kernels.cu.
#define MATMUL_I8_STACKED_PROLOGUE                               \
    __shared__ float parts[N * R * WARP];                        \
    const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP; \
    const int r0 = (block * (blockDim.x / WARP / shared) + warp / shared) * R; \
    const int within = (warp % shared) * WARP + lane;            \
    const bool live = r0 < rows;                                 \
    if (!live && shared == 1) return;                            \
    const int groups = cols / WARP;                              \
    if (n > N) n = N;                                            \
    float s[N][R];                                               \
    for (int t = 0; t < N; t++)                                  \
        for (int q = 0; q < R; q++) s[t][q] = 0.0f;

#define MATMUL_I8_STACKED_EPILOGUE                               \
    for (int t = 0; t < n; t++)                                  \
        for (int q = 0; q < R; q++) {                            \
            const float v = warp_sum(s[t][q]);                   \
            const size_t at = (size_t)t * rows + r0 + q;         \
            if (shared == 1) {                                   \
                if (lane == 0 && r0 + q < rows) y[at] = adding ? y[at] + v : v; \
            } else if (lane == 0) parts[(t * R + q) * WARP + warp] = v; \
        }                                                        \
    if (shared > 1) {                                            \
        __syncthreads();                                         \
        if (live && lane == 0 && warp % shared == 0)             \
            for (int t = 0; t < n; t++)                          \
                for (int q = 0; q < R && r0 + q < rows; q++) {   \
                    float v = 0.0f;                              \
                    for (int k = 0; k < shared; k++) v += parts[(t * R + q) * WARP + warp + k]; \
                    const size_t at = (size_t)t * rows + r0 + q; \
                    y[at] = adding ? y[at] + v : v;              \
                }                                                \
    }

// Compute q4_stock_i8 for R weight rows at once (R > 1). Load the input words and
// scales once for all R rows. With four and eight input rows on a GTX 1080 Ti, those
// loads took more time than the dot products. See the earlier performance notes
// (docs/performance.md at 7e43cb87, "Several input rows without the 8-bit tiles").
template <int N, int R>
__device__ __forceinline__ void q4_stacked_i8(const u8* w, const s8* xq, const float* xd, const float* xs,
                                              float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    MATMUL_I8_STACKED_PROLOGUE
    const int nb = cols / 256;
    const int c = within % 8, g = c / 2;
    const int xo = 64 * g + 16 * (c % 2);
    const unsigned M = 0x0F0F0F0Fu;
    for (int ib = within / 8; live && ib < nb; ib += 4 * shared) {
        int lo[R][4], hi[R][4];
        float ds1[R], ds2[R], om1[R], om2[R];
        #pragma unroll
        for (int q = 0; q < R; q++) {
            const u8* b = w + ((size_t)min(r0 + q, rows - 1) * nb + ib) * 144;
            const uint4 v = *reinterpret_cast<const uint4*>(b + 16 + 16 * c);
            const float d = h2f(b), dmin = h2f(b + 2);
            float s1, m1, s2, m2;
            scale_min_k4(b + 4, 2 * g, s1, m1);
            scale_min_k4(b + 4, 2 * g + 1, s2, m2);
            ds1[q] = d * s1; ds2[q] = d * s2; om1[q] = dmin * m1; om2[q] = dmin * m2;
            lo[q][0] = (int)(v.x & M); lo[q][1] = (int)(v.y & M); lo[q][2] = (int)(v.z & M); lo[q][3] = (int)(v.w & M);
            hi[q][0] = (int)((v.x >> 4) & M); hi[q][1] = (int)((v.y >> 4) & M); hi[q][2] = (int)((v.z >> 4) & M); hi[q][3] = (int)((v.w >> 4) & M);
        }
        const int G = 8 * ib + 2 * g;
        #pragma unroll
        for (int t = 0; t < n; t++) {
            const s8* xqt = xq + (size_t)t * cols + 256 * ib + xo;
            const int4 xa = *reinterpret_cast<const int4*>(xqt);
            const int4 xb = *reinterpret_cast<const int4*>(xqt + 32);
            const float* dx = xd + (size_t)t * groups + G;
            const float dx0 = dx[0], dx1 = dx[1];
            float sx0 = 0.0f, sx1 = 0.0f;
            if (c % 2 == 0) { const float* sx = xs + (size_t)t * groups + G; sx0 = sx[0]; sx1 = sx[1]; }
            #pragma unroll
            for (int q = 0; q < R; q++) {
                const int ia = dot4_i8(lo[q][3], xa.w, dot4_i8(lo[q][2], xa.z, dot4_i8(lo[q][1], xa.y, dot4_i8(lo[q][0], xa.x, 0))));
                const int jb = dot4_i8(hi[q][3], xb.w, dot4_i8(hi[q][2], xb.z, dot4_i8(hi[q][1], xb.y, dot4_i8(hi[q][0], xb.x, 0))));
                float acc = ds1[q] * (float)ia * dx0 + ds2[q] * (float)jb * dx1;
                if (c % 2 == 0) acc -= om1[q] * sx0 + om2[q] * sx1;
                s[t][q] += acc;
            }
        }
    }
    MATMUL_I8_STACKED_EPILOGUE
}

// Stacked Q6 keeps the offset correction in the dot product. Centering the bytes
// saves instructions here too, but took the same time on compute capability 6.1.
template <int N, int R>
__device__ __forceinline__ void q6_stacked_i8(const u8* w, const s8* xq, const float* xd, const float* xs,
                                              float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    MATMUL_I8_STACKED_PROLOGUE
    const int nb = cols / 256;
    const int half = (within / 8) % 2;
    const int k = within % 8;
    const int is = k / 4;
    const int ones = 0x01010101;
    for (int ib = within / 16; live && ib < nb; ib += 2 * shared) {
        int wv[R][4];
        float f[R][4];
        #pragma unroll
        for (int q = 0; q < R; q++) {
            const u8* b = w + ((size_t)min(r0 + q, rows - 1) * nb + ib) * 210;
            const float d = h2f(b + 208);
            const s8* sc = reinterpret_cast<const s8*>(b + 192 + 8 * half) + is;
            const unsigned qa = load32(b + 64 * half + 4 * k);
            const unsigned qb = load32(b + 64 * half + 4 * k + 32);
            const unsigned qh = load32(b + 128 + 32 * half + 4 * k);
            wv[q][0] = (int)((qa & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
            wv[q][1] = (int)((qb & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2));
            wv[q][2] = (int)(((qa >> 4) & 0x0F0F0F0Fu) | (qh & 0x30303030u));
            wv[q][3] = (int)(((qb >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2));
            f[q][0] = d * (float)sc[0]; f[q][1] = d * (float)sc[2]; f[q][2] = d * (float)sc[4]; f[q][3] = d * (float)sc[6];
        }
        const int xo = 256 * ib + 128 * half + 4 * k;
        const int G = 8 * ib + 4 * half;
        #pragma unroll
        for (int t = 0; t < n; t++) {
            const int* xw = reinterpret_cast<const int*>(xq + (size_t)t * cols + xo);
            const int x0 = xw[0], x1 = xw[8], x2 = xw[16], x3 = xw[24];
            const float* dx = xd + (size_t)t * groups + G;
            const float d0 = dx[0], d1 = dx[1], d2 = dx[2], d3 = dx[3];
            #pragma unroll
            for (int q = 0; q < R; q++) {
                const int a0 = dot4_i8(wv[q][0], x0, 0) - 32 * dot4_i8(ones, x0, 0);
                const int a1 = dot4_i8(wv[q][1], x1, 0) - 32 * dot4_i8(ones, x1, 0);
                const int a2 = dot4_i8(wv[q][2], x2, 0) - 32 * dot4_i8(ones, x2, 0);
                const int a3 = dot4_i8(wv[q][3], x3, 0) - 32 * dot4_i8(ones, x3, 0);
                s[t][q] += f[q][0] * (float)a0 * d0 + f[q][1] * (float)a1 * d1 + f[q][2] * (float)a2 * d2 + f[q][3] * (float)a3 * d3;
            }
        }
    }
    MATMUL_I8_STACKED_EPILOGUE
}

// A lane's terms of R rows, as nib_i8_terms (kernels.cu) does for one.
template<int NIB, bool CAREFUL, int N, int R>
__device__ __forceinline__ bool nib_stacked_terms(float (&s)[N][R], const u8* w, const s8* xq, const float* xd,
                                                  int r0, int rows, int cols, int groups, int n, int within, int shared, bool live) {
    const bool aligned2 = (NIB == 39) || (((size_t)w & 1) == 0);
    float most = 0.0f, least = __int_as_float(0x7f800000); // as in nib_i8_terms
    for (int ib = within; live && ib < groups; ib += WARP * shared) {
        unsigned pk[R][4];
        float scale[R];
        #pragma unroll
        for (int q = 0; q < R; ++q) {
            const u8* b = w + ((size_t)min(r0 + q, rows - 1) * groups + ib) * nib_size<NIB>();
            const bool safe = (ib > 0 || (((size_t)b & 3) == 0)) && (ib + 1 < groups);
            nib_load_block<NIB>(b, aligned2, safe, scale[q], pk[q]);
        }
        #pragma unroll
        for (int t = 0; t < N; ++t) {
            if (t >= n) break;
            const s8* xp = xq + (size_t)t * cols + ib * 32;
            const int4 xa = *reinterpret_cast<const int4*>(xp);
            const int4 xb = *reinterpret_cast<const int4*>(xp + 16);
            const float d = xd[(size_t)t * groups + ib];
            #pragma unroll
            for (int q = 0; q < R; ++q) {
                int dot = dot4_i8((int)nib_word_packed<NIB>(pk[q][0], 0), xa.x, 0);
                dot = dot4_i8((int)nib_word_packed<NIB>(pk[q][1], 0), xa.y, dot);
                dot = dot4_i8((int)nib_word_packed<NIB>(pk[q][2], 0), xa.z, dot);
                dot = dot4_i8((int)nib_word_packed<NIB>(pk[q][3], 0), xa.w, dot);
                dot = dot4_i8((int)nib_word_packed<NIB>(pk[q][0], 4), xb.x, dot);
                dot = dot4_i8((int)nib_word_packed<NIB>(pk[q][1], 4), xb.y, dot);
                dot = dot4_i8((int)nib_word_packed<NIB>(pk[q][2], 4), xb.z, dot);
                dot = dot4_i8((int)nib_word_packed<NIB>(pk[q][3], 4), xb.w, dot);
                if constexpr (NIB == 39) {
                    const float combined = scale[q] * d;
                    if (CAREFUL && mx_scales_at_limits(combined, d))
                        s[t][q] = (float)fma((double)scale[q] * d, (double)dot, (double)s[t][q]);
                    else s[t][q] = fmaf(combined, (float)dot, s[t][q]);
                    if (!CAREFUL) {
                        const float ac = fabsf(combined);
                        most = fmaxf(most, ac);
                        least = fminf(least, d == 0.0f ? 1.0f : ac);
                    }
                } else s[t][q] += scale[q] * (float)dot * d;
            }
        }
    }
    return isinf(most) || least <= 0x1p-126f;
}

template<int NIB, int N, int R>
__device__ __forceinline__ void nib_stacked_i8(const u8* w, const s8* xq, const float* xd, const float*,
                                               float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    MATMUL_I8_STACKED_PROLOGUE
    if (nib_stacked_terms<NIB, false>(s, w, xq, xd, r0, rows, cols, groups, n, within, shared, live)) {
        for (int t = 0; t < N; t++)
            for (int q = 0; q < R; q++) s[t][q] = 0.0f;
        nib_stacked_terms<NIB, true>(s, w, xq, xd, r0, rows, cols, groups, n, within, shared, live);
    }
    MATMUL_I8_STACKED_EPILOGUE
}

template<int N, int R>
__device__ __forceinline__ void mxfp4_stacked_i8(const u8* w, const s8* xq, const float* xd, const float* xs,
                                                  float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    nib_stacked_i8<39, N, R>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
}

template<int N, int R>
__device__ __forceinline__ void q4_0_stacked_i8(const u8* w, const s8* xq, const float* xd, const float* xs,
                                                 float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    nib_stacked_i8<2, N, R>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
}

// The stacked bodies, R weight rows at once, for two to eight input rows: matmul_NAME_rR_nN.
#define I8_STACKED(NAME, R_)                                                                      \
    template <int N> __device__ __forceinline__ void NAME##_r##R_(const u8* w, const s8* xq, const float* xd, \
            const float* xs, float* y, int rows, int cols, int n, bool adding, int shared, int block) {  \
        NAME<N, R_>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);                             \
    }
#define I8_STACKED_ENTRY_POINTS(NAME, R_)                                         \
    I8_STACKED(NAME, R_)                                                             \
    I8_FOR_ROWS(NAME##_r##R_, 2) I8_FOR_ROWS(NAME##_r##R_, 3) I8_FOR_ROWS(NAME##_r##R_, 4) \
    I8_FOR_ROWS(NAME##_r##R_, 5) I8_FOR_ROWS(NAME##_r##R_, 6) I8_FOR_ROWS(NAME##_r##R_, 7) \
    I8_FOR_ROWS(NAME##_r##R_, 8)

I8_STACKED_ENTRY_POINTS(q4_stacked_i8, 2)
I8_STACKED_ENTRY_POINTS(q4_stacked_i8, 4)
I8_STACKED_ENTRY_POINTS(q6_stacked_i8, 2)
I8_STACKED_ENTRY_POINTS(q6_stacked_i8, 4)

I8_STACKED_ENTRY_POINTS(mxfp4_stacked_i8, 2)
I8_STACKED_ENTRY_POINTS(mxfp4_stacked_i8, 4)

I8_STACKED_ENTRY_POINTS(q4_0_stacked_i8, 2)
I8_STACKED_ENTRY_POINTS(q4_0_stacked_i8, 4)
