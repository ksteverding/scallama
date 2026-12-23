#include "mxfp4.cuh"
#ifdef CODEBOOK
#include "iq.cuh"
#endif
// Products of quantized weights with a batch of 8-bit inputs, on the tensor cores.
//
//   y[n x rows] = x[n x cols] * w^T
//
// with w in a stored format (Q4_K, Q6_K, Q8_0, Q2_0) and x as `quantize_i8` in kernels.cu leaves it: int8
// values in groups of 32, each group with a scale (xd) and its scaled sum (xs). The products
// are those of the row-wise integer kernels there, summed in another order.
//
// The weights are multiplied as the small integers they are stored as, with the 8-bit matrix
// instruction of the tensor cores (`mma`, in these shapes from compute capability 8.0 on, which is why these
// kernels are a module of their own). Nothing is decoded to float16, so a batch costs no more
// than its arithmetic and one reading of the weights per tile of input rows. That makes
// this the route for batches too large for the row-wise kernels and too small to repay
// decoding every matrix for cuBLAS.
//
// A block takes TILE_ROWS weight rows and 32 * CG input rows, and walks the columns 64 at a
// time: it copies its weights for those columns into shared memory, unpacked to one byte each,
// and its inputs beside them, and then every warp multiplies what it owns: 32 weight rows by
// 32 input rows, as two tiles of 16 rows by four tiles of 8 inputs. A tile's sums stay in
// registers until the block has seen all columns.
//
//   grid = (ceil(rows / TILE_ROWS), ceil(n / (32 CG))), block = 32 * 4 * CG threads or more
//
// Threads beyond those take part in the copying only. With the smallest tile that pays: its
// four warps would each wait for several loads in a row, which is what a step then costs.
//
// One `mma` covers the columns that share a scale in the format (32 in Q4_K, 16 in Q6_K), and
// its integer sums are scaled into the float sums right after it.

#define TILE_ROWS 128
#define ROW_GROUPS (TILE_ROWS / 32)

#include "few_q4.cuh"
#include "few_q6.cuh"

// Loads the operands of an mma from shared memory, in its layout: register k of lane l gets
// bytes 4t .. 4t+3 of row g of the k-th matrix of 8 rows by 16 bytes, and lane i says where
// row i % 8 of matrix i / 8 is.
__device__ __forceinline__ void load_4(int* r, const int* row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "l"(row));
}
__device__ __forceinline__ void load_2(int* r, const int* row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "l"(row));
}
__device__ __forceinline__ void load_1(int* r, const int* row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.b16 {%0}, [%1];" : "=r"(r[0]) : "l"(row));
}

__device__ __forceinline__ unsigned byte_of(const uint4& v, int i) {
    const unsigned w = i < 4 ? v.x : i < 8 ? v.y : i < 12 ? v.z : v.w;
    return (w >> (8 * (i & 3))) & 0xffu;
}

// 16 bytes from an address that is only 2-byte aligned, out of the two aligned words around
// them. The buffer has to be readable up to the end of the second word (only loaded when misaligned).
__device__ __forceinline__ uint4 load_16(const u8* p) {
    const size_t at = (size_t)p;
    const uint4* q = reinterpret_cast<const uint4*>(at & ~(size_t)15);
    const unsigned m = (unsigned)(at & 15u);
    const uint4 lo = q[0];
    if (m == 0) return lo;
    const uint4 hi = q[1];
    const unsigned ws = m >> 2, bs = (m & 3u) * 8u;
    const unsigned a0 = (ws == 0) ? lo.x : (ws == 1) ? lo.y : (ws == 2) ? lo.z : lo.w;
    const unsigned a1 = (ws == 0) ? lo.y : (ws == 1) ? lo.z : (ws == 2) ? lo.w : hi.x;
    const unsigned a2 = (ws == 0) ? lo.z : (ws == 1) ? lo.w : (ws == 2) ? hi.x : hi.y;
    const unsigned a3 = (ws == 0) ? lo.w : (ws == 1) ? hi.x : (ws == 2) ? hi.y : hi.z;
    const unsigned a4 = (ws == 0) ? hi.x : (ws == 1) ? hi.y : (ws == 2) ? hi.z : hi.w;
    return make_uint4(__funnelshift_r(a0, a1, bs), __funnelshift_r(a1, a2, bs),
                      __funnelshift_r(a2, a3, bs), __funnelshift_r(a3, a4, bs));
}

__device__ __forceinline__ unsigned load32_any(const u8* p) {
    const size_t at = (size_t)p;
    const unsigned sh = (unsigned)(at & 3u) * 8u;
    const unsigned* a = reinterpret_cast<const unsigned*>(at & ~(size_t)3);
    const unsigned u0 = a[0];
    return sh ? __funnelshift_r(u0, a[1], sh) : u0;
}

__device__ __forceinline__ uint2 q4_0_levels(unsigned codes) {
    const unsigned lo = codes & 0x0f0f0f0fu;
    const unsigned hi = (codes >> 4) & 0x0f0f0f0fu;
    return make_uint2((lo + 0x78787878u) ^ 0x80808080u, (hi + 0x78787878u) ^ 0x80808080u);
}

template <int NF> __device__ __forceinline__ uint2 tile_levels(unsigned codes) {
    if constexpr (NF == 39) return mx_levels(codes);
    else if constexpr (NF == 2) return q4_0_levels(codes);
    else return uneven_levels(codes);
}

// Half of group `i` of 32 weights of a matrix in a four-bit format as the bytes of an MMA
// operand. The sixteen bytes of codes are read in aligned words (load_16) and looked up four
// levels at a time: byte by byte, the tile kernels took three times as long for MXFP4 as for
// Q4_0 (a probe, 9 December 2026). A half is the low or the high nibbles of all of them, in
// NVFP4 (NF 40) both nibbles of eight.
template <int NF> __device__ __forceinline__ uint4 tile_half_group(const u8* w, size_t i, int half) {
    if constexpr (NF == 40) return nvfp4_levels(nvfp4_codes(w, i) + 2 * half);
#ifdef CODEBOOK
    else if constexpr (HAS_BOOK(NF)) return iq_half_group<NF>(iq_codes<NF>(iq_block<NF>(w, i), (int)(i & 7)), half);
#endif
    else {
        const uint4 codes = load_16(nib_codes<NF>(w, i));
        const uint2 a = tile_levels<NF>(codes.x), b = tile_levels<NF>(codes.y), c = tile_levels<NF>(codes.z), d = tile_levels<NF>(codes.w);
        return half ? make_uint4(a.y, b.y, c.y, d.y) : make_uint4(a.x, b.x, c.x, d.x);
    }
}
// The scale of a half of that group: of the whole group but in NVFP4.
template <int NF> __device__ __forceinline__ float tile_scale(const u8* w, size_t i, int half) {
    if constexpr (NF == 40) {
        const float2 both = nvfp4_scales(w, i, nvfp4_factor(w));
        return half ? both.y : both.x;
    }
#ifdef CODEBOOK
    else if constexpr (HAS_BOOK(NF)) {
        const u8* b = iq_block<NF>(w, i);
        const float2 both = iq_scales<NF>(b, iq_codes<NF>(b, (int)(i & 7)));
        return half ? both.y : both.x;
    }
#endif
    else return nib_group_scale<NF>(w, i);
}

// The entry points of IQ4_NL, IQ4_XS and NVFP4 (UNEVEN) and those of the codebook formats
// (CODEBOOK) are compiled only for a model with such weights (`Kernels.added`).

// What every kernel here knows about its place.
#define TILE_PROLOGUE(X, Y)                                                            \
    const int TN = 32 * CG;                                                            \
    const int tid = threadIdx.x, B = blockDim.x, lane = tid & 31, warp = tid >> 5;     \
    const int g = lane >> 2, t = lane & 3;                                             \
    const int r0 = (X) * TILE_ROWS, t0 = (Y) * TN;                                     \
    const int groups = cols / 32, steps = cols / 64;                                   \
    const int rg = warp / CG, cg = warp % CG;                                          \
    const bool active = warp < ROW_GROUPS * CG && r0 + 32 * rg < rows && t0 + 32 * cg < n; \
    float acc[2][4][4];                                                                \
    for (int h = 0; h < 2; h++)                                                        \
        for (int q = 0; q < 4; q++)                                                    \
            for (int i = 0; i < 4; i++) acc[h][q][i] = 0.0f;

#define TILE_EPILOGUE                                                                  \
    if (active)                                                                        \
        for (int h = 0; h < 2; h++)                                                    \
            for (int q = 0; q < 4; q++)                                                \
                for (int i = 0; i < 4; i++) {                                          \
                    const int r = r0 + 32 * rg + 16 * h + g + 8 * (i / 2);             \
                    const int x = t0 + 32 * cg + 8 * q + 2 * t + (i % 2);              \
                    if (r < rows && x < n) y[(size_t)x * rows + r] = acc[h][q][i];     \
                }

// block_q4_K (144 bytes, 256 weights): half d; half dmin; u8 scales[12]; u8 qs[128]. A weight
// is d * sc * q - dmin * m with q of 4 bits and (sc, m) of its sub-block of 32. The bytes of
// 64 columns hold two sub-blocks, one in the low and one in the high nibbles.
//
// Shared memory, per step of 64 columns unless noted:
//   wq   [TILE_ROWS][64]          the weights as bytes
//   xt   [TN][64]                 the inputs
//   rsc  [TILE_ROWS / 2][8]       per pair of rows (r, r + 8) of a tile and sub-block of the
//                                 256 columns: {d sc, dmin m} of r, then of r + 8
//   xsc  [TN / 2][2]              per pair of inputs (x, x + 1) and group: {xd, xs} of x, of x + 1
template <int CG, bool Q5 = false>
__device__ __forceinline__ void gemm_q4_k(uint4* wq, uint4* xt, float4* rsc, float4* xsc, const u8* w, const s8* xq,
                                          const float* xd, const float* xs, float* y, int rows, int cols, int n, int tileX, int tileY) {
    TILE_PROLOGUE(tileX, tileY)
    const int nb = cols / 256;
    constexpr int BLK = Q5 ? 176 : 144, QOFF = Q5 ? 48 : 16;
    const unsigned M = 0x0F0F0F0Fu, H = 0x01010101u;
    for (int it = 0; it < steps; it++) {
        const int ib = it / 4, qd = it % 4;
        // Every thread takes its share of what the step needs: weight bytes, inputs, input
        // scales and, at the start of a block of 256 columns, the scales of the weights.
        const int weights = 2 * TILE_ROWS, inputs = weights + 4 * TN, scales = inputs + TN;
        const int tasks = scales + (qd == 0 ? TILE_ROWS : 0);
        for (int task = tid; task < tasks; task += B) {
            if (task < weights) {
                const int row = task / 2, hc = task % 2;
                if (r0 + row < rows) {
                    const u8* blk = w + ((size_t)(r0 + row) * nb + ib) * BLK;
                    const uint4 v = *reinterpret_cast<const uint4*>(blk + QOFF + 32 * qd + 16 * hc);
                    if constexpr (Q5) {
                        const uint4 qh = *reinterpret_cast<const uint4*>(blk + 16 + 16 * hc);
                        const int sh = 2 * qd;
                        wq[row * 4 + hc] = make_uint4((v.x & M) | (((qh.x >> sh) & H) << 4), (v.y & M) | (((qh.y >> sh) & H) << 4),
                                                      (v.z & M) | (((qh.z >> sh) & H) << 4), (v.w & M) | (((qh.w >> sh) & H) << 4));
                        wq[row * 4 + 2 + hc] = make_uint4(((v.x >> 4) & M) | (((qh.x >> (sh + 1)) & H) << 4), ((v.y >> 4) & M) | (((qh.y >> (sh + 1)) & H) << 4),
                                                          ((v.z >> 4) & M) | (((qh.z >> (sh + 1)) & H) << 4), ((v.w >> 4) & M) | (((qh.w >> (sh + 1)) & H) << 4));
                    } else {
                        wq[row * 4 + hc] = make_uint4(v.x & M, v.y & M, v.z & M, v.w & M);
                        wq[row * 4 + 2 + hc] = make_uint4((v.x >> 4) & M, (v.y >> 4) & M, (v.z >> 4) & M, (v.w >> 4) & M);
                    }
                }
            } else if (task < inputs) {
                const int k = task - weights, i = t0 + k / 4;
                if (i < n) xt[k] = *reinterpret_cast<const uint4*>(xq + (size_t)i * cols + 64 * it + 16 * (k % 4));
            } else if (task < scales) {
                const int i = task - inputs;
                if (t0 + i < n) {
                    const float2 d2 = *reinterpret_cast<const float2*>(xd + (size_t)(t0 + i) * groups + 2 * it);
                    const float2 s2 = *reinterpret_cast<const float2*>(xs + (size_t)(t0 + i) * groups + 2 * it);
                    float* out = reinterpret_cast<float*>(xsc) + (i / 2) * 8 + 2 * (i % 2);
                    out[0] = d2.x;
                    out[1] = s2.x;
                    out[4] = d2.y;
                    out[5] = s2.y;
                }
            } else {
                const int row = task - scales;
                if (r0 + row < rows) {
                    const uint4 v = *reinterpret_cast<const uint4*>(w + ((size_t)(r0 + row) * nb + ib) * BLK);
                    const float d = __half2float(__ushort_as_half((unsigned short)(v.x & 0xffffu)));
                    const float dmin = __half2float(__ushort_as_half((unsigned short)(v.x >> 16)));
                    float* out = reinterpret_cast<float*>(rsc) + ((row / 16) * 8 + row % 8) * 32 + 2 * ((row % 16) / 8);
                    for (int j = 0; j < 8; j++) {
                        // scales[12] start at byte 4: six bits each, the upper two of the last four packed
                        const unsigned sc = j < 4 ? byte_of(v, 4 + j) & 63u : (byte_of(v, 8 + j) & 0xFu) | ((byte_of(v, j) >> 6) << 4);
                        const unsigned mn = j < 4 ? byte_of(v, 8 + j) & 63u : (byte_of(v, 8 + j) >> 4) | ((byte_of(v, 4 + j) >> 6) << 4);
                        out[4 * j] = d * (float)sc;
                        out[4 * j + 1] = dmin * (float)mn;
                    }
                }
            }
        }
        __syncthreads();

        if (active) {
            const int* wi = reinterpret_cast<const int*>(wq);
            const int* xi = reinterpret_cast<const int*>(xt);
            for (int s = 0; s < 2; s++) {
                int a[2][4];
                float4 rv[2];
                for (int h = 0; h < 2; h++) {
                    load_4(a[h], wi + (32 * rg + 16 * h + lane % 8 + 8 * ((lane / 8) % 2)) * 16 + s * 8 + 4 * (lane / 16));
                    rv[h] = rsc[(8 * (2 * rg + h) + g) * 8 + 2 * qd + s];
                }
                for (int q = 0; q < 4; q++) {
                    int b[2];
                    load_2(b, xi + (32 * cg + 8 * q + lane % 8) * 16 + s * 8 + 4 * ((lane / 8) % 2));
                    const float4 cv = xsc[(16 * cg + 4 * q + t) * 2 + s];
                    for (int h = 0; h < 2; h++) {
                        int c[4] = {0, 0, 0, 0};
                        mma_k32(c, a[h], b);
                        acc[h][q][0] += rv[h].x * cv.x * (float)c[0] - rv[h].y * cv.y;
                        acc[h][q][1] += rv[h].x * cv.z * (float)c[1] - rv[h].y * cv.w;
                        acc[h][q][2] += rv[h].z * cv.x * (float)c[2] - rv[h].w * cv.y;
                        acc[h][q][3] += rv[h].z * cv.z * (float)c[3] - rv[h].w * cv.w;
                    }
                }
            }
        }
        __syncthreads();
    }
    TILE_EPILOGUE
}

// block_q6_K (210 bytes, 256 weights): u8 ql[128]; u8 qh[64]; s8 scales[16]; half d. A weight
// is d * sc * (q - 32) with q of 6 bits and sc of its sub-block of 16. In each half of 128
// weights, position l = 0 .. 31 yields the weights l, l + 32, l + 64, l + 96 from the nibbles
// of ql[l] and ql[l + 32] and the four bit pairs of qh[l]; so a step of 64 columns takes one
// nibble of 64 bytes of ql and two bit pairs of 32 bytes of qh. Blocks are not aligned.
//
// Shared memory as for Q4_K, except
//   wq   holds q - 32 as signed bytes
//   rsc  [TILE_ROWS / 2][16]      per pair of rows and sub-block: d sc of r, of r + 8
//   xsc  [TN / 2][2]              per pair of inputs and group: xd of x, of x + 1
template <int CG>
__device__ __forceinline__ void gemm_q6_k(uint4* wq, uint4* xt, float2* rsc, float2* xsc, const u8* w, const s8* xq,
                                          const float* xd, float* y, int rows, int cols, int n, int tileX, int tileY) {
    TILE_PROLOGUE(tileX, tileY)
    const int nb = cols / 256;
    for (int it = 0; it < steps; it++) {
        const int ib = it / 4, qd = it % 4, hf = qd / 2, u = qd % 2;
        const int weights = 4 * TILE_ROWS, inputs = weights + 4 * TN, scales = inputs + TN;
        const int tasks = scales + (qd == 0 ? TILE_ROWS : 0);
        for (int task = tid; task < tasks; task += B) {
            if (task < weights) {
                const int row = task / 4, c = task % 4;
                if (r0 + row < rows) {
                    const u8* b = w + ((size_t)(r0 + row) * nb + ib) * 210;
                    const uint4 ql = load_16(b + 64 * hf + 16 * c);
                    const uint4 qh = load_16(b + 128 + 32 * hf + 16 * (c % 2));
                    const unsigned lo[4] = {ql.x, ql.y, ql.z, ql.w}, hi[4] = {qh.x, qh.y, qh.z, qh.w};
                    unsigned o[4];
                    for (int i = 0; i < 4; i++) {
                        const unsigned q = ((lo[i] >> (4 * u)) & 0x0F0F0F0Fu) | (((hi[i] >> (4 * u + 2 * (c / 2))) & 0x03030303u) << 4);
                        // q - 32 in every byte: bit 5 flipped, then extended into bits 6 and 7
                        const unsigned f = q ^ 0x20202020u, sign = f & 0x20202020u;
                        o[i] = f | (sign << 1) | (sign << 2);
                    }
                    wq[task] = make_uint4(o[0], o[1], o[2], o[3]);
                }
            } else if (task < inputs) {
                const int k = task - weights, i = t0 + k / 4;
                if (i < n) xt[k] = *reinterpret_cast<const uint4*>(xq + (size_t)i * cols + 64 * it + 16 * (k % 4));
            } else if (task < scales) {
                const int i = task - inputs;
                if (t0 + i < n) {
                    const float2 d2 = *reinterpret_cast<const float2*>(xd + (size_t)(t0 + i) * groups + 2 * it);
                    float* out = reinterpret_cast<float*>(xsc) + (i / 2) * 4 + i % 2;
                    out[0] = d2.x;
                    out[2] = d2.y;
                }
            } else {
                const int row = task - scales;
                if (r0 + row < rows) {
                    const u8* b = w + ((size_t)(r0 + row) * nb + ib) * 210;
                    const uint4 v = load_16(b + 192);
                    const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
                    float* out = reinterpret_cast<float*>(rsc) + ((row / 16) * 8 + row % 8) * 32 + (row % 16) / 8;
                    for (int j = 0; j < 16; j++) out[2 * j] = d * (float)(s8)byte_of(v, j);
                }
            }
        }
        __syncthreads();

        if (active) {
            const int* wi = reinterpret_cast<const int*>(wq);
            const int* xi = reinterpret_cast<const int*>(xt);
            for (int j = 0; j < 4; j++) {
                int a[2][2];
                float2 rv[2];
                for (int h = 0; h < 2; h++) {
                    load_2(a[h], wi + (32 * rg + 16 * h + lane % 8 + 8 * ((lane / 8) % 2)) * 16 + j * 4);
                    rv[h] = rsc[(8 * (2 * rg + h) + g) * 16 + 4 * qd + j];
                }
                for (int q = 0; q < 4; q++) {
                    int b[1];
                    load_1(b, xi + (32 * cg + 8 * q + lane % 8) * 16 + j * 4);
                    const float2 cv = xsc[(16 * cg + 4 * q + t) * 2 + j / 2];
                    for (int h = 0; h < 2; h++) {
                        int c[4] = {0, 0, 0, 0};
                        mma_k16(c, a[h], b);
                        acc[h][q][0] += rv[h].x * cv.x * (float)c[0];
                        acc[h][q][1] += rv[h].x * cv.y * (float)c[1];
                        acc[h][q][2] += rv[h].y * cv.x * (float)c[2];
                        acc[h][q][3] += rv[h].y * cv.y * (float)c[3];
                    }
                }
            }
        }
        __syncthreads();
    }
    TILE_EPILOGUE
}

template <int NIB, bool FEW = false>
__device__ __forceinline__ float leveled_acc(float acc, float weight, float input, int dot) {
    if constexpr (NIB != 39) {
        if (FEW) return acc + weight * (float)dot * input;
        return acc + weight * input * (float)dot;
    }
    const float scale = weight * input;
    // At the FP32 range limits, rounding the scales first can lose a finite contribution, even a zero dot.
    if (isinf(scale) || (input != 0.0f && fabsf(scale) <= 0x1p-126f))
        return (float)fma((double)weight * input, (double)dot, (double)acc);
    return fmaf(scale, (float)dot, acc);
}

// leveled_acc for a pass that is not CAREFUL: MXFP4 scales at the FP32 range limits are only
// noted, and the block or warp then takes its loop again CAREFUL (mx_scales_at_limits).
template <bool B> struct Careful { static constexpr bool value = B; };
template <int NIB, bool CAREFUL, bool FEW = false>
__device__ __forceinline__ float leveled_term(float acc, float weight, float input, int dot, bool& limits) {
    if constexpr (NIB == 39 && !CAREFUL) {
        const float scale = weight * input;
        // A weight scale of zero (a row or block past the matrix) adds exactly nothing either way.
        limits |= weight != 0.0f && mx_scales_at_limits(scale, input);
        return fmaf(scale, (float)dot, acc);
    } else return leveled_acc<NIB, FEW>(acc, weight, input, dot);
}

// The tile kernels' MXFP4 pass that is not CAREFUL keeps the range of the nonzero weight and
// input scales it multiplies, not a test of every product (which took half of their time at
// 128 inputs, a probe on 9 December 2026). Where the product of the largest is finite and that
// of the smallest is above the FP32 range limits, no product of a weight scale and an input
// scale between them is at the limits (mx_scales_at_limits); else the block takes its loop
// again CAREFUL, as for a product at the limits. The range only ever asks for more of those.
struct ScaleRange {
    float wmost = 0.0f, wleast = __int_as_float(0x7f800000), xmost = 0.0f, xleast = __int_as_float(0x7f800000);
    __device__ __forceinline__ void weight(float v) {
        const float a = fabsf(v);
        wmost = fmaxf(wmost, a);
        wleast = fminf(wleast, a == 0.0f ? __int_as_float(0x7f800000) : a);
    }
    __device__ __forceinline__ void input(float v) {
        const float a = fabsf(v);
        xmost = fmaxf(xmost, a);
        xleast = fminf(xleast, a == 0.0f ? __int_as_float(0x7f800000) : a);
    }
    __device__ __forceinline__ bool at_limits() const { return isinf(wmost * xmost) || wleast * xleast <= 0x1p-126f; }
};

// leveled_term for the tile kernels: the pass that is not CAREFUL sums as leveled_term does and
// leaves the limits to the ScaleRange of its operands.
template <int NIB, bool CAREFUL>
__device__ __forceinline__ float tile_term(float acc, float weight, float input, int dot) {
    if constexpr (NIB == 39 && !CAREFUL) return fmaf(weight * input, (float)dot, acc);
    else return leveled_acc<NIB>(acc, weight, input, dot);
}

// block_q8_0 (34 bytes, 32 weights): half d; s8 qs[32]. A weight is d * q, so the bytes are
// multiplied as they are stored, and a step of 64 columns is two blocks. Blocks are not aligned.
//
// block_q2_0 (18 bytes, 64 weights): half d; u8 qs[16]. A weight is d * (q - 1) with q of two
// bits; a step of 64 columns is one block, whose weights are spread to a byte each (TWO_BITS).
//
// Shared memory as for Q4_K, except
//   rsc  [TILE_ROWS / 2][2]       per pair of rows and block of the step: d of r, of r + 8
//   xsc  [TN / 2][2]              per pair of inputs and group: xd of x, of x + 1
// NIB: 0 for the byte and two-bit formats, else the four-bit format (mxfp4.cuh): 39 MXFP4, 2 Q4_0,
// 20 IQ4_NL, 23 IQ4_XS and 40 NVFP4. NVFP4 has a scale for every sixteen columns: rsc then has
// two of them for a group (HALVES), and each half goes through an instruction of its own.
template <int CG, bool TWO_BITS, int NIB = 0>
__device__ __forceinline__ void gemm_leveled(uint4* wq, uint4* xt, float2* rsc, float2* xsc, const u8* w, const s8* xq,
                                          const float* xd, float* y, int rows, int cols, int n, int tileX, int tileY) {
    const bool MX = NIB != 0;
    constexpr int NF = NIB == 0 ? 39 : NIB, HALVES = SCALE_HALVES(NIB);
    TILE_PROLOGUE(tileX, tileY)
    auto pass = [&](auto careful) {
    constexpr bool CAREFUL = decltype(careful)::value;
    [[maybe_unused]] ScaleRange range;
    for (int it = 0; it < (TWO_BITS ? steps : (groups + 1) / 2); it++) {
        const int weights = 4 * TILE_ROWS, inputs = weights + 4 * TN, scales = inputs + TN;
        const int tasks = scales + 2 * HALVES * TILE_ROWS;
        for (int task = tid; task < tasks; task += B) {
            if (task < weights) {
                const int row = task / 4, c = task % 4;
                if (r0 + row < rows) {
                    if (MX) {
                        const int group = 2 * it + c / 2;
                        wq[task] = group < groups ? tile_half_group<NF>(w, (size_t)(r0 + row) * groups + group, c % 2) : make_uint4(0,0,0,0);
                    } else if (TWO_BITS) {
                        const unsigned v = load32(w + ((size_t)(r0 + row) * steps + it) * 18 + 2 + 4 * c);
                        wq[task] = make_uint4(q2_bytes(v & 0xffu), q2_bytes((v >> 8) & 0xffu), q2_bytes((v >> 16) & 0xffu), q2_bytes(v >> 24));
                    } else {
                        const int group = 2 * it + c / 2;
                        wq[task] = group < groups ? load_16(w + ((size_t)(r0 + row) * groups + group) * 34 + 2 + 16 * (c % 2)) : make_uint4(0, 0, 0, 0);
                    }
                }
            } else if (task < inputs) {
                const int k = task - weights, i = t0 + k / 4;
                if (i < n && (TWO_BITS || 2 * it + (k % 4) / 2 < groups)) xt[k] = *reinterpret_cast<const uint4*>(xq + (size_t)i * cols + 64 * it + 16 * (k % 4));
                else if (!TWO_BITS) xt[k] = make_uint4(0, 0, 0, 0);
            } else if (task < scales) {
                const int i = task - inputs;
                if (t0 + i < n) {
                    const float* ds = xd + (size_t)(t0 + i) * groups + 2 * it;
                    const float2 d2 = TWO_BITS ? *reinterpret_cast<const float2*>(ds) : make_float2(ds[0], 2 * it + 1 < groups ? ds[1] : 0.0f);
                    float* out = reinterpret_cast<float*>(xsc) + (i / 2) * 4 + i % 2;
                    out[0] = d2.x;
                    out[2] = d2.y;
                } else if (MX) {
                    // Inputs past n are not stored; their scales are zero so that no stale ones
                    // make the block sum again (leveled_term).
                    float* out = reinterpret_cast<float*>(xsc) + (i / 2) * 4 + i % 2;
                    out[0] = 0.0f;
                    out[2] = 0.0f;
                }
            } else {
                const int row = (task - scales) / (2 * HALVES), at = (task - scales) % (2 * HALVES), s = at / HALVES;
                float* to = reinterpret_cast<float*>(rsc) + ((row / 16) * 8 + row % 8) * 4 * HALVES + 2 * at + (row % 16) / 8;
                if (r0 + row < rows) {
                    *to = MX
                        ? (2 * it + s < groups ? tile_scale<NF>(w, (size_t)(r0 + row) * groups + 2 * it + s, at % HALVES) : 0.0f)
                        : TWO_BITS ? __half2float(*reinterpret_cast<const __half*>(w + ((size_t)(r0 + row) * steps + it) * 18))
                        : (2 * it + s < groups ? __half2float(*reinterpret_cast<const __half*>(w + ((size_t)(r0 + row) * groups + 2 * it + s) * 34)) : 0.0f);
                } else if (MX) *to = 0.0f;
            }
        }
        __syncthreads();

        if (active) {
            const int* wi = reinterpret_cast<const int*>(wq);
            const int* xi = reinterpret_cast<const int*>(xt);
            for (int s = 0; s < 2; s++) {
                int a[2][4];
                float2 rv[2];
                [[maybe_unused]] float2 second[2];
                for (int h = 0; h < 2; h++) {
                    load_4(a[h], wi + (32 * rg + 16 * h + lane % 8 + 8 * ((lane / 8) % 2)) * 16 + s * 8 + 4 * (lane / 16));
                    rv[h] = rsc[((8 * (2 * rg + h) + g) * 2 + s) * HALVES];
                    if constexpr (HALVES == 2) second[h] = rsc[((8 * (2 * rg + h) + g) * 2 + s) * 2 + 1];
                    if constexpr (NIB == 39 && !CAREFUL) { range.weight(rv[h].x); range.weight(rv[h].y); }
                }
                for (int q = 0; q < 4; q++) {
                    int b[2];
                    load_2(b, xi + (32 * cg + 8 * q + lane % 8) * 16 + s * 8 + 4 * ((lane / 8) % 2));
                    const float2 cv = xsc[(16 * cg + 4 * q + t) * 2 + s];
                    if constexpr (NIB == 39 && !CAREFUL) { range.input(cv.x); range.input(cv.y); }
                    for (int h = 0; h < 2; h++) {
                        int c[4] = {0, 0, 0, 0};
                        if constexpr (HALVES == 2) {
                            int e[4] = {0, 0, 0, 0};
                            mma_k16(c, a[h], b);
                            mma_k16(e, a[h] + 2, b + 1);
                            split_terms(acc[h][q], rv[h].x, second[h].x, rv[h].y, second[h].y, cv.x, cv.y, c, e);
                            continue;
                        }
                        mma_k32(c, a[h], b);
                        acc[h][q][0] = tile_term<NIB, CAREFUL>(acc[h][q][0], rv[h].x, cv.x, c[0]);
                        acc[h][q][1] = tile_term<NIB, CAREFUL>(acc[h][q][1], rv[h].x, cv.y, c[1]);
                        acc[h][q][2] = tile_term<NIB, CAREFUL>(acc[h][q][2], rv[h].y, cv.x, c[2]);
                        acc[h][q][3] = tile_term<NIB, CAREFUL>(acc[h][q][3], rv[h].y, cv.y, c[3]);
                    }
                }
            }
        }
        __syncthreads();
    }
    return NIB == 39 && !CAREFUL && range.at_limits();
    };
    [[maybe_unused]] const bool limits = pass(Careful<false>{});
    if constexpr (NIB == 39) {
        // The block shares its tiles, so it takes the loop again as a whole.
        if (__syncthreads_or(limits)) {
            for (auto& rows : acc) for (auto& four : rows) for (float& v : four) v = 0.0f;
            pass(Careful<true>{});
        }
    }
    TILE_EPILOGUE
}

// One entry point for each number of input rows a block takes (32 CG); keep in step with
// Kernels.TileInputs. All take the arguments of the row-wise integer kernels.
#define GEMM_FOR(CG)                                                                                   \
    extern "C" __global__ void gemm_q4_k_i8_c##CG(const u8* w, const s8* xq, const float* xd,          \
                                                  const float* xs, float* y, int rows, int cols, int n) { \
        __shared__ uint4 wq[TILE_ROWS * 4];                                                            \
        __shared__ uint4 xt[32 * CG * 4];                                                              \
        __shared__ float4 rsc[TILE_ROWS / 2 * 8];                                                      \
        __shared__ float4 xsc[32 * CG];                                                                \
        gemm_q4_k<CG, false>(wq, xt, rsc, xsc, w, xq, xd, xs, y,                                       \
                              rows, cols, n, blockIdx.x, blockIdx.y);                                  \
    }                                                                                                  \
    extern "C" __global__ void gemm_q5_k_i8_c##CG(const u8* w, const s8* xq, const float* xd,          \
                                                  const float* xs, float* y, int rows, int cols, int n) { \
        __shared__ uint4 wq[TILE_ROWS * 4];                                                            \
        __shared__ uint4 xt[32 * CG * 4];                                                              \
        __shared__ float4 rsc[TILE_ROWS / 2 * 8];                                                      \
        __shared__ float4 xsc[32 * CG];                                                                \
        gemm_q4_k<CG, true>(wq, xt, rsc, xsc, w, xq, xd, xs, y,                                        \
                              rows, cols, n, blockIdx.x, blockIdx.y);                                  \
    }                                                                                                  \
    extern "C" __global__ void gemm_q6_k_i8_c##CG(const u8* w, const s8* xq, const float* xd,          \
                                                  const float* xs, float* y, int rows, int cols, int n) { \
        __shared__ uint4 wq[TILE_ROWS * 4];                                                            \
        __shared__ uint4 xt[32 * CG * 4];                                                              \
        __shared__ float2 rsc[TILE_ROWS / 2 * 16];                                                     \
        __shared__ float2 xsc[32 * CG];                                                                \
        gemm_q6_k<CG>(wq, xt, rsc, xsc, w, xq, xd, y, rows, cols, n, blockIdx.x, blockIdx.y);          \
    }

// The formats of gemm_leveled: HALVES scales for every 32 columns.
#define GEMM_LEVELED_FOR(NAME, TWO_BITS, NIB, HALVES, CG)                                              \
    extern "C" __global__ void gemm_##NAME##_i8_c##CG(const u8* w, const s8* xq, const float* xd,      \
                                                  const float* xs, float* y, int rows, int cols, int n) { \
        __shared__ uint4 wq[TILE_ROWS * 4];                                                            \
        __shared__ uint4 xt[32 * CG * 4];                                                              \
        __shared__ float2 rsc[TILE_ROWS / 2 * 2 * HALVES];                                             \
        __shared__ float2 xsc[32 * CG];                                                                \
        gemm_leveled<CG, TWO_BITS, NIB>(wq, xt, rsc, xsc, w, xq, xd, y,                                \
                                        rows, cols, n, blockIdx.x, blockIdx.y);                        \
    }
#define GEMM_LEVELED(NAME, TWO_BITS, NIB, HALVES) GEMM_LEVELED_FOR(NAME, TWO_BITS, NIB, HALVES, 1) GEMM_LEVELED_FOR(NAME, TWO_BITS, NIB, HALVES, 2)

GEMM_FOR(1) GEMM_FOR(2)
GEMM_LEVELED(q8_0, false, 0, 1)
GEMM_LEVELED(q2_0, true, 0, 1)
GEMM_LEVELED(mxfp4, false, 39, 1)
GEMM_LEVELED(q4_0, false, 2, 1)
#ifdef UNEVEN
GEMM_LEVELED(iq4_nl, false, 20, 1)
GEMM_LEVELED(iq4_xs, false, 23, 1)
GEMM_LEVELED(nvfp4, false, 40, 2)
#endif
#ifdef CODEBOOK
GEMM_LEVELED(iq2_xxs, false, 16, 1)
GEMM_LEVELED(iq2_xs, false, 17, 2)
GEMM_LEVELED(iq3_xxs, false, 18, 1)
GEMM_LEVELED(iq3_s, false, 21, 1)
GEMM_LEVELED(iq2_s, false, 22, 2)
GEMM_LEVELED(iq1_m, false, 29, 2)
#endif

// ---------------------------------------------------------------------------------------------
// The same formats in larger tiles: a second way to the same sums, for matrices with enough
// rows to fill the device with such tiles. Which of the two a matrix gets is measured at load.
//
// A block takes TILE_ROWS weight rows and J = 32 NJ inputs, with eight warps, and walks the
// columns 128 at a time (half a block of the formats). What a step needs is copied to shared
// memory; every warp then multiplies 64 weight rows (four tiles of 16) by every fourth group
// of 8 inputs, and keeps its sums in registers until the block has seen all columns.
//
//   grid = (ceil(rows / TILE_ROWS), ceil(n / J)), block = 256 threads
//
// Three things make this worth a kernel of its own next to the ones above:
//
//   The copies of a step are read from device memory a step ahead, into registers, while the
//   tensor cores work on the step before, and written to shared memory after it.
//
//   The inputs lie in device memory as a block needs them (`to_tiles`), so that copying them
//   is a run over consecutive addresses.
//
//   A row in shared memory is longer than the banks of shared memory are many by a number
//   of words that is 4 or 12 more than a multiple of 32: the eight rows that one load of
//   the instruction's operands takes four words each of then fall on all 32 banks, and so do
//   the scales of eight rows. (With rows of 16 words, which is what the bytes take, four
//   loads met on every bank.)
//
// Shared memory, per step:
//   wt  [TILE_ROWS][WS] words  the weights as bytes (32 words), eight words of scales by
//                              the format, four words unused
//   xin [J][XR] words          the inputs' bytes (32 words), four words unused
//       [4][J / 2][4] floats   per group of 32 columns and pair of inputs {xd, xd, xs, xs}
// and the inputs lie in device memory the same way, tile after tile and step after step.
#define WS 44
#define XR 36
#define TILE_WORDS(J) (44 * (J))

// Lays quantized inputs out for the tiles of J inputs: one thread per word.
//   grid = ceil(ceil(n / J) * (cols / 128) * TILE_WORDS(J) / 256), block = 256
extern "C" __global__ void to_tiles(const s8* xq, const float* xd, const float* xs, unsigned* out, int cols, int n, int J) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int steps = (cols + 127) / 128, groups = cols / 32, tiles = (n + J - 1) / J, words = TILE_WORDS(J);
    if (idx >= (size_t)tiles * steps * words) return;
    const int word = (int)(idx % words), at = (int)(idx / words), step = at % steps, tile = at / steps;
    unsigned v = 0;
    if (word < J * XR) {
        const int wd = word % XR, i = tile * J + word / XR;
        if (wd < 32 && i < n && 128 * step + 4 * wd < cols) v = *reinterpret_cast<const unsigned*>(xq + (size_t)i * cols + 128 * step + 4 * wd);
    } else {
        const int k = word - J * XR, g = k / (2 * J), pair = (k % (2 * J)) / 4, f = k % 4, i = tile * J + 2 * pair + (f & 1);
        if (i < n && 4 * step + g < groups) {
            const float fv = (f < 2 ? xd : xs)[(size_t)i * groups + 4 * step + g];
            v = __float_as_uint(f < 2 ? bounded_i8_scale(fv) : fv);
        }
    }
    out[idx] = v;
}

// What every one of these kernels knows about its place, and the pieces of inputs a thread
// carries from device memory to shared memory.
#define TILES_PROLOGUE                                                                           \
    const int J = 32 * NJ;                                                                       \
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;                               \
    const int g = lane >> 2, t = lane & 3;                                                       \
    const int r0 = blockIdx.x * TILE_ROWS, t0 = blockIdx.y * J;                                  \
    [[maybe_unused]] const int nb = cols / 256, steps = (cols + 127) / 128;                      \
    const int rg = warp >> 2, cp = warp & 3;                                                     \
    const int* xt = reinterpret_cast<const int*>(xin);                                           \
    const float* xp = reinterpret_cast<const float*>(xin) + J * XR;                              \
    const uint4 none = make_uint4(0, 0, 0, 0);                                                   \
    const int pieces = TILE_WORDS(J) / 4, NI = (pieces + 255) / 256;                             \
    const uint4* src = tiles + (size_t)blockIdx.y * steps * pieces;                              \
    /* The groups of 32 inputs the block's tile really has: the last tile of a batch may   */    \
    /* have fewer than NJ, and a kernel compiled SHORT then neither copies nor multiplies  */    \
    /* what is not there. It is a kernel of its own because the test costs 2% where        */    \
    /* nothing is left out (and a tenth in the smaller tiles, which have no such form).    */    \
    const int nj = SHORT ? min(NJ, (n - t0 + 31) / 32) : NJ;                                     \
    bool wanted[NI];                                                                             \
    for (int k = 0; k < NI; k++) {                                                               \
        const int piece = tid + 256 * k, scale = piece - J * XR / 4;                             \
        wanted[k] = piece < pieces && (scale < 0 ? piece / (XR / 4) : 2 * (scale % (J / 2))) < 32 * nj; \
    }                                                                                            \
    uint4 hi[NI];                                                                                \
    float acc[NJ][4][4];                                                                         \
    for (int jg = 0; jg < NJ; jg++)                                                              \
        for (int h = 0; h < 4; h++)                                                              \
            for (int i = 0; i < 4; i++) acc[jg][h][i] = 0.0f;

#define TILES_FETCH_INPUTS(STEP)                                                                 \
    for (int k = 0; k < NI; k++)                                                                 \
        if (wanted[k]) hi[k] = src[(size_t)(STEP) * pieces + tid + 256 * k];

#define TILES_DEPOSIT_INPUTS                                                                     \
    for (int k = 0; k < NI; k++)                                                                 \
        if (wanted[k]) xin[tid + 256 * k] = hi[k];

// Sum i of tile h and input group jg is of weight row 64 rg + 16 h + g + 8 (i / 2) and input
// 32 jg + 8 cp + 2 t + i % 2.
#define TILES_EPILOGUE                                                                           \
    for (int jg = 0; jg < NJ; jg++)                                                              \
        for (int h = 0; h < 4; h++)                                                              \
            for (int i = 0; i < 4; i++) {                                                        \
                const int r = r0 + 64 * rg + 16 * h + g + 8 * (i >> 1);                          \
                const int x = t0 + 32 * jg + 8 * cp + 2 * t + (i & 1);                           \
                if (r < rows && x < n) y[(size_t)x * rows + r] = acc[jg][h][i];                  \
            }

// Q4_K and Q5_K: a thread fetches two pieces of 16 bytes of packed weights (of rows 64 apart) and,
// half of the threads at every other step, the head of a block of a row (plus 16 high-bit bytes
// for Q5_K). The scales of a row in shared memory are {d sc, dmin m} of the step's four sub-blocks.
template <int NJ, bool SHORT, bool Q5 = false>
__device__ __forceinline__ void tiled_q4_k(int* __restrict__ wt, uint4* __restrict__ xin, const u8* __restrict__ w,
                                           const uint4* __restrict__ tiles, float* __restrict__ y, int rows, int cols, int n) {
    TILES_PROLOGUE
    constexpr int BLK = Q5 ? 176 : 144, QOFF = Q5 ? 48 : 16;
    const unsigned M = 0x0F0F0F0Fu, H = 0x01010101u;
    const int wrow = tid >> 2, wp = tid & 3;
    const bool has0 = r0 + wrow < rows, has1 = r0 + wrow + 64 < rows, heads = tid < TILE_ROWS && r0 + tid < rows;
    const u8* wa = w + (size_t)(r0 + wrow) * nb * BLK + QOFF + 16 * wp;
    const u8* wb = wa + (size_t)64 * nb * BLK;
    [[maybe_unused]] const u8* qa = w + (size_t)(r0 + wrow) * nb * BLK + 16 + 16 * (wp & 1);
    [[maybe_unused]] const u8* qb = qa + (size_t)64 * nb * BLK;
    const u8* hd = w + (size_t)(r0 + tid) * nb * BLK;
    uint4 hw0 = none, hw1 = none, hh = none;
    [[maybe_unused]] uint4 hq0 = none, hq1 = none;
    #define Q4_K_FETCH(STEP)                                                                     \
        {                                                                                        \
            const int ib = (STEP) >> 1, hf = (STEP) & 1;                                         \
            const int off = ib * BLK + hf * 64;                                                  \
            if (has0) hw0 = *reinterpret_cast<const uint4*>(wa + off);                           \
            if (has1) hw1 = *reinterpret_cast<const uint4*>(wb + off);                           \
            if constexpr (Q5) {                                                                  \
                if (hf == 0) {                                                                   \
                    if (has0) hq0 = *reinterpret_cast<const uint4*>(qa + ib * BLK);              \
                    if (has1) hq1 = *reinterpret_cast<const uint4*>(qb + ib * BLK);              \
                }                                                                                \
            }                                                                                    \
            if (heads && hf == 0) hh = *reinterpret_cast<const uint4*>(hd + ib * BLK);           \
            TILES_FETCH_INPUTS(STEP)                                                             \
        }
    Q4_K_FETCH(0)

    for (int step = 0; step < steps; step++) {
        // The bytes of 64 columns hold two sub-blocks: one in the low, one in the high nibbles.
        uint4* to = reinterpret_cast<uint4*>(wt + wrow * WS + 16 * (wp >> 1) + 4 * (wp & 1));
        if constexpr (Q5) {
            const int sh = 4 * (step & 1) + 2 * (wp >> 1);
            to[0] = make_uint4((hw0.x & M) | (((hq0.x >> sh) & H) << 4), (hw0.y & M) | (((hq0.y >> sh) & H) << 4),
                               (hw0.z & M) | (((hq0.z >> sh) & H) << 4), (hw0.w & M) | (((hq0.w >> sh) & H) << 4));
            to[2] = make_uint4(((hw0.x >> 4) & M) | (((hq0.x >> (sh + 1)) & H) << 4), ((hw0.y >> 4) & M) | (((hq0.y >> (sh + 1)) & H) << 4),
                               ((hw0.z >> 4) & M) | (((hq0.z >> (sh + 1)) & H) << 4), ((hw0.w >> 4) & M) | (((hq0.w >> (sh + 1)) & H) << 4));
            to = reinterpret_cast<uint4*>(wt + (wrow + 64) * WS + 16 * (wp >> 1) + 4 * (wp & 1));
            to[0] = make_uint4((hw1.x & M) | (((hq1.x >> sh) & H) << 4), (hw1.y & M) | (((hq1.y >> sh) & H) << 4),
                               (hw1.z & M) | (((hq1.z >> sh) & H) << 4), (hw1.w & M) | (((hq1.w >> sh) & H) << 4));
            to[2] = make_uint4(((hw1.x >> 4) & M) | (((hq1.x >> (sh + 1)) & H) << 4), ((hw1.y >> 4) & M) | (((hq1.y >> (sh + 1)) & H) << 4),
                               ((hw1.z >> 4) & M) | (((hq1.z >> (sh + 1)) & H) << 4), ((hw1.w >> 4) & M) | (((hq1.w >> (sh + 1)) & H) << 4));
        } else {
            to[0] = make_uint4(hw0.x & M, hw0.y & M, hw0.z & M, hw0.w & M);
            to[2] = make_uint4((hw0.x >> 4) & M, (hw0.y >> 4) & M, (hw0.z >> 4) & M, (hw0.w >> 4) & M);
            to = reinterpret_cast<uint4*>(wt + (wrow + 64) * WS + 16 * (wp >> 1) + 4 * (wp & 1));
            to[0] = make_uint4(hw1.x & M, hw1.y & M, hw1.z & M, hw1.w & M);
            to[2] = make_uint4((hw1.x >> 4) & M, (hw1.y >> 4) & M, (hw1.z >> 4) & M, (hw1.w >> 4) & M);
        }
        if (tid < TILE_ROWS) {
            const float d = __half2float(__ushort_as_half((unsigned short)(hh.x & 0xffffu)));
            const float dmin = __half2float(__ushort_as_half((unsigned short)(hh.x >> 16)));
            float* out = reinterpret_cast<float*>(wt + tid * WS + 32);
            for (int s = 0; s < 4; s++) {
                // scales[12] start at byte 4: six bits each, the upper two of the last four packed
                const int j = 4 * (step & 1) + s;
                const unsigned sc = j < 4 ? byte_of(hh, 4 + j) & 63u : (byte_of(hh, 8 + j) & 0xFu) | ((byte_of(hh, j) >> 6) << 4);
                const unsigned mn = j < 4 ? byte_of(hh, 8 + j) & 63u : (byte_of(hh, 8 + j) >> 4) | ((byte_of(hh, 4 + j) >> 6) << 4);
                out[2 * s] = d * (float)sc;
                out[2 * s + 1] = dmin * (float)mn;
            }
        }
        TILES_DEPOSIT_INPUTS
        __syncthreads();
        if (step + 1 < steps) Q4_K_FETCH(step + 1)

        for (int s = 0; s < 4; s++) {
            int a[4][4];
            float2 ra[4][2];
            for (int h = 0; h < 4; h++) {
                const int row = 64 * rg + 16 * h;
                load_4(a[h], wt + (row + (lane & 7) + 8 * ((lane >> 3) & 1)) * WS + 8 * s + 4 * (lane >> 4));
                ra[h][0] = *reinterpret_cast<const float2*>(wt + (row + g) * WS + 32 + 2 * s);
                ra[h][1] = *reinterpret_cast<const float2*>(wt + (row + g + 8) * WS + 32 + 2 * s);
            }
            for (int jg = 0; jg < NJ; jg++) {
                if (SHORT && jg >= nj) break;
                const int j0 = 32 * jg + 8 * cp;
                int b[2];
                load_2(b, xt + (j0 + (lane & 7)) * XR + 8 * s + 4 * ((lane >> 3) & 1));
                const float4 x = *reinterpret_cast<const float4*>(xp + (s * (J / 2) + (j0 >> 1) + t) * 4);
                for (int h = 0; h < 4; h++) {
                    int c[4] = {0, 0, 0, 0};
                    mma_k32(c, a[h], b);
                    acc[jg][h][0] = fmaf(ra[h][0].x * x.x, (float)c[0], fmaf(-ra[h][0].y, x.z, acc[jg][h][0]));
                    acc[jg][h][1] = fmaf(ra[h][0].x * x.y, (float)c[1], fmaf(-ra[h][0].y, x.w, acc[jg][h][1]));
                    acc[jg][h][2] = fmaf(ra[h][1].x * x.x, (float)c[2], fmaf(-ra[h][1].y, x.z, acc[jg][h][2]));
                    acc[jg][h][3] = fmaf(ra[h][1].x * x.y, (float)c[3], fmaf(-ra[h][1].y, x.w, acc[jg][h][3]));
                }
            }
        }
        __syncthreads();
    }
    TILES_EPILOGUE
}

// Q6_K: a thread fetches, of one row, 16 bytes of each half of the low bits and 16 bytes of
// the high bits, which make 64 weights; half of the threads, at every other step, the
// scales and d of a block of a row. A sub-block is 16 columns, so a group of 32 inputs takes
// two instructions of 16 columns deep where Q4_K has one of 32; the scales of a row in
// shared memory are d sc of the step's eight sub-blocks. Blocks are not aligned.
template <int NJ, bool SHORT>
__device__ __forceinline__ void tiled_q6_k(int* __restrict__ wt, uint4* __restrict__ xin, const u8* __restrict__ w,
                                           const uint4* __restrict__ tiles, float* __restrict__ y, int rows, int cols, int n) {
    TILES_PROLOGUE
    const int wrow = tid >> 1, wc = tid & 1;
    const bool has = r0 + wrow < rows, heads = tid < TILE_ROWS && r0 + tid < rows;
    const u8* wa = w + (size_t)(r0 + wrow) * nb * 210 + 16 * wc;
    const u8* hd = w + (size_t)(r0 + tid) * nb * 210;
    uint4 lo0 = none, lo1 = none, high = none, hh = none;
    float hdv = 0.0f;
    #define Q6_K_FETCH(STEP)                                                                     \
        {                                                                                        \
            const int ib = (STEP) >> 1, hf = (STEP) & 1;                                         \
            if (has) {                                                                           \
                lo0 = load_16(wa + ib * 210 + 64 * hf);                                          \
                lo1 = load_16(wa + ib * 210 + 64 * hf + 32);                                     \
                high = load_16(wa + ib * 210 + 128 + 32 * hf);                                   \
            }                                                                                    \
            if (heads && hf == 0) {                                                              \
                hh = load_16(hd + ib * 210 + 192);                                               \
                hdv = __half2float(*reinterpret_cast<const __half*>(hd + ib * 210 + 208));       \
            }                                                                                    \
            TILES_FETCH_INPUTS(STEP)                                                             \
        }
    Q6_K_FETCH(0)

    for (int step = 0; step < steps; step++) {
        // Weights l, l + 32, l + 64, l + 96 of a half block: the low and the high nibbles of
        // the two halves of its low bits, each with a pair of the high bits.
        const unsigned l0[4] = {lo0.x, lo0.y, lo0.z, lo0.w}, l1[4] = {lo1.x, lo1.y, lo1.z, lo1.w}, hb[4] = {high.x, high.y, high.z, high.w};
        for (int m = 0; m < 4; m++) {
            unsigned o[4];
            for (int i = 0; i < 4; i++) {
                const unsigned q = ((((m & 1) ? l1[i] : l0[i]) >> (4 * (m >> 1))) & 0x0F0F0F0Fu) | (((hb[i] >> (2 * m)) & 0x03030303u) << 4);
                // q - 32 in every byte: 224 added to each (q is below 64, so nothing carries
                // into the next byte), as 96 and the top bit
                o[i] = (q + 0x60606060u) ^ 0x80808080u;
            }
            *reinterpret_cast<uint4*>(wt + wrow * WS + 8 * m + 4 * wc) = make_uint4(o[0], o[1], o[2], o[3]);
        }
        if (tid < TILE_ROWS) {
            float* out = reinterpret_cast<float*>(wt + tid * WS + 32);
            for (int s = 0; s < 8; s++) out[s] = hdv * (float)(s8)byte_of(hh, 8 * (step & 1) + s);
        }
        TILES_DEPOSIT_INPUTS
        __syncthreads();
        if (step + 1 < steps) Q6_K_FETCH(step + 1)

        // A group of 32 columns is two sub-blocks: its operands are loaded as Q4_K's are, and
        // each half of them goes through an instruction of its own.
        for (int q = 0; q < 4; q++) {
            int a[4][4];
            float2 ra[4][2];
            for (int h = 0; h < 4; h++) {
                const int row = 64 * rg + 16 * h;
                load_4(a[h], wt + (row + (lane & 7) + 8 * ((lane >> 3) & 1)) * WS + 8 * q + 4 * (lane >> 4));
                ra[h][0] = *reinterpret_cast<const float2*>(wt + (row + g) * WS + 32 + 2 * q);
                ra[h][1] = *reinterpret_cast<const float2*>(wt + (row + g + 8) * WS + 32 + 2 * q);
            }
            for (int jg = 0; jg < NJ; jg++) {
                if (SHORT && jg >= nj) break;
                const int j0 = 32 * jg + 8 * cp;
                int b[2];
                load_2(b, xt + (j0 + (lane & 7)) * XR + 8 * q + 4 * ((lane >> 3) & 1));
                const float2 x = *reinterpret_cast<const float2*>(xp + (q * (J / 2) + (j0 >> 1) + t) * 4);
                for (int h = 0; h < 4; h++) {
                    int c[4] = {0, 0, 0, 0}, e[4] = {0, 0, 0, 0};
                    mma_k16(c, a[h], b);
                    mma_k16(e, a[h] + 2, b + 1);
                    acc[jg][h][0] = fmaf(x.x, fmaf(ra[h][0].x, (float)c[0], ra[h][0].y * (float)e[0]), acc[jg][h][0]);
                    acc[jg][h][1] = fmaf(x.y, fmaf(ra[h][0].x, (float)c[1], ra[h][0].y * (float)e[1]), acc[jg][h][1]);
                    acc[jg][h][2] = fmaf(x.x, fmaf(ra[h][1].x, (float)c[2], ra[h][1].y * (float)e[2]), acc[jg][h][2]);
                    acc[jg][h][3] = fmaf(x.y, fmaf(ra[h][1].x, (float)c[3], ra[h][1].y * (float)e[3]), acc[jg][h][3]);
                }
            }
        }
        __syncthreads();
    }
    TILES_EPILOGUE
}

// Q8_0 and Q2_0: weights with one scale d for a block of 32 or 64 columns and no offset. Of
// Q8_0 a thread fetches four pieces of 16 bytes, of rows 32 apart, which are the bytes that
// are multiplied; of Q2_0 one piece of 16 bytes, which holds 64 weights of two bits and is
// spread to a byte each. Half of the threads also fetch the d of the step's blocks of a row,
// and the scales of a row in shared memory are d for each group of 32 columns. Blocks are not
// aligned.
template <int NJ, bool TWO_BITS, bool SHORT, int NIB = 0>
__device__ __forceinline__ void tiled_leveled(int* __restrict__ wt, uint4* __restrict__ xin, const u8* __restrict__ w,
                                              const uint4* __restrict__ tiles, float* __restrict__ y, int rows, int cols, int n) {
    const bool MX = NIB != 0;
    constexpr int NF = NIB == 0 ? 39 : NIB, HALVES = SCALE_HALVES(NIB);
    TILES_PROLOGUE
    const int NW = TWO_BITS ? 1 : 4, ND = TWO_BITS ? 2 : 4 * HALVES, size = TWO_BITS ? 18 : 34;
    const int perRow = cols / (TWO_BITS ? 64 : 32);
    const int wrow = TWO_BITS ? tid >> 1 : tid >> 3, wp = TWO_BITS ? tid & 1 : tid & 7;
    const bool heads = tid < TILE_ROWS && r0 + tid < rows;
    uint4 hw[NW];
    float hd[ND];
    for (int k = 0; k < NW; k++) hw[k] = none;
    for (int b = 0; b < ND; b++) hd[b] = 0.0f;
    #define LEVELED_FETCH(STEP)                                                                  \
        {                                                                                        \
            for (int k = 0; k < NW; k++) {                                                       \
                const int row = r0 + wrow + 32 * k;                                              \
                if (row < rows)                                                                  \
                    hw[k] = MX ? (4 * (STEP) + wp / 2 < perRow ? tile_half_group<NF>(w, (size_t)row * perRow + 4 * (STEP) + wp / 2, wp % 2) : none) \
                                     : TWO_BITS ? (2 * (STEP) + wp < perRow ? load_16(w + ((size_t)row * perRow + 2 * (STEP) + wp) * 18 + 2) : none) \
                                     : (4 * (STEP) + (wp >> 1) < perRow ? load_16(w + ((size_t)row * perRow + 4 * (STEP) + (wp >> 1)) * 34 + 2 + 16 * (wp & 1)) : none); \
            }                                                                                    \
            if (heads)                                                                           \
                for (int b = 0; b < ND; b++)                                                     \
                    hd[b] = MX ? (4 * (STEP) + b / HALVES < perRow ? tile_scale<NF>(w, (size_t)(r0 + tid) * perRow + 4 * (STEP) + b / HALVES, b % HALVES) : 0.0f) \
                               : (ND * (STEP) + b < perRow ? __half2float(*reinterpret_cast<const __half*>(w + ((size_t)(r0 + tid) * perRow + ND * (STEP) + b) * size)) : 0.0f); \
            TILES_FETCH_INPUTS(STEP)                                                             \
        }
    auto pass = [&](auto careful) {
    constexpr bool CAREFUL = decltype(careful)::value;
    [[maybe_unused]] ScaleRange range;
    for (int k = 0; k < NW; k++) hw[k] = none;
    for (int b = 0; b < ND; b++) hd[b] = 0.0f;
    LEVELED_FETCH(0)

    for (int step = 0; step < steps; step++) {
        if (TWO_BITS) {
            const unsigned v[4] = {hw[0].x, hw[0].y, hw[0].z, hw[0].w};
            for (int c = 0; c < 4; c++)
                *reinterpret_cast<uint4*>(wt + wrow * WS + 16 * wp + 4 * c) =
                    make_uint4(q2_bytes(v[c] & 0xffu), q2_bytes((v[c] >> 8) & 0xffu), q2_bytes((v[c] >> 16) & 0xffu), q2_bytes(v[c] >> 24));
        } else {
            for (int k = 0; k < NW; k++) *reinterpret_cast<uint4*>(wt + (wrow + 32 * k) * WS + 8 * (wp >> 1) + 4 * (wp & 1)) = hw[k];
        }
        if (tid < TILE_ROWS) {
            float* out = reinterpret_cast<float*>(wt + tid * WS + 32);
            for (int s = 0; s < 4 * HALVES; s++) out[s] = hd[TWO_BITS ? s >> 1 : s];
        }
        TILES_DEPOSIT_INPUTS
        __syncthreads();
        if (step + 1 < steps) LEVELED_FETCH(step + 1)

        for (int s = 0; s < 4; s++) {
            int a[4][4];
            float ra[4][2];
            [[maybe_unused]] float second[4][2];
            for (int h = 0; h < 4; h++) {
                const int row = 64 * rg + 16 * h;
                load_4(a[h], wt + (row + (lane & 7) + 8 * ((lane >> 3) & 1)) * WS + 8 * s + 4 * (lane >> 4));
                ra[h][0] = reinterpret_cast<const float*>(wt)[(row + g) * WS + 32 + s * HALVES];
                ra[h][1] = reinterpret_cast<const float*>(wt)[(row + g + 8) * WS + 32 + s * HALVES];
                if constexpr (HALVES == 2) {
                    second[h][0] = reinterpret_cast<const float*>(wt)[(row + g) * WS + 32 + 2 * s + 1];
                    second[h][1] = reinterpret_cast<const float*>(wt)[(row + g + 8) * WS + 32 + 2 * s + 1];
                }
                if constexpr (NIB == 39 && !CAREFUL) { range.weight(ra[h][0]); range.weight(ra[h][1]); }
            }
            for (int jg = 0; jg < NJ; jg++) {
                if (SHORT && jg >= nj) break;
                const int j0 = 32 * jg + 8 * cp;
                int b[2];
                load_2(b, xt + (j0 + (lane & 7)) * XR + 8 * s + 4 * ((lane >> 3) & 1));
                const float2 x = *reinterpret_cast<const float2*>(xp + (s * (J / 2) + (j0 >> 1) + t) * 4);
                if constexpr (NIB == 39 && !CAREFUL) { range.input(x.x); range.input(x.y); }
                for (int h = 0; h < 4; h++) {
                    int c[4] = {0, 0, 0, 0};
                    if constexpr (HALVES == 2) {
                        int e[4] = {0, 0, 0, 0};
                        mma_k16(c, a[h], b);
                        mma_k16(e, a[h] + 2, b + 1);
                        split_terms(acc[jg][h], ra[h][0], second[h][0], ra[h][1], second[h][1], x.x, x.y, c, e);
                        continue;
                    }
                    mma_k32(c, a[h], b);
                    if constexpr (NIB == 39) {
                        acc[jg][h][0] = tile_term<NIB, CAREFUL>(acc[jg][h][0], ra[h][0], x.x, c[0]);
                        acc[jg][h][1] = tile_term<NIB, CAREFUL>(acc[jg][h][1], ra[h][0], x.y, c[1]);
                        acc[jg][h][2] = tile_term<NIB, CAREFUL>(acc[jg][h][2], ra[h][1], x.x, c[2]);
                        acc[jg][h][3] = tile_term<NIB, CAREFUL>(acc[jg][h][3], ra[h][1], x.y, c[3]);
                    } else {
                        acc[jg][h][0] = fmaf(ra[h][0] * x.x, (float)c[0], acc[jg][h][0]);
                        acc[jg][h][1] = fmaf(ra[h][0] * x.y, (float)c[1], acc[jg][h][1]);
                        acc[jg][h][2] = fmaf(ra[h][1] * x.x, (float)c[2], acc[jg][h][2]);
                        acc[jg][h][3] = fmaf(ra[h][1] * x.y, (float)c[3], acc[jg][h][3]);
                    }
                }
            }
        }
        __syncthreads();
    }
    return NIB == 39 && !CAREFUL && range.at_limits();
    };
    [[maybe_unused]] const bool limits = pass(Careful<false>{});
    if constexpr (NIB == 39) {
        // As in gemm_leveled: the block takes the loop again as a whole.
        if (__syncthreads_or(limits)) {
            for (auto& rows : acc) for (auto& four : rows) for (float& v : four) v = 0.0f;
            pass(Careful<true>{});
        }
    }
    TILES_EPILOGUE
}

// One entry point for each number of inputs a block takes (32 NJ), and one for tiles of the
// most inputs of which the last may be short; keep in step with Kernels.LaidInputs.
#define TILED_AS(SUFFIX, NJ, SHORT)                                                                    \
    extern "C" __global__ void tiled_q4_k_##SUFFIX(const u8* w, const uint4* tiles, float* y, int rows, int cols, int n) { \
        __shared__ int wt[TILE_ROWS * WS];                                                             \
        __shared__ uint4 xin[TILE_WORDS(32 * NJ) / 4];                                                 \
        tiled_q4_k<NJ, SHORT, false>(wt, xin, w, tiles, y, rows, cols, n);                             \
    }                                                                                                  \
    extern "C" __global__ void tiled_q5_k_##SUFFIX(const u8* w, const uint4* tiles, float* y, int rows, int cols, int n) { \
        __shared__ int wt[TILE_ROWS * WS];                                                             \
        __shared__ uint4 xin[TILE_WORDS(32 * NJ) / 4];                                                 \
        tiled_q4_k<NJ, SHORT, true>(wt, xin, w, tiles, y, rows, cols, n);                              \
    }                                                                                                  \
    extern "C" __global__ void tiled_q6_k_##SUFFIX(const u8* w, const uint4* tiles, float* y, int rows, int cols, int n) { \
        __shared__ int wt[TILE_ROWS * WS];                                                             \
        __shared__ uint4 xin[TILE_WORDS(32 * NJ) / 4];                                                 \
        tiled_q6_k<NJ, SHORT>(wt, xin, w, tiles, y, rows, cols, n);                                    \
    }

#define TILED_LEVELED_AS(NAME, TWO_BITS, NIB, SUFFIX, NJ, SHORT)                                       \
    extern "C" __global__ void tiled_##NAME##_##SUFFIX(const u8* w, const uint4* tiles, float* y, int rows, int cols, int n) { \
        __shared__ int wt[TILE_ROWS * WS];                                                             \
        __shared__ uint4 xin[TILE_WORDS(32 * NJ) / 4];                                                 \
        tiled_leveled<NJ, TWO_BITS, SHORT, NIB>(wt, xin, w, tiles, y, rows, cols, n);                  \
    }
#define TILED_LEVELED(NAME, TWO_BITS, NIB)                                                             \
    TILED_LEVELED_AS(NAME, TWO_BITS, NIB, j1, 1, false) TILED_LEVELED_AS(NAME, TWO_BITS, NIB, j2, 2, false) \
    TILED_LEVELED_AS(NAME, TWO_BITS, NIB, j3, 3, false) TILED_LEVELED_AS(NAME, TWO_BITS, NIB, j4, 4, false) \
    TILED_LEVELED_AS(NAME, TWO_BITS, NIB, short, 4, true)

TILED_AS(j1, 1, false) TILED_AS(j2, 2, false) TILED_AS(j3, 3, false) TILED_AS(j4, 4, false) TILED_AS(short, 4, true)
TILED_LEVELED(q8_0, false, 0)
TILED_LEVELED(q2_0, true, 0)
TILED_LEVELED(mxfp4, false, 39)
TILED_LEVELED(q4_0, false, 2)
#ifdef UNEVEN
TILED_LEVELED(iq4_nl, false, 20)
TILED_LEVELED(iq4_xs, false, 23)
TILED_LEVELED(nvfp4, false, 40)
#endif
#ifdef CODEBOOK
TILED_LEVELED(iq2_xxs, false, 16)
TILED_LEVELED(iq2_xs, false, 17)
TILED_LEVELED(iq3_xxs, false, 18)
TILED_LEVELED(iq3_s, false, 21)
TILED_LEVELED(iq2_s, false, 22)
TILED_LEVELED(iq1_m, false, 29)
#endif

// ---------------------------------------------------------------------------------------------
// Four-bit formats (MXFP4, Q4_0, IQ4_NL) in double-buffered cp.async tiles, without `to_tiles`.
//
// Each step covers 64 columns (two 32-weight blocks). Raw packed weight bytes and 8-bit inputs
// stream directly from global memory into shared memory with `cp.async` while the warps multiply
// the previous step, eliminating prefetch registers (`hi[]`, `hw[]`, `hd[]`) and local-memory
// spills from unaligned 16-byte loads. Threads cooperatively unpack the step's raw blocks into
// XOR-swizzled 64-byte rows (conflict-free for `ldmatrix` without padding), keeping static shared
// memory at 43 KB for 128 x 128 (two blocks per SM on sm_86+) and 14–22 KB for 64 x 32 / 64 x 64
// (four blocks per SM). An out-of-line careful fallback preserves MXFP4 FP32-limit semantics
// without adding register pressure to the fast path.
//
//   grid = (ceil(rows / BM), ceil(n / BN)), block = WM * WN * 32 threads
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void async_cg_16(unsigned smem, const void* src, bool pred) {
    const int bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void async_ca_8(unsigned smem, const void* src, bool pred) {
    const int bytes = pred ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(smem), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void async_ca_4(unsigned smem, const void* src, bool pred) {
    const int bytes = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(smem), "l"(src), "r"(bytes));
}
__device__ __forceinline__ unsigned smem_ld32(unsigned addr) {
    unsigned v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr));
    return v;
}
__device__ __forceinline__ float smem_half_at(unsigned p_smem) {
    unsigned b0, b1;
    asm volatile("ld.shared.u8 %0, [%1];" : "=r"(b0) : "r"(p_smem));
    asm volatile("ld.shared.u8 %0, [%1 + 1];" : "=r"(b1) : "r"(p_smem));
    return __half2float(__ushort_as_half((unsigned short)(b0 | (b1 << 8))));
}
__device__ __forceinline__ int async_swz64(int row, int chunk) {
    // Rows 0..7 map each 16-byte chunk across all 32 shared-memory banks with zero conflicts.
    return (row << 6) | ((chunk ^ ((row >> 1) & 3)) << 4);
}
template <int NIB>
__device__ __forceinline__ uint2 async_nib_levels(unsigned codes) {
    return tile_levels<NIB>(codes);
}

// Block-wide ScaleRange check run once after the K-loop: if the extreme nonzero scales across
// the whole block stay strictly inside FP32 limits, no multiplied pair can reach them.
__device__ __forceinline__ bool async_block_at_limits(const ScaleRange& r, float* scratch) {
    float wm = r.wmost, wl = r.wleast, xm = r.xmost, xl = r.xleast;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, o));
        wl = fminf(wl, __shfl_xor_sync(0xffffffffu, wl, o));
        xm = fmaxf(xm, __shfl_xor_sync(0xffffffffu, xm, o));
        xl = fminf(xl, __shfl_xor_sync(0xffffffffu, xl, o));
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
    if (lane == 0) {
        scratch[warp * 4 + 0] = wm;
        scratch[warp * 4 + 1] = wl;
        scratch[warp * 4 + 2] = xm;
        scratch[warp * 4 + 3] = xl;
    }
    __syncthreads();
    for (int w = 0; w < nwarps; ++w) {
        wm = fmaxf(wm, scratch[w * 4 + 0]);
        wl = fminf(wl, scratch[w * 4 + 1]);
        xm = fmaxf(xm, scratch[w * 4 + 2]);
        xl = fminf(xl, scratch[w * 4 + 3]);
    }
    return isinf(wm * xm) || (wl * xl <= 0x1p-126f);
}

// Out-of-line MXFP4 careful rerun: exact per-group K-order reduction with FP64 fallback at
// FP32 range limits. Kept noinline so its double temporaries never inflate fast-path registers.
template <int BM, int BN, int WM, int WN, int NIB>
__device__ __noinline__ void async_nib_careful(
    const u8* __restrict__ w, const s8* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ y, int rows, int cols, int n, int r0, int t0
) {
    constexpr int MH = (BM / WM) / 16, NQ = (BN / WN) / 8;
    constexpr int BLK = NIB == 39 ? 17 : 18, HEAD = NIB == 39 ? 1 : 2;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3, wr = warp / WN, wc = warp % WN;
    const int groups = cols / 32;
    float acc[MH][NQ][4];
    for (int h = 0; h < MH; ++h)
        for (int q = 0; q < NQ; ++q)
            for (int i = 0; i < 4; ++i) acc[h][q][i] = 0.0f;

    for (int grp = 0; grp < groups; ++grp) {
        for (int h = 0; h < MH; ++h) {
            const int gr0 = r0 + wr * (BM / WM) + 16 * h + g, gr1 = gr0 + 8;
            const u8* b0 = gr0 < rows ? w + ((size_t)gr0 * groups + grp) * BLK : nullptr;
            const u8* b1 = gr1 < rows ? w + ((size_t)gr1 * groups + grp) * BLK : nullptr;
            const float ra0 = b0 ? nib_scale<NIB>(b0) : 0.0f, ra1 = b1 ? nib_scale<NIB>(b1) : 0.0f;
            const int a[4] = {
                b0 ? (int)nib_word<NIB>(b0 + HEAD + 4 * t, 0) : 0,
                b1 ? (int)nib_word<NIB>(b1 + HEAD + 4 * t, 0) : 0,
                b0 ? (int)nib_word<NIB>(b0 + HEAD + 4 * t, 4) : 0,
                b1 ? (int)nib_word<NIB>(b1 + HEAD + 4 * t, 4) : 0
            };
            for (int q = 0; q < NQ; ++q) {
                const int j0 = t0 + wc * (BN / WN) + 8 * q, jg = j0 + g;
                int b[2] = {0, 0};
                if (jg < n) {
                    const int* xp = reinterpret_cast<const int*>(xq + (size_t)jg * cols + grp * 32) + t;
                    b[0] = xp[0];
                    b[1] = xp[4];
                }
                const int jx0 = j0 + 2 * t, jx1 = jx0 + 1;
                const float x0 = jx0 < n ? xd[(size_t)jx0 * groups + grp] : 0.0f;
                const float x1 = jx1 < n ? xd[(size_t)jx1 * groups + grp] : 0.0f;
                int c[4] = {0, 0, 0, 0};
                mma_k32(c, a, b);
                acc[h][q][0] = leveled_acc<NIB>(acc[h][q][0], ra0, x0, c[0]);
                acc[h][q][1] = leveled_acc<NIB>(acc[h][q][1], ra0, x1, c[1]);
                acc[h][q][2] = leveled_acc<NIB>(acc[h][q][2], ra1, x0, c[2]);
                acc[h][q][3] = leveled_acc<NIB>(acc[h][q][3], ra1, x1, c[3]);
            }
        }
    }
    for (int h = 0; h < MH; ++h)
        for (int q = 0; q < NQ; ++q)
            for (int i = 0; i < 4; ++i) {
                const int r = r0 + wr * (BM / WM) + 16 * h + g + 8 * (i >> 1);
                const int x = t0 + wc * (BN / WN) + 8 * q + 2 * t + (i & 1);
                if (r < rows && x < n) y[(size_t)x * rows + r] = acc[h][q][i];
            }
}

template <int BM, int BN, int SWIZZLE_M>
__device__ __forceinline__ int2 async_start(int rows, int n) {
    // 2D CTA swizzling groups strips of SWIZZLE_M row tiles across all input tiles for L2 reuse.
    const int num_m = (rows + BM - 1) / BM, num_n = (n + BN - 1) / BN;
    const int linear = blockIdx.y * num_m + blockIdx.x;
    const int group_blocks = SWIZZLE_M * num_n, group_id = linear / group_blocks;
    const int first_m = group_id * SWIZZLE_M, group_m = min(num_m - first_m, SWIZZLE_M);
    const int in_group = linear % group_blocks;
    return {(first_m + in_group % group_m) * BM, (in_group / group_m) * BN};
}

template <int BM, int BN, int WM, int WN, int NIB>
__device__ __forceinline__ void async_nib(
    const u8* __restrict__ w, const s8* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ y, int rows, int cols, int n, int2 start
) {
    constexpr int THREADS = WM * WN * 32;
    constexpr int MH = (BM / WM) / 16, NQ = (BN / WN) / 8;
    // The multiply below is written out for two tiles of 16 weight rows a warp.
    static_assert(MH == 2, "async_nib multiplies two 16-row tiles a warp");
    constexpr int BLK = NIB == 39 ? 17 : 18, HEAD = NIB == 39 ? 1 : 2;
    constexpr int W_ITERS = (BM * 4 + THREADS - 1) / THREADS;
    constexpr int X_ITERS = (BN * 4 + THREADS - 1) / THREADS;
    constexpr int D_ITERS = (BN * 2 + THREADS - 1) / THREADS;
    constexpr int U_ITERS = (BM * 2 + THREADS - 1) / THREADS;

    __shared__ alignas(16) u8 ws[2][BM * 64];
    __shared__ alignas(16) u8 xs[2][BN * 64];
    __shared__ alignas(16) u8 wt[BM * 64];
    __shared__ alignas(16) float xds[2][2 * BN];
    __shared__ alignas(16) float wsc[2 * BM];

    const int r0 = start.x, t0 = start.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3, wr = warp / WN, wc = warp % WN;
    const int groups = cols / 32, steps = (groups + 1) / 2;

    const unsigned ws0 = (unsigned)__cvta_generic_to_shared(ws[0]);
    const unsigned ws1 = (unsigned)__cvta_generic_to_shared(ws[1]);
    const unsigned xs0 = (unsigned)__cvta_generic_to_shared(xs[0]);
    const unsigned xs1 = (unsigned)__cvta_generic_to_shared(xs[1]);
    const unsigned xds0 = (unsigned)__cvta_generic_to_shared(xds[0]);
    const unsigned xds1 = (unsigned)__cvta_generic_to_shared(xds[1]);
    const unsigned wtb = (unsigned)__cvta_generic_to_shared(wt);
    // cp.async requires a 16-byte aligned source pointer even when src-size is 0.
    const void* w_dummy = reinterpret_cast<const void*>((size_t)w & ~(size_t)15);
    const void* x_dummy = reinterpret_cast<const void*>((size_t)xq & ~(size_t)15);

    [[maybe_unused]] ScaleRange range;

    auto issue_step = [&](int step, int stage) {
        const int g0 = 2 * step, ng = min(2, groups - g0), row_bytes = ng * BLK;
        const unsigned wsb = stage ? ws1 : ws0, xsb = stage ? xs1 : xs0, xdb = stage ? xds1 : xds0;
        #pragma unroll
        for (int k = 0; k < W_ITERS; ++k) {
            const int idx = tid + k * THREADS;
            if (idx < BM * 4) {
                const int r = idx >> 2, c = idx & 3, gr = r0 + r;
                const size_t p = (size_t)(w + ((size_t)(gr < rows ? gr : 0) * groups + g0) * BLK);
                const bool pred = gr < rows && c * 16 < (int)(p & 15) + row_bytes;
                async_cg_16(wsb + (r << 6) + (c << 4), pred ? reinterpret_cast<const void*>((p & ~(size_t)15) + c * 16) : w_dummy, pred);
            }
        }
        #pragma unroll
        for (int k = 0; k < X_ITERS; ++k) {
            const int idx = tid + k * THREADS;
            if (idx < BN * 4) {
                const int j = idx >> 2, c = idx & 3, gj = t0 + j;
                const bool pred = gj < n && c < ng * 2;
                async_cg_16(xsb + async_swz64(j, c), pred ? reinterpret_cast<const void*>(xq + (size_t)gj * cols + g0 * 32 + c * 16) : x_dummy, pred);
            }
        }
        #pragma unroll
        for (int k = 0; k < D_ITERS; ++k) {
            const int idx = tid + k * THREADS;
            if (idx < BN * 2) {
                const int j = idx >> 1, s = idx & 1, gj = t0 + j;
                const bool pred = gj < n && s < ng;
                async_ca_4(xdb + (s * BN + j) * 4, pred ? (xd + (size_t)gj * groups + g0 + s) : xd, pred);
            }
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[MH][NQ][4];
    #pragma unroll
    for (int h = 0; h < MH; ++h)
        #pragma unroll
        for (int q = 0; q < NQ; ++q)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[h][q][i] = 0.0f;

    if (steps > 0) {
        issue_step(0, 0);
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
    }

    for (int step = 0; step < steps; ++step) {
        const int stage = step & 1, g0 = 2 * step, ns = min(2, groups - g0);
        const unsigned wsb = stage ? ws1 : ws0;
        if (step + 1 < steps) issue_step(step + 1, stage ^ 1);

        #pragma unroll
        for (int k = 0; k < U_ITERS; ++k) {
            const int idx = tid + k * THREADS;
            if (idx < BM * 2) {
                const int r = idx >> 1, s = idx & 1, gr = r0 + r;
                if (gr < rows && s < ns) {
                    const int off = (int)(((size_t)(w + ((size_t)gr * groups + g0) * BLK)) & 15) + s * BLK;
                    const unsigned p_smem = wsb + (r << 6) + off;
                    const unsigned c_addr = p_smem + HEAD, aligned = c_addr & ~3u, sh = (c_addr & 3u) * 8u;
                    unsigned w0, w1, w2, w3, w4;
                    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(w0) : "r"(aligned));
                    asm volatile("ld.shared.u32 %0, [%1 + 4];" : "=r"(w1) : "r"(aligned));
                    asm volatile("ld.shared.u32 %0, [%1 + 8];" : "=r"(w2) : "r"(aligned));
                    asm volatile("ld.shared.u32 %0, [%1 + 12];" : "=r"(w3) : "r"(aligned));
                    asm volatile("ld.shared.u32 %0, [%1 + 16];" : "=r"(w4) : "r"(aligned));
                    const uint2 u0 = async_nib_levels<NIB>(__funnelshift_r(w0, w1, sh));
                    const uint2 u1 = async_nib_levels<NIB>(__funnelshift_r(w1, w2, sh));
                    const uint2 u2 = async_nib_levels<NIB>(__funnelshift_r(w2, w3, sh));
                    const uint2 u3 = async_nib_levels<NIB>(__funnelshift_r(w3, w4, sh));
                    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(wtb + async_swz64(r, s * 2)), "r"(u0.x), "r"(u1.x), "r"(u2.x), "r"(u3.x));
                    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(wtb + async_swz64(r, s * 2 + 1)), "r"(u0.y), "r"(u1.y), "r"(u2.y), "r"(u3.y));
                    float sc;
                    if constexpr (NIB == 39) {
                        unsigned e_byte;
                        asm volatile("ld.shared.u8 %0, [%1];" : "=r"(e_byte) : "r"(p_smem));
                        sc = mx_half_scale(e_byte);
                        range.weight(sc);
                    } else {
                        unsigned b0, b1;
                        asm volatile("ld.shared.u8 %0, [%1];" : "=r"(b0) : "r"(p_smem));
                        asm volatile("ld.shared.u8 %0, [%1 + 1];" : "=r"(b1) : "r"(p_smem));
                        sc = __half2float(__ushort_as_half((unsigned short)(b0 | (b1 << 8))));
                    }
                    wsc[s * BM + r] = sc;
                } else {
                    asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};" :: "r"(wtb + async_swz64(r, s * 2)));
                    asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};" :: "r"(wtb + async_swz64(r, s * 2 + 1)));
                    wsc[s * BM + r] = 0.0f;
                }
            }
        }
        if constexpr (NIB == 39) {
            #pragma unroll
            for (int k = 0; k < D_ITERS; ++k) {
                const int idx = tid + k * THREADS;
                if (idx < BN * 2) range.input(xds[stage][idx]);
            }
        }
        __syncthreads();

        const unsigned xsb = stage ? xs1 : xs0;
        const float* xdbuf = xds[stage];

        // Keeping s unrolled by 1 holds register count at <= 128 for two blocks per SM with zero spills.
        #pragma unroll 1
        for (int s = 0; s < ns; ++s) {
            int a[MH][4];
            float ra[MH][2];
            #pragma unroll
            for (int h = 0; h < MH; ++h) {
                const int row = wr * (BM / WM) + 16 * h;
                const unsigned wa = wtb + async_swz64(row + (lane & 7) + 8 * ((lane >> 3) & 1), s * 2 + (lane >> 4));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a[h][0]), "=r"(a[h][1]), "=r"(a[h][2]), "=r"(a[h][3]) : "r"(wa));
                ra[h][0] = wsc[s * BM + row + g];
                ra[h][1] = wsc[s * BM + row + g + 8];
            }
            #pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const int j0 = wc * (BN / WN) + 8 * q;
                const unsigned xb = xsb + async_swz64(j0 + (lane & 7), s * 2 + ((lane >> 3) & 1));
                int b[2];
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                             : "=r"(b[0]), "=r"(b[1]) : "r"(xb));
                const float2 xv = *reinterpret_cast<const float2*>(xdbuf + s * BN + j0 + 2 * t);
                int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
                mma_k32(c0, a[0], b);
                mma_k32(c1, a[1], b);
                acc[0][q][0] = fmaf(ra[0][0] * xv.x, (float)c0[0], acc[0][q][0]);
                acc[0][q][1] = fmaf(ra[0][0] * xv.y, (float)c0[1], acc[0][q][1]);
                acc[0][q][2] = fmaf(ra[0][1] * xv.x, (float)c0[2], acc[0][q][2]);
                acc[0][q][3] = fmaf(ra[0][1] * xv.y, (float)c0[3], acc[0][q][3]);
                acc[1][q][0] = fmaf(ra[1][0] * xv.x, (float)c1[0], acc[1][q][0]);
                acc[1][q][1] = fmaf(ra[1][0] * xv.y, (float)c1[1], acc[1][q][1]);
                acc[1][q][2] = fmaf(ra[1][1] * xv.x, (float)c1[2], acc[1][q][2]);
                acc[1][q][3] = fmaf(ra[1][1] * xv.y, (float)c1[3], acc[1][q][3]);
            }
        }

        if (step + 1 < steps) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
        }
    }

    if constexpr (NIB == 39) {
        __syncthreads();
        if (async_block_at_limits(range, wsc)) {
            async_nib_careful<BM, BN, WM, WN, NIB>(w, xq, xd, y, rows, cols, n, r0, t0);
            return;
        }
    }

    #pragma unroll
    for (int h = 0; h < MH; ++h)
        #pragma unroll
        for (int q = 0; q < NQ; ++q)
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = r0 + wr * (BM / WM) + 16 * h + g + 8 * (i >> 1);
                const int x = t0 + wc * (BN / WN) + 8 * q + 2 * t + (i & 1);
                if (r < rows && x < n) y[(size_t)x * rows + r] = acc[h][q][i];
            }
}

#define ASYNC_NIB_ENTRY(NAME, NIB, BM, BN, WM, WN, MINB)                                                \
    extern "C" __global__ __launch_bounds__((WM) * (WN) * 32, MINB)                                     \
    void async_##NAME##_##BM##x##BN(const u8* w, const s8* xq, const float* xd, float* y,               \
                                    int rows, int cols, int n) {                                        \
        async_nib<BM, BN, WM, WN, NIB>(w, xq, xd, y, rows, cols, n, async_start<BM, BN, 4>(rows, n));      \
    }

ASYNC_NIB_ENTRY(mxfp4, 39,  64,  32, 2, 2, 4)
ASYNC_NIB_ENTRY(mxfp4, 39,  64,  64, 2, 2, 4)
ASYNC_NIB_ENTRY(mxfp4, 39, 128, 128, 4, 2, 2)
ASYNC_NIB_ENTRY(q4_0,   2,  64,  32, 2, 2, 4)
ASYNC_NIB_ENTRY(q4_0,   2,  64,  64, 2, 2, 4)
ASYNC_NIB_ENTRY(q4_0,   2, 128, 128, 4, 2, 2)
#ifdef UNEVEN
ASYNC_NIB_ENTRY(iq4_nl, 20,  64,  32, 2, 2, 4)
ASYNC_NIB_ENTRY(iq4_nl, 20,  64,  64, 2, 2, 4)
ASYNC_NIB_ENTRY(iq4_nl, 20, 128, 128, 4, 2, 2)
#endif

#define ASYNC_SWIZZLE_COORDS(BM, BN, WM, WN, SWIZZLE_M)                                      \
    constexpr int THREADS = (WM) * (WN) * 32;                                                \
    constexpr int MH = ((BM) / (WM)) / 16, NQ = ((BN) / (WN)) / 8;                           \
    static_assert(MH == 2, "async tiles multiply two 16-row tiles a warp");                  \
    static_assert(THREADS == 2 * (BM), "async tiles assign two threads per weight row");     \
    const int2 start = async_start<BM, BN, SWIZZLE_M>(rows, n);                              \
    const int r0 = start.x, t0 = start.y;                                                    \
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;                           \
    const int g = lane >> 2, t = lane & 3, wr = warp / (WN), wc = warp % (WN);

#define ASYNC_EPILOGUE(BM, BN, WM, WN)                                                       \
    _Pragma("unroll")                                                                        \
    for (int h = 0; h < MH; ++h)                                                             \
        _Pragma("unroll")                                                                    \
        for (int q = 0; q < NQ; ++q)                                                         \
            _Pragma("unroll")                                                                \
            for (int i = 0; i < 4; ++i) {                                                    \
                const int r = r0 + wr * ((BM) / (WM)) + 16 * h + g + 8 * (i >> 1);           \
                const int x = t0 + wc * ((BN) / (WN)) + 8 * q + 2 * t + (i & 1);             \
                if (r < rows && x < n) y[(size_t)x * rows + r] = acc[h][q][i];               \
            }

// Double-buffered cp.async tiles for Q8_0 (34 B / 32 weights, any cols % 32 == 0).
template <int BM, int BN, int WM, int WN, int SWIZZLE_M>
__device__ __forceinline__ void async_q8_0(
    const u8* __restrict__ w, const s8* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ y, int rows, int cols, int n
) {
    ASYNC_SWIZZLE_COORDS(BM, BN, WM, WN, SWIZZLE_M)
    constexpr int X_ITERS = (BN * 4 + THREADS - 1) / THREADS;
    constexpr int D_ITERS = (BN * 2 + THREADS - 1) / THREADS;

    __shared__ alignas(16) u8 ws[BM * 96];
    __shared__ alignas(16) u8 wt[BM * 64];
    __shared__ alignas(16) u8 xs[2][BN * 64];
    __shared__ alignas(16) float xds[2][2 * BN];
    __shared__ alignas(16) float wsc[2 * BM];

    const int groups = cols / 32, steps = (groups + 1) / 2;
    const unsigned wsb = (unsigned)__cvta_generic_to_shared(ws);
    const unsigned wtb = (unsigned)__cvta_generic_to_shared(wt);
    const unsigned xs0 = (unsigned)__cvta_generic_to_shared(xs[0]);
    const unsigned xs1 = (unsigned)__cvta_generic_to_shared(xs[1]);
    const unsigned xds0 = (unsigned)__cvta_generic_to_shared(xds[0]);
    const unsigned xds1 = (unsigned)__cvta_generic_to_shared(xds[1]);
    const void* w_dummy = reinterpret_cast<const void*>((size_t)w & ~(size_t)15);
    const void* x_dummy = reinterpret_cast<const void*>((size_t)xq & ~(size_t)15);
    const int wr_row = tid >> 1, wr_pair = tid & 1, wr_gr = r0 + wr_row;
    const bool wr_live = wr_gr < rows;

    auto issue_step = [&](int step, int stage) {
        const int g0 = 2 * step, ng = min(2, groups - g0), row_bytes = ng * 34;
        const unsigned xsb = stage ? xs1 : xs0, xdb = stage ? xds1 : xds0;
        {
            const size_t p = (size_t)(w + ((size_t)(wr_live ? wr_gr : 0) * groups + g0) * 34);
            const size_t p16 = p & ~(size_t)15;
            const int lim = (int)(p & 15) + row_bytes;
            const unsigned dst_row = wsb + wr_row * 96;
            #pragma unroll
            for (int m = 0; m < 3; ++m) {
                const int c = wr_pair * 3 + m;
                const bool pred = wr_live && c * 16 < lim;
                async_cg_16(dst_row + (c << 4), pred ? reinterpret_cast<const void*>(p16 + c * 16) : w_dummy, pred);
            }
        }
        #pragma unroll
        for (int k = 0; k < X_ITERS; ++k) {
            const int idx = tid + k * THREADS;
            if (idx < BN * 4) {
                const int j = idx >> 2, c = idx & 3, gj = t0 + j;
                const bool pred = gj < n && c < ng * 2;
                async_cg_16(xsb + async_swz64(j, c), pred ? reinterpret_cast<const void*>(xq + (size_t)gj * cols + g0 * 32 + c * 16) : x_dummy, pred);
            }
        }
        #pragma unroll
        for (int k = 0; k < D_ITERS; ++k) {
            const int idx = tid + k * THREADS;
            if (idx < BN * 2) {
                const int j = idx >> 1, s = idx & 1, gj = t0 + j;
                const bool pred = gj < n && s < ng;
                async_ca_4(xdb + (s * BN + j) * 4, pred ? (xd + (size_t)gj * groups + g0 + s) : xd, pred);
            }
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[MH][NQ][4];
    #pragma unroll
    for (int h = 0; h < MH; ++h)
        #pragma unroll
        for (int q = 0; q < NQ; ++q)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[h][q][i] = 0.0f;

    if (steps > 0) {
        issue_step(0, 0);
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
    }

    for (int step = 0; step < steps; ++step) {
        const int stage = step & 1, g0 = 2 * step, ns = min(2, groups - g0);
        {
            const int r = wr_row, s = wr_pair;
            if (wr_live && s < ns) {
                const int off = (int)(((size_t)(w + ((size_t)wr_gr * groups + g0) * 34)) & 15) + s * 34;
                const unsigned p_smem = wsb + r * 96 + off;
                const unsigned c_addr = p_smem + 2, aligned = c_addr & ~3u, sh = (c_addr & 3u) * 8u;
                const unsigned w0 = smem_ld32(aligned), w1 = smem_ld32(aligned + 4), w2 = smem_ld32(aligned + 8),
                               w3 = smem_ld32(aligned + 12), w4 = smem_ld32(aligned + 16), w5 = smem_ld32(aligned + 20),
                               w6 = smem_ld32(aligned + 24), w7 = smem_ld32(aligned + 28), w8 = smem_ld32(aligned + 32);
                asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(wtb + async_swz64(r, s * 2)),
                             "r"(__funnelshift_r(w0, w1, sh)), "r"(__funnelshift_r(w1, w2, sh)),
                             "r"(__funnelshift_r(w2, w3, sh)), "r"(__funnelshift_r(w3, w4, sh)));
                asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(wtb + async_swz64(r, s * 2 + 1)),
                             "r"(__funnelshift_r(w4, w5, sh)), "r"(__funnelshift_r(w5, w6, sh)),
                             "r"(__funnelshift_r(w6, w7, sh)), "r"(__funnelshift_r(w7, w8, sh)));
                wsc[s * BM + r] = smem_half_at(p_smem);
            } else {
                asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};" :: "r"(wtb + async_swz64(r, s * 2)));
                asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};" :: "r"(wtb + async_swz64(r, s * 2 + 1)));
                wsc[s * BM + r] = 0.0f;
            }
        }
        __syncthreads();
        if (step + 1 < steps) issue_step(step + 1, stage ^ 1);

        const unsigned xsb = stage ? xs1 : xs0;
        const float* xdbuf = xds[stage];

        #pragma unroll 1
        for (int s = 0; s < ns; ++s) {
            int a[MH][4];
            float ra[MH][2];
            #pragma unroll
            for (int h = 0; h < MH; ++h) {
                const int row = wr * (BM / WM) + 16 * h;
                const unsigned wa = wtb + async_swz64(row + (lane & 7) + 8 * ((lane >> 3) & 1), s * 2 + (lane >> 4));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a[h][0]), "=r"(a[h][1]), "=r"(a[h][2]), "=r"(a[h][3]) : "r"(wa));
                ra[h][0] = wsc[s * BM + row + g];
                ra[h][1] = wsc[s * BM + row + g + 8];
            }
            #pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const int j0 = wc * (BN / WN) + 8 * q;
                const unsigned xb = xsb + async_swz64(j0 + (lane & 7), s * 2 + ((lane >> 3) & 1));
                int b[2];
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                             : "=r"(b[0]), "=r"(b[1]) : "r"(xb));
                const float2 xv = *reinterpret_cast<const float2*>(xdbuf + s * BN + j0 + 2 * t);
                int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
                mma_k32(c0, a[0], b);
                mma_k32(c1, a[1], b);
                acc[0][q][0] = fmaf(ra[0][0] * (float)c0[0], xv.x, acc[0][q][0]);
                acc[0][q][1] = fmaf(ra[0][0] * (float)c0[1], xv.y, acc[0][q][1]);
                acc[0][q][2] = fmaf(ra[0][1] * (float)c0[2], xv.x, acc[0][q][2]);
                acc[0][q][3] = fmaf(ra[0][1] * (float)c0[3], xv.y, acc[0][q][3]);
                acc[1][q][0] = fmaf(ra[1][0] * (float)c1[0], xv.x, acc[1][q][0]);
                acc[1][q][1] = fmaf(ra[1][0] * (float)c1[1], xv.y, acc[1][q][1]);
                acc[1][q][2] = fmaf(ra[1][1] * (float)c1[2], xv.x, acc[1][q][2]);
                acc[1][q][3] = fmaf(ra[1][1] * (float)c1[3], xv.y, acc[1][q][3]);
            }
        }
        if (step + 1 < steps) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
        }
    }
    ASYNC_EPILOGUE(BM, BN, WM, WN)
}

// Double-buffered cp.async tiles for Q2_0 (18 B / 64 weights, any cols % 64 == 0).
template <int BM, int BN, int WM, int WN, int SWIZZLE_M>
__device__ __forceinline__ void async_q2_0(
    const u8* __restrict__ w, const s8* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ y, int rows, int cols, int n
) {
    ASYNC_SWIZZLE_COORDS(BM, BN, WM, WN, SWIZZLE_M)
    constexpr int X_ITERS = (BN * 4 + THREADS - 1) / THREADS;

    __shared__ alignas(16) u8 ws[2][BM * 32];
    __shared__ alignas(16) u8 wt[BM * 64];
    __shared__ alignas(16) u8 xs[2][BN * 64];
    __shared__ alignas(16) float2 xds[2][BN];
    __shared__ alignas(16) float wsc[BM];

    const int groups = cols / 32, steps = cols / 64;
    const unsigned ws0 = (unsigned)__cvta_generic_to_shared(ws[0]);
    const unsigned ws1 = (unsigned)__cvta_generic_to_shared(ws[1]);
    const unsigned wtb = (unsigned)__cvta_generic_to_shared(wt);
    const unsigned xs0 = (unsigned)__cvta_generic_to_shared(xs[0]);
    const unsigned xs1 = (unsigned)__cvta_generic_to_shared(xs[1]);
    const unsigned xds0 = (unsigned)__cvta_generic_to_shared(xds[0]);
    const unsigned xds1 = (unsigned)__cvta_generic_to_shared(xds[1]);
    const void* w_dummy = reinterpret_cast<const void*>((size_t)w & ~(size_t)15);
    const void* x_dummy = reinterpret_cast<const void*>((size_t)xq & ~(size_t)15);

    auto issue_step = [&](int step, int stage) {
        const int g0 = 2 * step;
        const unsigned wsb = stage ? ws1 : ws0, xsb = stage ? xs1 : xs0, xdb = stage ? xds1 : xds0;
        {
            const int r = tid >> 1, c = tid & 1, gr = r0 + r;
            const size_t p = (size_t)(w + ((size_t)(gr < rows ? gr : 0) * steps + step) * 18);
            const bool pred = gr < rows && c * 16 < (int)(p & 15) + 18;
            async_cg_16(wsb + (r << 5) + (c << 4), pred ? reinterpret_cast<const void*>((p & ~(size_t)15) + c * 16) : w_dummy, pred);
        }
        #pragma unroll
        for (int k = 0; k < X_ITERS; ++k) {
            const int idx = tid + k * THREADS;
            if (idx < BN * 4) {
                const int j = idx >> 2, c = idx & 3, gj = t0 + j;
                const bool pred = gj < n;
                async_cg_16(xsb + async_swz64(j, c), pred ? reinterpret_cast<const void*>(xq + (size_t)gj * cols + g0 * 32 + c * 16) : x_dummy, pred);
            }
        }
        if (tid < BN) {
            const int gj = t0 + tid;
            const bool pred = gj < n;
            async_ca_8(xdb + (tid << 3), pred ? reinterpret_cast<const void*>(xd + (size_t)gj * groups + g0) : reinterpret_cast<const void*>(xd), pred);
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[MH][NQ][4];
    #pragma unroll
    for (int h = 0; h < MH; ++h)
        #pragma unroll
        for (int q = 0; q < NQ; ++q)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[h][q][i] = 0.0f;

    if (steps > 0) {
        issue_step(0, 0);
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
    }

    for (int step = 0; step < steps; ++step) {
        const int stage = step & 1;
        if (step + 1 < steps) issue_step(step + 1, stage ^ 1);
        const unsigned wsb = stage ? ws1 : ws0;
        if (tid < BM) {
            const int r = tid, gr = r0 + r;
            if (gr < rows) {
                const int off = (int)(((size_t)(w + ((size_t)gr * steps + step) * 18)) & 15);
                const unsigned p_smem = wsb + (r << 5) + off;
                const unsigned c_addr = p_smem + 2, aligned = c_addr & ~3u, sh = (c_addr & 3u) * 8u;
                const unsigned w0 = smem_ld32(aligned), w1 = smem_ld32(aligned + 4), w2 = smem_ld32(aligned + 8),
                               w3 = smem_ld32(aligned + 12), w4 = sh ? smem_ld32(aligned + 16) : 0u;
                const unsigned qv[4] = {__funnelshift_r(w0, w1, sh), __funnelshift_r(w1, w2, sh),
                                        __funnelshift_r(w2, w3, sh), __funnelshift_r(w3, w4, sh)};
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const unsigned v = qv[c];
                    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(wtb + async_swz64(r, c)),
                                 "r"(q2_bytes(v & 0xffu)), "r"(q2_bytes((v >> 8) & 0xffu)),
                                 "r"(q2_bytes((v >> 16) & 0xffu)), "r"(q2_bytes(v >> 24)));
                }
                wsc[r] = smem_half_at(p_smem);
            } else {
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};" :: "r"(wtb + async_swz64(r, c)));
                wsc[r] = 0.0f;
            }
        }
        __syncthreads();

        const unsigned xsb = stage ? xs1 : xs0;
        const float2* xdbuf = xds[stage];

        #pragma unroll 1
        for (int s = 0; s < 2; ++s) {
            int a[MH][4];
            float ra[MH][2];
            #pragma unroll
            for (int h = 0; h < MH; ++h) {
                const int row = wr * (BM / WM) + 16 * h;
                const unsigned wa = wtb + async_swz64(row + (lane & 7) + 8 * ((lane >> 3) & 1), s * 2 + (lane >> 4));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a[h][0]), "=r"(a[h][1]), "=r"(a[h][2]), "=r"(a[h][3]) : "r"(wa));
                ra[h][0] = wsc[row + g];
                ra[h][1] = wsc[row + g + 8];
            }
            #pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const int j0 = wc * (BN / WN) + 8 * q;
                const unsigned xb = xsb + async_swz64(j0 + (lane & 7), s * 2 + ((lane >> 3) & 1));
                int b[2];
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                             : "=r"(b[0]), "=r"(b[1]) : "r"(xb));
                const float4 xd4 = *reinterpret_cast<const float4*>(xdbuf + j0 + 2 * t);
                const float x0 = s ? xd4.y : xd4.x, x1 = s ? xd4.w : xd4.z;
                int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
                mma_k32(c0, a[0], b);
                mma_k32(c1, a[1], b);
                acc[0][q][0] = fmaf(ra[0][0] * x0, (float)c0[0], acc[0][q][0]);
                acc[0][q][1] = fmaf(ra[0][0] * x1, (float)c0[1], acc[0][q][1]);
                acc[0][q][2] = fmaf(ra[0][1] * x0, (float)c0[2], acc[0][q][2]);
                acc[0][q][3] = fmaf(ra[0][1] * x1, (float)c0[3], acc[0][q][3]);
                acc[1][q][0] = fmaf(ra[1][0] * x0, (float)c1[0], acc[1][q][0]);
                acc[1][q][1] = fmaf(ra[1][0] * x1, (float)c1[1], acc[1][q][1]);
                acc[1][q][2] = fmaf(ra[1][1] * x0, (float)c1[2], acc[1][q][2]);
                acc[1][q][3] = fmaf(ra[1][1] * x1, (float)c1[3], acc[1][q][3]);
            }
        }
        if (step + 1 < steps) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
        }
    }
    ASYNC_EPILOGUE(BM, BN, WM, WN)
}

// Double-buffered cp.async tiles for Q6_K (210 B / 256 weights, cols % 256 == 0).
template <int BM, int BN, int WM, int WN, int SWIZZLE_M>
__device__ __forceinline__ void async_q6_k(
    const u8* __restrict__ w, const s8* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ y, int rows, int cols, int n
) {
    ASYNC_SWIZZLE_COORDS(BM, BN, WM, WN, SWIZZLE_M)
    constexpr int X_ITERS = (BN * 4 + THREADS - 1) / THREADS;

    __shared__ alignas(16) u8 ws_ql[BM * 80];
    __shared__ alignas(16) u8 ws_qh[BM * 48];
    __shared__ alignas(16) u8 wh[BM * 32];
    __shared__ alignas(16) u8 wt[BM * 64];
    __shared__ alignas(16) u8 xs[2][BN * 64];
    __shared__ alignas(16) float2 xds[2][BN];
    __shared__ alignas(16) float2 wsc[2 * BM];

    const int nb = cols / 256, groups = cols / 32, steps = cols / 64;
    const unsigned qlb = (unsigned)__cvta_generic_to_shared(ws_ql);
    const unsigned qhb = (unsigned)__cvta_generic_to_shared(ws_qh);
    const unsigned whb = (unsigned)__cvta_generic_to_shared(wh);
    const unsigned wtb = (unsigned)__cvta_generic_to_shared(wt);
    const unsigned xs0 = (unsigned)__cvta_generic_to_shared(xs[0]);
    const unsigned xs1 = (unsigned)__cvta_generic_to_shared(xs[1]);
    const unsigned xds0 = (unsigned)__cvta_generic_to_shared(xds[0]);
    const unsigned xds1 = (unsigned)__cvta_generic_to_shared(xds[1]);
    const void* w_dummy = reinterpret_cast<const void*>((size_t)w & ~(size_t)15);
    const void* x_dummy = reinterpret_cast<const void*>((size_t)xq & ~(size_t)15);
    const int wr_row = tid >> 1, wr_pair = tid & 1, wr_gr = r0 + wr_row;
    const bool wr_live = wr_gr < rows;

    auto issue_step = [&](int step, int stage) {
        const int ib = step >> 2, qd = step & 3, hf = qd >> 1, u = qd & 1, g0 = step << 1;
        const unsigned xsb = stage ? xs1 : xs0, xdb = stage ? xds1 : xds0;
        const size_t blk = (size_t)(w + ((size_t)(wr_live ? wr_gr : 0) * nb + ib) * 210);
        if (u == 0) {
            const size_t pl = blk + 64 * hf, pl16 = pl & ~(size_t)15;
            const int liml = (int)(pl & 15) + 64;
            const size_t ph = blk + 128 + 32 * hf, ph16 = ph & ~(size_t)15;
            const int limh = (int)(ph & 15) + 32;
            const unsigned dstl = qlb + wr_row * 80, dsth = qhb + wr_row * 48;
            if (wr_pair == 0) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const bool pred = wr_live && c * 16 < liml;
                    async_cg_16(dstl + (c << 4), pred ? reinterpret_cast<const void*>(pl16 + c * 16) : w_dummy, pred);
                }
            } else {
                const bool pred4 = wr_live && 64 < liml;
                async_cg_16(dstl + 64, pred4 ? reinterpret_cast<const void*>(pl16 + 64) : w_dummy, pred4);
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    const bool pred = wr_live && c * 16 < limh;
                    async_cg_16(dsth + (c << 4), pred ? reinterpret_cast<const void*>(ph16 + c * 16) : w_dummy, pred);
                }
            }
        }
        if (qd == 0) {
            const size_t ps = blk + 192;
            const bool pred = wr_live && wr_pair * 16 < (int)(ps & 15) + 18;
            async_cg_16(whb + (wr_row << 5) + (wr_pair << 4), pred ? reinterpret_cast<const void*>((ps & ~(size_t)15) + wr_pair * 16) : w_dummy, pred);
        }
        #pragma unroll
        for (int k = 0; k < X_ITERS; ++k) {
            const int idx = tid + k * THREADS;
            if (idx < BN * 4) {
                const int j = idx >> 2, c = idx & 3, gj = t0 + j;
                const bool pred = gj < n;
                async_cg_16(xsb + async_swz64(j, c), pred ? reinterpret_cast<const void*>(xq + (size_t)gj * cols + g0 * 32 + c * 16) : x_dummy, pred);
            }
        }
        if (tid < BN) {
            const int gj = t0 + tid;
            const bool pred = gj < n;
            async_ca_8(xdb + (tid << 3), pred ? reinterpret_cast<const void*>(xd + (size_t)gj * groups + g0) : reinterpret_cast<const void*>(xd), pred);
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[MH][NQ][4];
    #pragma unroll
    for (int h = 0; h < MH; ++h)
        #pragma unroll
        for (int q = 0; q < NQ; ++q)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[h][q][i] = 0.0f;

    if (steps > 0) {
        issue_step(0, 0);
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
    }

    for (int step = 0; step < steps; ++step) {
        const int stage = step & 1, ib = step >> 2, qd = step & 3, hf = qd >> 1, u = qd & 1;
        {
            const int r = wr_row, c = wr_pair;
            if (wr_live) {
                const size_t base_addr = (size_t)(w + ((size_t)wr_gr * nb + ib) * 210);
                const int ql_off = (int)((base_addr + 64 * hf) & 15) + 32 * c;
                const int qh_off = (int)((base_addr + 128 + 32 * hf) & 15);
                const unsigned pl = qlb + r * 80 + ql_off, al = pl & ~3u, shl = (pl & 3u) * 8u;
                const unsigned ph = qhb + r * 48 + qh_off, ah = ph & ~3u, shh = (ph & 3u) * 8u;
                const unsigned hsh = 4 * u + 2 * c;
                unsigned lprev = smem_ld32(al), hprev = smem_ld32(ah);
                #pragma unroll
                for (int ch = 0; ch < 2; ++ch) {
                    unsigned o[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const unsigned ln = smem_ld32(al + (ch * 4 + i + 1) * 4);
                        const unsigned hn = smem_ld32(ah + (ch * 4 + i + 1) * 4);
                        const unsigned lv = __funnelshift_r(lprev, ln, shl);
                        const unsigned hv = __funnelshift_r(hprev, hn, shh);
                        lprev = ln; hprev = hn;
                        const unsigned q = ((lv >> (4 * u)) & 0x0F0F0F0Fu) | (((hv >> hsh) & 0x03030303u) << 4);
                        o[i] = (q + 0x60606060u) ^ 0x80808080u;
                    }
                    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(wtb + async_swz64(r, c * 2 + ch)),
                                 "r"(o[0]), "r"(o[1]), "r"(o[2]), "r"(o[3]));
                }
            } else {
                asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};" :: "r"(wtb + async_swz64(r, c * 2)));
                asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};" :: "r"(wtb + async_swz64(r, c * 2 + 1)));
            }
        }
        if (tid < BM) {
            const int r = tid, gr = r0 + r;
            if (gr < rows) {
                const size_t base_addr = (size_t)(w + ((size_t)gr * nb + ib) * 210 + 192);
                const unsigned ps = whb + (r << 5) + (unsigned)(base_addr & 15);
                const float d = smem_half_at(ps + 16);
                const unsigned sc_addr = ps + 4 * qd, asc = sc_addr & ~3u, shs = (sc_addr & 3u) * 8u;
                const unsigned sv = __funnelshift_r(smem_ld32(asc), smem_ld32(asc + 4), shs);
                wsc[0 * BM + r] = make_float2(d * (float)(s8)(sv & 0xffu), d * (float)(s8)((sv >> 8) & 0xffu));
                wsc[1 * BM + r] = make_float2(d * (float)(s8)((sv >> 16) & 0xffu), d * (float)(s8)(sv >> 24));
            } else {
                wsc[0 * BM + r] = make_float2(0.0f, 0.0f);
                wsc[1 * BM + r] = make_float2(0.0f, 0.0f);
            }
        }
        __syncthreads();
        if (step + 1 < steps) issue_step(step + 1, stage ^ 1);

        const unsigned xsb = stage ? xs1 : xs0;
        const float2* xdbuf = xds[stage];

        #pragma unroll 1
        for (int s = 0; s < 2; ++s) {
            int a[MH][4];
            float2 ra[MH][2];
            #pragma unroll
            for (int h = 0; h < MH; ++h) {
                const int row = wr * (BM / WM) + 16 * h;
                const unsigned wa = wtb + async_swz64(row + (lane & 7) + 8 * ((lane >> 3) & 1), s * 2 + (lane >> 4));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a[h][0]), "=r"(a[h][1]), "=r"(a[h][2]), "=r"(a[h][3]) : "r"(wa));
                ra[h][0] = wsc[s * BM + row + g];
                ra[h][1] = wsc[s * BM + row + g + 8];
            }
            #pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const int j0 = wc * (BN / WN) + 8 * q;
                const unsigned xb = xsb + async_swz64(j0 + (lane & 7), s * 2 + ((lane >> 3) & 1));
                int b[2];
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                             : "=r"(b[0]), "=r"(b[1]) : "r"(xb));
                const float4 xd4 = *reinterpret_cast<const float4*>(xdbuf + j0 + 2 * t);
                const float x0 = s ? xd4.y : xd4.x, x1 = s ? xd4.w : xd4.z;
                #pragma unroll
                for (int h = 0; h < MH; ++h) {
                    int c[4] = {0, 0, 0, 0}, e[4] = {0, 0, 0, 0};
                    mma_k16(c, a[h], b);
                    mma_k16(e, a[h] + 2, b + 1);
                    acc[h][q][0] = fmaf(x0, fmaf(ra[h][0].x, (float)c[0], ra[h][0].y * (float)e[0]), acc[h][q][0]);
                    acc[h][q][1] = fmaf(x1, fmaf(ra[h][0].x, (float)c[1], ra[h][0].y * (float)e[1]), acc[h][q][1]);
                    acc[h][q][2] = fmaf(x0, fmaf(ra[h][1].x, (float)c[2], ra[h][1].y * (float)e[2]), acc[h][q][2]);
                    acc[h][q][3] = fmaf(x1, fmaf(ra[h][1].x, (float)c[3], ra[h][1].y * (float)e[3]), acc[h][q][3]);
                }
            }
        }
        if (step + 1 < steps) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
        }
    }
    ASYNC_EPILOGUE(BM, BN, WM, WN)
}

#define ASYNC_ENTRY(NAME, BM, BN, WM, WN, MINB)                                                         \
    extern "C" __global__ __launch_bounds__((WM) * (WN) * 32, MINB)                                     \
    void async_##NAME##_##BM##x##BN(const u8* w, const s8* xq, const float* xd, float* y,               \
                                    int rows, int cols, int n) {                                        \
        async_##NAME<BM, BN, WM, WN, 8>(w, xq, xd, y, rows, cols, n);                                   \
    }

ASYNC_ENTRY(q8_0,  64,  32, 2, 2, 4)
ASYNC_ENTRY(q8_0,  64,  64, 2, 2, 4)
ASYNC_ENTRY(q8_0, 128, 128, 4, 2, 2)
ASYNC_ENTRY(q2_0,  64,  32, 2, 2, 4)
ASYNC_ENTRY(q2_0,  64,  64, 2, 2, 4)
ASYNC_ENTRY(q2_0, 128, 128, 4, 2, 2)
ASYNC_ENTRY(q6_k,  64,  32, 2, 2, 4)
ASYNC_ENTRY(q6_k,  64,  64, 2, 2, 4)
ASYNC_ENTRY(q6_k, 128, 128, 4, 2, 2)

// MMA m16n8k32 takes one group of 32 weights of a four-bit format (NIB as above). Lane t owns
// columns 4t..4t+3 in each half of K for rows g and g+8 and the corresponding input column.
template<int NIB, int NT>
__device__ __forceinline__ void few_nib(const u8* w, const s8* xq, const float* xd, const float*, float* y,
                                        int rows, int cols, int n, bool adding, int shared, int block) {
    FEW_PROLOGUE(NT)
    const int nb = cols / 32;
    auto pass = [&](auto careful) {
    constexpr bool CAREFUL = decltype(careful)::value;
    [[maybe_unused]] ScaleRange range;
    for (int ib = warp % shared; live && ib < nb; ib += shared) {
        const size_t A = (size_t)rA * nb + ib, B = (size_t)rB * nb + ib;
        const float dA = nib_group_scale<NIB>(w, A), dB = nib_group_scale<NIB>(w, B);
        if constexpr (NIB == 39 && !CAREFUL) { range.weight(dA); range.weight(dB); }
        const uint2 uA = tile_levels<NIB>(load32_any(nib_codes<NIB>(w, A) + 4 * t));
        const uint2 uB = tile_levels<NIB>(load32_any(nib_codes<NIB>(w, B) + 4 * t));
        const int a[4] = {(int)uA.x, (int)uB.x, (int)uA.y, (int)uB.y};
        #pragma unroll
        for (int k = 0; k < NT; ++k) {
            const int in = min(8*k + g, n-1), i = min(8*k + 2*t, n-1), j = min(8*k + 2*t+1, n-1);
            const int* x = reinterpret_cast<const int*>(xq + (size_t)in * cols + ib * 32) + t;
            const int b[2] = {x[0], x[4]};
            int c[4] = {};
            mma_k32(c, a, b);
            const float d0 = xd[(size_t)i*nb+ib], d1 = xd[(size_t)j*nb+ib];
            if constexpr (NIB == 39 && !CAREFUL) { range.input(d0); range.input(d1); }
            if constexpr (NIB == 39) {
                acc[k][0] = tile_term<NIB, CAREFUL>(acc[k][0], dA, d0, c[0]);
                acc[k][1] = tile_term<NIB, CAREFUL>(acc[k][1], dA, d1, c[1]);
                acc[k][2] = tile_term<NIB, CAREFUL>(acc[k][2], dB, d0, c[2]);
                acc[k][3] = tile_term<NIB, CAREFUL>(acc[k][3], dB, d1, c[3]);
            } else {
                acc[k][0] = fmaf(dA * (float)c[0], d0, acc[k][0]);
                acc[k][1] = fmaf(dA * (float)c[1], d1, acc[k][1]);
                acc[k][2] = fmaf(dB * (float)c[2], d0, acc[k][2]);
                acc[k][3] = fmaf(dB * (float)c[3], d1, acc[k][3]);
            }
        }
    }
    return NIB == 39 && !CAREFUL && range.at_limits();
    };
    [[maybe_unused]] const bool limits = pass(Careful<false>{});
    if constexpr (NIB == 39) {
        // The products are a warp's together, so the warp takes its loop again.
        if (__any_sync(0xffffffffu, limits)) {
            for (auto& four : acc) for (float& v : four) v = 0.0f;
            pass(Careful<true>{});
        }
    }
    FEW_EPILOGUE(NT)
}

// NVFP4: two runs of sixteen columns with a scale each, and an instruction for each.
template<int NT>
__device__ __forceinline__ void few_nvfp4(const u8* w, const s8* xq, const float* xd, const float*, float* y,
                                          int rows, int cols, int n, bool adding, int shared, int block) {
    FEW_PROLOGUE(NT)
    const int nb = cols / 32;
    const float factor = nvfp4_factor(w);
    for (int ib = warp % shared; live && ib < nb; ib += shared) {
        const size_t A = (size_t)rA * nb + ib, B = (size_t)rB * nb + ib;
        const float2 dA = nvfp4_scales(w, A, factor), dB = nvfp4_scales(w, B, factor);
        int first[2], second[2];
        nvfp4_fragments(w, A, t, first[0], second[0]);
        nvfp4_fragments(w, B, t, first[1], second[1]);
        #pragma unroll
        for (int k = 0; k < NT; ++k) {
            const int in = min(8*k + g, n-1), i = min(8*k + 2*t, n-1), j = min(8*k + 2*t+1, n-1);
            const int* x = reinterpret_cast<const int*>(xq + (size_t)in * cols + ib * 32) + t;
            int c[4] = {}, e[4] = {};
            mma_k16(c, first, x);
            mma_k16(e, second, x + 4);
            split_terms(acc[k], dA.x, dA.y, dB.x, dB.y, xd[(size_t)i*nb+ib], xd[(size_t)j*nb+ib], c, e);
        }
    }
    FEW_EPILOGUE(NT)
}

template<int NT>
__device__ __forceinline__ void few_iq4_nl(const u8* w, const s8* xq, const float* xd, const float* xs, float* y,
                                           int rows, int cols, int n, bool adding, int shared, int block) {
    few_nib<20, NT>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
}

template<int NT>
__device__ __forceinline__ void few_iq4_xs(const u8* w, const s8* xq, const float* xd, const float* xs, float* y,
                                           int rows, int cols, int n, bool adding, int shared, int block) {
    few_nib<23, NT>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
}

#ifdef CODEBOOK
template<int FMT, int NT>
__device__ __forceinline__ void few_iq(const u8* w, const s8* xq, const float* xd, const float*, float* y,
                                       int rows, int cols, int n, bool adding, int shared, int block) {
    FEW_PROLOGUE(NT)
    const int nb = cols / 32;
    for (int ib = warp % shared; live && ib < nb; ib += shared) {
        const size_t A = (size_t)rA * nb + ib, B = (size_t)rB * nb + ib;
        const u8 *bA = iq_block<FMT>(w, A), *bB = iq_block<FMT>(w, B);
        const IqCodes ca = iq_codes<FMT>(bA, (int)(A & 7)), cb = iq_codes<FMT>(bB, (int)(B & 7));
        const float2 dA = iq_scales<FMT>(bA, ca), dB = iq_scales<FMT>(bB, cb);
        const int first[2] = {(int)iq_four_weights<FMT>(ca, t), (int)iq_four_weights<FMT>(cb, t)};
        const int second[2] = {(int)iq_four_weights<FMT>(ca, t + 4), (int)iq_four_weights<FMT>(cb, t + 4)};
        if constexpr (IqTraits<FMT>::halves == 2) {
            #pragma unroll
            for (int k = 0; k < NT; ++k) {
                const int in = min(8 * k + g, n - 1), i = min(8 * k + 2 * t, n - 1), j = min(8 * k + 2 * t + 1, n - 1);
                const int* x = reinterpret_cast<const int*>(xq + (size_t)in * cols + ib * 32) + t;
                int c[4] = {}, e[4] = {};
                mma_k16(c, first, x);
                mma_k16(e, second, x + 4);
                split_terms(acc[k], dA.x, dA.y, dB.x, dB.y, xd[(size_t)i * nb + ib], xd[(size_t)j * nb + ib], c, e);
            }
        } else {
            const int a[4] = {first[0], first[1], second[0], second[1]};
            #pragma unroll
            for (int k = 0; k < NT; ++k) {
                const int in = min(8 * k + g, n - 1), i = min(8 * k + 2 * t, n - 1), j = min(8 * k + 2 * t + 1, n - 1);
                const int* x = reinterpret_cast<const int*>(xq + (size_t)in * cols + ib * 32) + t;
                const int b[2] = {x[0], x[4]};
                int c[4] = {};
                mma_k32(c, a, b);
                const float d0 = xd[(size_t)i * nb + ib], d1 = xd[(size_t)j * nb + ib];
                acc[k][0] = fmaf(dA.x * (float)c[0], d0, acc[k][0]);
                acc[k][1] = fmaf(dA.x * (float)c[1], d1, acc[k][1]);
                acc[k][2] = fmaf(dB.x * (float)c[2], d0, acc[k][2]);
                acc[k][3] = fmaf(dB.x * (float)c[3], d1, acc[k][3]);
            }
        }
    }
    FEW_EPILOGUE(NT)
}
#define FEW_IQ(NAME, FMT) \
template<int NT> __device__ __forceinline__ void NAME(const u8* w, const s8* xq, const float* xd, const float* xs, float* y, \
                                                      int rows, int cols, int n, bool adding, int shared, int block) { \
    few_iq<FMT, NT>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block); \
}
FEW_IQ(few_iq2_xxs, 16)
FEW_IQ(few_iq2_xs, 17)
FEW_IQ(few_iq3_xxs, 18)
FEW_IQ(few_iq3_s, 21)
FEW_IQ(few_iq2_s, 22)
FEW_IQ(few_iq1_m, 29)
#undef FEW_IQ
#endif

template<int NT>
__device__ __forceinline__ void few_mx(const u8* w, const s8* xq, const float* xd, const float* xs, float* y,
                                       int rows, int cols, int n, bool adding, int shared, int block) {
    few_nib<39, NT>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
}

template<int NT>
__device__ __forceinline__ void few_q4_0(const u8* w, const s8* xq, const float* xd, const float* xs, float* y,
                                         int rows, int cols, int n, bool adding, int shared, int block) {
    few_nib<2, NT>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
}

template <int NT>
__device__ __forceinline__ void few_q5_k_many(const u8* w, const s8* xq, const float* xd, const float* xs, float* y, int rows, int cols,
                                              int n, bool adding, int shared, int block) {
    few_q4_k_many<NT, true>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
}

// RowProducts.launch uses at most eight warps per block, however many share a tile.
// Let the two dense single tiles use the register budget of two such blocks per SM.
// With one resident Q4_K block, Granite 4.2 8B lost 9% at four requests on an RTX A4000.
#define FEW_TWO_BLOCKS __launch_bounds__(256, 2)

// Only wide inputs need multiple grid rows. Keep the grid offsets where they give a
// faster schedule even for one row (docs/performance.md, 14 December 2026).
#define FEW_ENTRY(NAME, BODY) FEW_ENTRY_AS(NAME, BODY, s8, 0)
FEW_ENTRY(few_mxfp4_i8, few_mx<1>)
FEW_ENTRY_AS(few_mxfp4_i8_t2, few_mx<2>, s8, 16)
FEW_ENTRY_AS(few_mxfp4_i8_t4, few_mx<4>, s8, 32)
FEW_ENTRY(few_q4_0_i8, few_q4_0<1>)
FEW_ENTRY(few_q4_0_i8_t2, few_q4_0<2>)
FEW_ENTRY(few_q4_0_i8_t4, few_q4_0<4>)
#ifdef UNEVEN
FEW_ENTRY(few_iq4_nl_i8, few_iq4_nl<1>)
FEW_ENTRY(few_iq4_nl_i8_t2, few_iq4_nl<2>)
FEW_ENTRY(few_iq4_nl_i8_t4, few_iq4_nl<4>)
FEW_ENTRY(few_iq4_xs_i8, few_iq4_xs<1>)
FEW_ENTRY(few_iq4_xs_i8_t2, few_iq4_xs<2>)
FEW_ENTRY(few_iq4_xs_i8_t4, few_iq4_xs<4>)
FEW_ENTRY(few_nvfp4_i8, few_nvfp4<1>)
FEW_ENTRY(few_nvfp4_i8_t2, few_nvfp4<2>)
FEW_ENTRY(few_nvfp4_i8_t4, few_nvfp4<4>)
#endif
#ifdef CODEBOOK
FEW_ENTRY(few_iq2_xxs_i8, few_iq2_xxs<1>)
FEW_ENTRY(few_iq2_xxs_i8_t2, few_iq2_xxs<2>)
FEW_ENTRY(few_iq2_xxs_i8_t4, few_iq2_xxs<4>)
FEW_ENTRY(few_iq2_xs_i8, few_iq2_xs<1>)
FEW_ENTRY(few_iq2_xs_i8_t2, few_iq2_xs<2>)
FEW_ENTRY(few_iq2_xs_i8_t4, few_iq2_xs<4>)
FEW_ENTRY(few_iq3_xxs_i8, few_iq3_xxs<1>)
FEW_ENTRY(few_iq3_xxs_i8_t2, few_iq3_xxs<2>)
FEW_ENTRY(few_iq3_xxs_i8_t4, few_iq3_xxs<4>)
FEW_ENTRY(few_iq3_s_i8, few_iq3_s<1>)
FEW_ENTRY(few_iq3_s_i8_t2, few_iq3_s<2>)
FEW_ENTRY(few_iq3_s_i8_t4, few_iq3_s<4>)
FEW_ENTRY(few_iq2_s_i8, few_iq2_s<1>)
FEW_ENTRY(few_iq2_s_i8_t2, few_iq2_s<2>)
FEW_ENTRY(few_iq2_s_i8_t4, few_iq2_s<4>)
FEW_ENTRY(few_iq1_m_i8, few_iq1_m<1>)
FEW_ENTRY(few_iq1_m_i8_t2, few_iq1_m<2>)
FEW_ENTRY(few_iq1_m_i8_t4, few_iq1_m<4>)
#endif
FEW_ENTRY_BOUNDED(few_q4_k_i8, few_q4_k<false>, s8, 8, FEW_TWO_BLOCKS)
FEW_ENTRY(few_q4_k_i8_t2, few_q4_k_many<2>)
FEW_ENTRY(few_q4_k_i8_t4, few_q4_k_many<4>)
FEW_ENTRY(few_q5_k_i8, few_q4_k<true>)
FEW_ENTRY(few_q5_k_i8_t2, few_q5_k_many<2>)
FEW_ENTRY(few_q5_k_i8_t4, few_q5_k_many<4>)
FEW_ENTRY_BOUNDED(few_q6_k_i8, few_q6_k, s8, 8, FEW_TWO_BLOCKS)
FEW_ENTRY(few_q6_k_i8_t2, few_q6_k_many<2>)
FEW_ENTRY_AS(few_q6_k_i8_t4, few_q6_k_many<4>, s8, 32)
#undef FEW_ENTRY
#undef FEW_TWO_BLOCKS

#include "expert_group.cuh"

// One block of 128 weight rows by up to 128 slots from a single expert.
// expert_tiles reserves up to one empty block row per expert.
extern "C" __global__ __launch_bounds__(256, 2)
void grouped_mxfp4(const ExpertGroup* groups, size_t offset0, size_t offset1, const s8* xq, const float* xd,
                   float* y0, float* y1, int rows, int cols, int blocks0) {
    const ExpertGroup group = groups[blockIdx.y];
    if (!group.count) return;
    const bool second = blockIdx.x >= blocks0;
    const int tile = blockIdx.x - (second ? blocks0 : 0);
    const u8* w = group.base + (second ? offset1 : offset0);
    const size_t first = group.first;
    float* y = (second ? y1 : y0) + first * rows;
    async_nib<128, 128, 4, 2, 39>(w, xq + first * cols, xd + first * (cols / WARP), y, rows, cols, group.count, {128 * tile, 0});
}

// A full product tile for one expert, using the same group descriptor
// and output order as the shorter tiles below. Its first slot is already
// accounted for in the input and output pointers.
template<int Format> // 4 Q4_K, 6 Q6_K, else a four-bit format of mxfp4.cuh by its GGML type
__device__ __forceinline__ void grouped_k(const u8* w, const s8* xq, const float* xd, const float* xs,
                                          float* y, int rows, int cols, int n, bool, int, int block) {
    constexpr int CG = 2; // 64 slots
    __shared__ uint4 wq[TILE_ROWS * 4], xt[32 * CG * 4];
    if constexpr (Format == 6) {
        __shared__ float2 rsc[TILE_ROWS / 2 * 16], xsc[32 * CG];
        gemm_q6_k<CG>(wq, xt, rsc, xsc, w, xq, xd, y, rows, cols, n, block, 0);
    } else if constexpr (Format == 4) {
        __shared__ float4 rsc[TILE_ROWS / 2 * 8], xsc[32 * CG];
        gemm_q4_k<CG, false>(wq, xt, rsc, xsc, w, xq, xd, xs, y, rows, cols, n, block, 0);
    } else {
        __shared__ float2 rsc[TILE_ROWS / 2 * 2 * SCALE_HALVES(Format)], xsc[32 * CG];
        gemm_leveled<CG, false, Format>(wq, xt, rsc, xsc, w, xq, xd, y, rows, cols, n, block, 0);
    }
}

#define FEW_GROUPED(NAME, BODY) FEW_GROUPED_AS(NAME, BODY, s8)
FEW_GROUPED(grouped_q4_k, grouped_k<4>)
FEW_GROUPED(grouped_q6_k, grouped_k<6>)
#ifdef UNEVEN
FEW_GROUPED(grouped_iq4_nl, grouped_k<20>)
FEW_GROUPED(grouped_iq4_xs, grouped_k<23>)
FEW_GROUPED(grouped_nvfp4, grouped_k<40>)
#endif
#ifdef CODEBOOK
FEW_GROUPED(grouped_iq2_xxs, grouped_k<16>)
FEW_GROUPED(grouped_iq2_xs, grouped_k<17>)
FEW_GROUPED(grouped_iq3_xxs, grouped_k<18>)
FEW_GROUPED(grouped_iq3_s, grouped_k<21>)
FEW_GROUPED(grouped_iq2_s, grouped_k<22>)
FEW_GROUPED(grouped_iq1_m, grouped_k<29>)
#endif
FEW_GROUPED(few_q4_k_i8_grouped, few_q4_k<false>)
FEW_GROUPED(few_q4_k_i8_grouped_t2, few_q4_k_many<2>)
FEW_GROUPED(few_q4_k_i8_grouped_t4, few_q4_k_many<4>)
FEW_GROUPED(few_q5_k_i8_grouped, few_q4_k<true>)
FEW_GROUPED(few_q5_k_i8_grouped_t2, few_q5_k_many<2>)
FEW_GROUPED(few_q5_k_i8_grouped_t4, few_q5_k_many<4>)
FEW_GROUPED(few_q6_k_i8_grouped, few_q6_k)
FEW_GROUPED(few_q6_k_i8_grouped_t2, few_q6_k_many<2>)
FEW_GROUPED(few_q6_k_i8_grouped_t4, few_q6_k_many<4>)
FEW_GROUPED(few_q4_0_i8_grouped, few_q4_0<1>)
FEW_GROUPED(few_q4_0_i8_grouped_t2, few_q4_0<2>)
FEW_GROUPED(few_q4_0_i8_grouped_t4, few_q4_0<4>)
#ifdef UNEVEN
FEW_GROUPED(few_iq4_nl_i8_grouped, few_iq4_nl<1>)
FEW_GROUPED(few_iq4_nl_i8_grouped_t2, few_iq4_nl<2>)
FEW_GROUPED(few_iq4_nl_i8_grouped_t4, few_iq4_nl<4>)
FEW_GROUPED(few_iq4_xs_i8_grouped, few_iq4_xs<1>)
FEW_GROUPED(few_iq4_xs_i8_grouped_t2, few_iq4_xs<2>)
FEW_GROUPED(few_iq4_xs_i8_grouped_t4, few_iq4_xs<4>)
FEW_GROUPED(few_nvfp4_i8_grouped, few_nvfp4<1>)
FEW_GROUPED(few_nvfp4_i8_grouped_t2, few_nvfp4<2>)
FEW_GROUPED(few_nvfp4_i8_grouped_t4, few_nvfp4<4>)
#endif
#ifdef CODEBOOK
FEW_GROUPED(few_iq2_xxs_i8_grouped, few_iq2_xxs<1>)
FEW_GROUPED(few_iq2_xxs_i8_grouped_t2, few_iq2_xxs<2>)
FEW_GROUPED(few_iq2_xxs_i8_grouped_t4, few_iq2_xxs<4>)
FEW_GROUPED(few_iq2_xs_i8_grouped, few_iq2_xs<1>)
FEW_GROUPED(few_iq2_xs_i8_grouped_t2, few_iq2_xs<2>)
FEW_GROUPED(few_iq2_xs_i8_grouped_t4, few_iq2_xs<4>)
FEW_GROUPED(few_iq3_xxs_i8_grouped, few_iq3_xxs<1>)
FEW_GROUPED(few_iq3_xxs_i8_grouped_t2, few_iq3_xxs<2>)
FEW_GROUPED(few_iq3_xxs_i8_grouped_t4, few_iq3_xxs<4>)
FEW_GROUPED(few_iq3_s_i8_grouped, few_iq3_s<1>)
FEW_GROUPED(few_iq3_s_i8_grouped_t2, few_iq3_s<2>)
FEW_GROUPED(few_iq3_s_i8_grouped_t4, few_iq3_s<4>)
FEW_GROUPED(few_iq2_s_i8_grouped, few_iq2_s<1>)
FEW_GROUPED(few_iq2_s_i8_grouped_t2, few_iq2_s<2>)
FEW_GROUPED(few_iq2_s_i8_grouped_t4, few_iq2_s<4>)
FEW_GROUPED(few_iq1_m_i8_grouped, few_iq1_m<1>)
FEW_GROUPED(few_iq1_m_i8_grouped_t2, few_iq1_m<2>)
FEW_GROUPED(few_iq1_m_i8_grouped_t4, few_iq1_m<4>)
#endif

// Float16 weights, with the input rows as float16 too: the instruction for float16, which
// adds to float32 sums. Of each 32 columns a lane has the eight 8t .. 8t+7 of its rows and of
// its input row, and two instructions take four of them each. The warps of a tile take
// stretches of 32 columns in turn.
__device__ __forceinline__ void mma_half(float* d, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <int NT>
__device__ __forceinline__ void few_half(const __half* w, const __half* xh, float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    FEW_PROLOGUE(NT)
    const __half* rowA = w + (size_t)rA * cols + 8 * t;
    const __half* rowB = w + (size_t)rB * cols + 8 * t;
    for (int at = 32 * (warp % shared); live && at < cols; at += 32 * shared) {
        const uint4 a = *reinterpret_cast<const uint4*>(rowA + at);
        const uint4 b = *reinterpret_cast<const uint4*>(rowB + at);
        const unsigned a1[4] = {a.x, b.x, a.y, b.y}, a2[4] = {a.z, b.z, a.w, b.w};
        for (int k = 0; k < NT; k++) {
            if (8 * k >= n) continue; // a tile of inputs that the batch does not have
            // (All lanes of a warp take part in the instruction: a lane without an input row has zeros.)
            const int in = 8 * k + g;
            const uint4 v = in < n ? *reinterpret_cast<const uint4*>(xh + (size_t)in * cols + 8 * t + at) : make_uint4(0, 0, 0, 0);
            const unsigned b1[2] = {v.x, v.y}, b2[2] = {v.z, v.w};
            mma_half(acc[k], a1, b1);
            mma_half(acc[k], a2, b2);
        }
    }
    FEW_EPILOGUE(NT)
}

#define FEW_HALF_ENTRY(NAME, NT)                                                                         \
    extern "C" __global__ void NAME(const __half* w, const __half* xh, float* y, int rows, int cols, int n, int adding, int shared) { \
        few_half<NT>(w, xh, y, rows, cols, n, adding != 0, shared, blockIdx.x);                          \
    }

FEW_HALF_ENTRY(few_f16, 1)
FEW_HALF_ENTRY(few_f16_t2, 2)
FEW_HALF_ENTRY(few_f16_t4, 4)
