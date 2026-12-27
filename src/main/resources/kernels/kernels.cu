#include "mxfp4.cuh"
#ifdef CODEBOOK
#include "iq.cuh"
#endif
// CUDA kernels of the scallama inference engine. Compiled at start-up with NVRTC.
//
// Conventions
//  - Activations are row-major float32.
//  - Weight matrices are [rows x cols] in their GGUF storage format; the layouts mirror
//    scallama.gguf.Dequant, which is the reference implementation.
//  - matmul kernels use one warp per (weight row, input row) pair and ROWS warps per block:
//    grid = (ceil(rows / ROWS), n), block = 32 * ROWS.
//
// The quantized formats and the 8-bit activation scheme are those defined by ggml and
// llama.cpp (MIT License); see NOTICE.

#define ROWS 8

#include "i8_rows.cuh"

// Shared prologue of the matmul kernels: which weight row and input row this warp computes.
#define MATMUL_PROLOGUE                                        \
    const int lane = threadIdx.x % WARP;                       \
    const int r = blockIdx.x * ROWS + threadIdx.x / WARP;      \
    if (r >= rows) return;                                     \
    const float* xt = x + (size_t)blockIdx.y * cols;           \
    float s = 0.0f;

#define MATMUL_EPILOGUE                                        \
    s = warp_sum(s);                                           \
    if (lane == 0) y[(size_t)blockIdx.y * rows + r] = s;

extern "C" __global__ void matmul_f32(const float* w, const float* x, float* y, int rows, int cols) {
    MATMUL_PROLOGUE
    const float* wr = w + (size_t)r * cols;
    for (int i = lane; i < cols; i += WARP) s += wr[i] * xt[i];
    MATMUL_EPILOGUE
}

// Little-endian FP16 load from any byte address.
__device__ __forceinline__ float f16_value(const u8* p) {
    const unsigned short bits = ((size_t)p & 1) ? (unsigned short)(p[0] | (p[1] << 8))
                                                : *reinterpret_cast<const unsigned short*>(p);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float gemm_value(const void* p, size_t i, int halfInputs) {
    return halfInputs ? f16_value(static_cast<const u8*>(p) + 2 * i) : static_cast<const float*>(p)[i];
}

// Column-major C = scale * op(A) * B. Only beta = 0 can be retried after a
// failed library call, as C may already have been written. Each block of 256
// threads covers a 16 x 16 tile. Grid y selects the product in a pointer batch.
extern "C" __global__ void fallback_gemm(const void* a, const void* b, void* c, int m, int n, int k,
                                         int lda, int ldb, int ldc, float scale, int transposeA,
                                         int halfInputs, int batched) {
    const size_t rows = m, cols = n, depth = scale == 0.0f ? 0 : k;
    if (batched && depth) {
        a = static_cast<const void* const*>(a)[blockIdx.y];
        b = static_cast<const void* const*>(b)[blockIdx.y];
    }
    float* out = batched ? static_cast<float* const*>(c)[blockIdx.y] : static_cast<float*>(c);
    constexpr int side = 16;
    __shared__ float left[side][side + 1], right[side][side];
    const int x = threadIdx.x % side, y = threadIdx.x / side;
    const size_t rowTiles = (rows + side - 1) / side;
    const size_t tiles = rowTiles * ((cols + side - 1) / side);
    for (size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const size_t first = (tile % rowTiles) * side;
        const size_t row = first + x, col = (tile / rowTiles) * side + y;
        float sum = 0.0f;
        for (size_t p = 0; p < depth; p += side) {
            // Read consecutive elements in either layout and transpose in shared memory.
            if (transposeA) {
                const size_t r = first + y;
                left[x][y] = r < rows && p + x < depth ? gemm_value(a, r * lda + p + x, halfInputs) : 0.0f;
            } else {
                left[y][x] = row < rows && p + y < depth ? gemm_value(a, (p + y) * lda + row, halfInputs) : 0.0f;
            }
            right[y][x] = col < cols && p + x < depth ? gemm_value(b, col * ldb + p + x, halfInputs) : 0.0f;
            __syncthreads();
            for (int i = 0; i < side; i++) sum = fmaf(left[i][x], right[y][i], sum);
            __syncthreads();
        }
        if (row < rows && col < cols) out[col * ldc + row] = depth ? scale * sum : 0.0f;
    }
}

// Pack weights and activations with the same limits as saturated(). A finite
// value that rounds to infinity would poison even a product with zero.
// The paired min and max instructions preserve NaNs on both lanes.
__device__ __forceinline__ unsigned pack2_sat(float a, float b) {
#if __CUDA_ARCH__ >= 800
    const __half2 hi = __float2half2_rn(65504.0f);
    const __half2 lo = __float2half2_rn(-65504.0f);
    const __half2_raw pair = __hmin2_nan(hi, __hmax2_nan(lo, __floats2half2_rn(a, b)));
    return (unsigned)pair.x | ((unsigned)pair.y << 16);
#else
    return (unsigned)__half_as_ushort(saturated(a)) | ((unsigned)__half_as_ushort(saturated(b)) << 16);
#endif
}

__device__ __forceinline__ uint2 pack4_sat(float a, float b, float c, float d) {
    return make_uint2(pack2_sat(a, b), pack2_sat(c, d));
}

__device__ __forceinline__ uint4 pack8_sat(const float (&v)[8]) {
    return make_uint4(pack2_sat(v[0], v[1]), pack2_sat(v[2], v[3]),
                      pack2_sat(v[4], v[5]), pack2_sat(v[6], v[7]));
}

// When the row width is a multiple of 8 and both pointers are 16-byte aligned, a lane loads 8
// weights at once; more bytes per request is what keeps the memory system busy.
extern "C" __global__ void matmul_f16(const __half* w, const float* x, float* y, int rows, int cols) {
    MATMUL_PROLOGUE
    const u8* wr = reinterpret_cast<const u8*>(w) + 2 * (size_t)r * cols;
    if (cols % 8 == 0 && (((size_t)wr | (size_t)xt) & 15) == 0) {
        for (int i = 8 * lane; i < cols; i += 8 * WARP) {
            const uint4 h = *reinterpret_cast<const uint4*>(wr + 2 * (size_t)i);
            const float4 xa = *reinterpret_cast<const float4*>(xt + i);
            const float4 xb = *reinterpret_cast<const float4*>(xt + i + 4);
            const unsigned hw[4] = {h.x, h.y, h.z, h.w};
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            for (int j = 0; j < 4; j++) {
                s += __half2float(__ushort_as_half((unsigned short)(hw[j] & 0xFFFF))) * xs[2 * j];
                s += __half2float(__ushort_as_half((unsigned short)(hw[j] >> 16))) * xs[2 * j + 1];
            }
        }
    } else {
        // Keep the same terms in each lane when an unaligned view prevents a vector load.
        const int width = cols % 8 == 0 ? 8 : 1;
        for (int i = width * lane; i < cols; i += width * WARP)
            for (int j = 0; j < width; ++j) s += f16_value(wr + 2 * (size_t)(i + j)) * xt[i + j];
    }
    MATMUL_EPILOGUE
}

#include "bf16_rows.cuh"

// Cards without the 8-bit and half-precision tiles: a warp reads a weight row once for
// N input rows (N = 2..8), so a few rows cost the weight traffic of one. Bit for bit
// the same product as matmul_f16 for each input row.
template <int N>
__device__ __forceinline__ void matmul_f16_rows(const __half* w, const float* x, float* y, int rows, int cols) {
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    const int r = blockIdx.x * ROWS + warp;
    if (r >= rows) return;
    const u8* wr = reinterpret_cast<const u8*>(w) + 2 * (size_t)r * cols;
    float s[N];
    for (int t = 0; t < N; t++) s[t] = 0.0f;
    if (cols % 8 == 0 && (((size_t)wr | (size_t)x) & 15) == 0) {
        for (int i = 8 * lane; i < cols; i += 8 * WARP) {
            const uint4 h = *reinterpret_cast<const uint4*>(wr + 2 * (size_t)i);
            const unsigned hw[4] = {h.x, h.y, h.z, h.w};
            float wv[8];
            for (int j = 0; j < 4; j++) {
                wv[2 * j]     = __half2float(__ushort_as_half((unsigned short)(hw[j] & 0xFFFF)));
                wv[2 * j + 1] = __half2float(__ushort_as_half((unsigned short)(hw[j] >> 16)));
            }
            for (int t = 0; t < N; t++) {
                const float* xt = x + (size_t)t * cols;
                const float4 xa = *reinterpret_cast<const float4*>(xt + i);
                const float4 xb = *reinterpret_cast<const float4*>(xt + i + 4);
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                for (int j = 0; j < 4; j++) {
                    s[t] += wv[2 * j] * xs[2 * j];
                    s[t] += wv[2 * j + 1] * xs[2 * j + 1];
                }
            }
        }
    } else if (cols % 8 == 0) {
        for (int i = 8 * lane; i < cols; i += 8 * WARP) {
            float wv[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wv[j] = f16_value(wr + 2 * (size_t)(i + j));
            for (int t = 0; t < N; t++) {
                const float* xt = x + (size_t)t * cols;
                #pragma unroll
                for (int j = 0; j < 8; ++j) s[t] += wv[j] * xt[i + j];
            }
        }
    } else {
        for (int i = lane; i < cols; i += WARP) {
            const float wv = f16_value(wr + 2 * (size_t)i);
            for (int t = 0; t < N; t++) {
                const float* xt = x + (size_t)t * cols;
                s[t] += wv * xt[i];
            }
        }
    }
    for (int t = 0; t < N; t++) {
        const float v = warp_sum(s[t]);
        if (lane == 0) y[(size_t)t * rows + r] = v;
    }
}

#define F16_ROWS_ENTRY(N_) \
extern "C" __global__ void matmul_f16_rows_n##N_(const __half* w, const float* x, float* y, int rows, int cols) { \
    matmul_f16_rows<N_>(w, x, y, rows, cols); \
}

F16_ROWS_ENTRY(2)
F16_ROWS_ENTRY(3)
F16_ROWS_ENTRY(4)
F16_ROWS_ENTRY(5)
F16_ROWS_ENTRY(6)
F16_ROWS_ENTRY(7)
F16_ROWS_ENTRY(8)

// block_q2_0 (18 bytes, 64 weights): half d; u8 qs[16], two bits per weight for -1, 0, 1, 2
extern "C" __global__ void matmul_q2_0(const u8* w, const float* x, float* y, int rows, int cols) {
    MATMUL_PROLOGUE
    const int nb = cols / 64;
    const u8* b = w + (size_t)r * nb * 18;
    for (int ib = 0; ib < nb; ib++, b += 18, xt += 64) {
        const float d = h2f(b);
        for (int half = 0; half < 2; half++) {
            const int i = 32 * half + lane;
            s += d * (float)(((b[2 + i / 4] >> (2 * (i % 4))) & 3) - 1) * xt[i];
        }
    }
    MATMUL_EPILOGUE
}

// block_q8_0 (34 bytes, 32 weights): half d; int8 qs[32]
extern "C" __global__ void matmul_q8_0(const u8* w, const float* x, float* y, int rows, int cols) {
    MATMUL_PROLOGUE
    const int nb = cols / 32;
    const u8* b = w + (size_t)r * nb * 34;
    for (int ib = 0; ib < nb; ib++, b += 34, xt += 32) {
        s += h2f(b) * (float)(s8)b[2 + lane] * xt[lane];
    }
    MATMUL_EPILOGUE
}

#include "quant_k_rows.cuh"

extern "C" __global__ void matmul_q4_k(const u8* w, const float* x, float* y, int rows, int cols) {
    matmul_k_rows<4, 1, 1>(w, x, y, rows, cols, gridDim.y);
}

extern "C" __global__ void matmul_q4_k_pairs(const u8* w, const float* x, float* y, int rows, int cols, int n) {
    matmul_k_rows<4, 2, 4>(w, x, y, rows, cols, n);
}

// block_q5_K (176 bytes, 256 weights): half d; half dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]
extern "C" __global__ void matmul_q5_k(const u8* w, const float* x, float* y, int rows, int cols) {
    MATMUL_PROLOGUE
    const int nb = cols / 256;
    const u8* b = w + (size_t)r * nb * 176;
    for (int ib = 0; ib < nb; ib++, b += 176, xt += 256) {
        const float d = h2f(b), dmin = h2f(b + 2);
        const u8* sc = b + 4;
        const u8 h = b[16 + lane];
        const u8* qs = b + 48;
        for (int g = 0; g < 4; g++) {
            float s1, m1, s2, m2;
            scale_min_k4(sc, 2 * g, s1, m1);
            scale_min_k4(sc, 2 * g + 1, s2, m2);
            const u8 q = qs[32 * g + lane];
            const int q1 = (q & 0xF) + ((h >> (2 * g)) & 1) * 16;
            const int q2 = (q >> 4) + ((h >> (2 * g + 1)) & 1) * 16;
            s += (d * s1 * (float)q1 - dmin * m1) * xt[64 * g + lane];
            s += (d * s2 * (float)q2 - dmin * m2) * xt[64 * g + 32 + lane];
        }
    }
    MATMUL_EPILOGUE
}

extern "C" __global__ void matmul_q6_k(const u8* w, const float* x, float* y, int rows, int cols) {
    matmul_k_rows<6, 1, 1>(w, x, y, rows, cols, gridDim.y);
}

extern "C" __global__ void matmul_q6_k_pairs(const u8* w, const float* x, float* y, int rows, int cols, int n) {
    matmul_k_rows<6, 2, 4>(w, x, y, rows, cols, n);
}

// ---------------------------------------------------------------------------------------------
extern "C" __global__ void matmul_mxfp4(const u8* w, const float* x, float* y, int rows, int cols) {
    matmul_k_rows<39, 1, 1>(w, x, y, rows, cols, gridDim.y);
}

extern "C" __global__ void matmul_mxfp4_pairs(const u8* w, const float* x, float* y, int rows, int cols, int n) {
    matmul_k_rows<39, 2, 4>(w, x, y, rows, cols, n);
}

// block_q4_0 (18 bytes, 32 weights): half d; u8 qs[16], as MXFP4 is laid out (mxfp4.cuh).
extern "C" __global__ void matmul_q4_0(const u8* w, const float* x, float* y, int rows, int cols) {
    matmul_k_rows<2, 1, 1>(w, x, y, rows, cols, gridDim.y);
}

extern "C" __global__ void matmul_q4_0_pairs(const u8* w, const float* x, float* y, int rows, int cols, int n) {
    matmul_k_rows<2, 2, 4>(w, x, y, rows, cols, n);
}

// IQ4_NL, IQ4_XS and NVFP4 (UNEVEN, mxfp4.cuh) and the codebook formats (CODEBOOK, iq.cuh). The
// entry points of either group are compiled only for a model with such weights (`Kernels.added`):
// a start without the cached kernels waits for this file.
#ifdef UNEVEN
extern "C" __global__ void matmul_iq4_nl(const u8* w, const float* x, float* y, int rows, int cols) {
    matmul_k_rows<20, 1, 1>(w, x, y, rows, cols, gridDim.y);
}

extern "C" __global__ void matmul_iq4_xs(const u8* w, const float* x, float* y, int rows, int cols) {
    matmul_k_rows<23, 1, 1>(w, x, y, rows, cols, gridDim.y);
}

extern "C" __global__ void matmul_nvfp4(const u8* w, const float* x, float* y, int rows, int cols) {
    matmul_k_rows<40, 1, 1>(w, x, y, rows, cols, gridDim.y);
}
#endif
#ifdef CODEBOOK
extern "C" __global__ void matmul_iq2_xxs(const u8* w, const float* x, float* y, int rows, int cols) {
    matmul_k_rows<16, 1, 1>(w, x, y, rows, cols, gridDim.y);
}

extern "C" __global__ void matmul_iq2_xs(const u8* w, const float* x, float* y, int rows, int cols) {
    matmul_k_rows<17, 1, 1>(w, x, y, rows, cols, gridDim.y);
}

extern "C" __global__ void matmul_iq3_xxs(const u8* w, const float* x, float* y, int rows, int cols) {
    matmul_k_rows<18, 1, 1>(w, x, y, rows, cols, gridDim.y);
}

extern "C" __global__ void matmul_iq3_s(const u8* w, const float* x, float* y, int rows, int cols) {
    matmul_k_rows<21, 1, 1>(w, x, y, rows, cols, gridDim.y);
}

extern "C" __global__ void matmul_iq2_s(const u8* w, const float* x, float* y, int rows, int cols) {
    matmul_k_rows<22, 1, 1>(w, x, y, rows, cols, gridDim.y);
}

extern "C" __global__ void matmul_iq1_m(const u8* w, const float* x, float* y, int rows, int cols) {
    matmul_k_rows<29, 1, 1>(w, x, y, rows, cols, gridDim.y);
}
#endif

// ---------------------------------------------------------------------------------------------
// A group of 32 shares one scale. Normally the input uses signed bytes and dp4a.
// For sensitive dense Q4_K/Q6_K models use signed shorts and two dp2a per four
// weights. All writers of a row in this module use the same code width.
// ---------------------------------------------------------------------------------------------

#include "quantize_rows.cuh"

#ifdef WIDE_INPUT
#define QUANTIZE_ROWS quantize_i16
#else
#define QUANTIZE_ROWS quantize_i8
#endif
extern "C" __global__ void QUANTIZE_ROWS(const float* x, RowCode* xq, float* xd, float* xs, int cols) {
    const int lane = threadIdx.x % WARP;
    const int group = blockIdx.x * ROWS + threadIdx.x / WARP;
    if (group * WARP >= cols) return;
    const size_t t = blockIdx.y;
    const int at = group * WARP + lane;
    quantize_group(x[t * cols + at], t, at, cols, xq, xd, xs);
}
#undef QUANTIZE_ROWS

// The integer kernels multiply one weight row with up to NMAX input rows per pass, reading the
// weights once. A few rows at a time is what verifying drafted tokens and decoding several
// sequences need, and decoding is bound by weight traffic, so the extra rows are cheap.
// Each kernel is a template on its row capacity N, with an entry point for every N up to NMAX.
//
// A weight row belongs to `shared` warps, which take its blocks in turn (`within` is a thread's
// place among the threads of its row), and a block of the grid holds blockDim.x / WARP / shared
// rows: grid = ceil(rows / that). With as many warps as take a wide row in one step, no thread
// loads twice, and the card then reads a tenth more a second than with a warp that walks the
// row alone; a narrow row is one warp's anyway. The warps of a row add up through shared memory.
// `block` is the block's number among those of its matrix.
#define NMAX 8

#include "i8_stock.cuh"
#include "low_k.cuh"

#include "q4_single.cuh"

// Multi-input rows use their original FP32 product. The separately named stock
// singleton uses the same body and can be selected without changing a row plan.
template <int N>
__device__ __forceinline__ void q4_k_i8(const u8* w, const s8* xq, const float* xd, const float* xs,
                                        float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    q4_stock_i8<N>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
}

template <>
__device__ __forceinline__ void q4_k_i8<1>(const u8* w, const s8* xq, const float* xd, const float*,
                                           float* y, int rows, int cols, int, bool adding, int shared, int block) {
    q4_single_row<false>(w, xq, xd, y, rows, cols, adding, shared, block);
}

template <int N, typename Code>
__device__ __forceinline__ void q4_groups_i8(const u8* w, const Code* xq, const float* xd, const float*,
                                             float* y, int rows, int cols, int, bool adding, int shared, int block) {
    static_assert(N == 1, "one input row");
    q4_single_row<true>(w, xq, xd, y, rows, cols, adding, shared, block);
}

// Q5_K: same lane layout as q4_stock_i8, 8 lanes per 256-weight (176-byte) block. Each lane reads
// 16 bytes of qh (bit 4 of 32 weights) and 16 bytes of qs (bits 0..3) as aligned uint4s, combines
// them into 5-bit unsigned integers (0..31, exact in signed DP4A/DP2A), and multiplies each 16-input half.
template <int N, typename Code>
__device__ __forceinline__ void q5_k_i8(const u8* w, const Code* xq, const float* xd, const float* xs,
                                        float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    MATMUL_I8_PROLOGUE
    const int nb = cols / 256;
    const u8* row = w + (size_t)r * nb * 176;
    const int c = within % 8, g = c / 2;
    const int xo = 64 * g + 16 * (c % 2);
    const unsigned M = 0x0F0F0F0Fu;
    const unsigned B = 0x01010101u;
    const int sh0 = 2 * g, sh1 = 2 * g + 1;
    for (int ib = within / 8; live && ib < nb; ib += 4 * shared) {
        const u8* b = row + (size_t)ib * 176;
        const uint4 h = *reinterpret_cast<const uint4*>(b + 16 + 16 * (c % 2));
        const uint4 q = *reinterpret_cast<const uint4*>(b + 48 + 16 * c);
        const float d = h2f(b), dmin = h2f(b + 2);
        float s1, m1, s2, m2;
        scale_min_k4(b + 4, 2 * g, s1, m1);
        scale_min_k4(b + 4, 2 * g + 1, s2, m2);
        const float ds1 = d * s1, ds2 = d * s2, om1 = dmin * m1, om2 = dmin * m2;
        const uint4 lo = make_uint4(
            (q.x & M) | (((h.x >> sh0) & B) << 4),
            (q.y & M) | (((h.y >> sh0) & B) << 4),
            (q.z & M) | (((h.z >> sh0) & B) << 4),
            (q.w & M) | (((h.w >> sh0) & B) << 4)
        );
        const uint4 hi = make_uint4(
            ((q.x >> 4) & M) | (((h.x >> sh1) & B) << 4),
            ((q.y >> 4) & M) | (((h.y >> sh1) & B) << 4),
            ((q.z >> 4) & M) | (((h.z >> sh1) & B) << 4),
            ((q.w >> 4) & M) | (((h.w >> sh1) & B) << 4)
        );
        const int G = 8 * ib + 2 * g;
        for (int t = 0; t < n; t++) {
            const Code* xqt = xq + (size_t)t * cols + 256 * ib + xo;
            const int ia = dot16_bytes(lo, xqt);
            const int jb = dot16_bytes(hi, xqt + 32);
            const float* dx = xd + (size_t)t * groups + G;
            float acc = ds1 * (float)ia * dx[0] + ds2 * (float)jb * dx[1];
            if (c % 2 == 0) {
                const float* sx = xs + (size_t)t * groups + G;
                acc -= om1 * sx[0] + om2 * sx[1];
            }
            s[t] += acc;
        }
    }
    MATMUL_I8_EPILOGUE
}

#include "q6_single.cuh"

// Multi-input rows use their original FP32 product. The separately named stock
// singleton uses the same body: the standard family's one-row product, in float32.
template <int N>
__device__ __forceinline__ void q6_k_i8(const u8* w, const s8* xq, const float* xd, const float* xs,
                                        float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    q6_stock_i8<N>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
}

template <>
__device__ __forceinline__ void q6_k_i8<1>(const u8* w, const s8* xq, const float* xd, const float*,
                                           float* y, int rows, int cols, int, bool adding, int shared, int block) {
    q6_single<false>(w, xq, xd, y, rows, cols, adding, shared, block);
}

template <int N, typename Code>
__device__ __forceinline__ void q6_groups_i8(const u8* w, const Code* xq, const float* xd, const float*,
                                             float* y, int rows, int cols, int, bool adding, int shared, int block) {
    static_assert(N == 1, "one input row");
    q6_single<true>(w, xq, xd, y, rows, cols, adding, shared, block);
}

// Q8_0: a block is a scale and 32 weights of 8 bits, which is one group of the input. A lane
// takes half a block, sixteen weights in four words, so a warp reads sixteen blocks at a time.
// Blocks are 34 bytes long and start at even addresses only.
template <int N, typename Code>
__device__ __forceinline__ void q8_0_i8(const u8* w, const Code* xq, const float* xd, const float*,
                                        float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    MATMUL_I8_PROLOGUE
    const u8* row = w + (size_t)r * groups * 34;
    const int part = 16 * (within % 2);
    for (int ib = within / 2; live && ib < groups; ib += WARP / 2 * shared) {
        const u8* b = row + (size_t)ib * 34;
        const float d = h2f(b);
        const u8* first = b + 2 + part;
        const uint4 bytes = make_uint4(load32(first), load32(first + 4), load32(first + 8), load32(first + 12));
        for (int t = 0; t < n; t++) {
            const int sum = dot16_bytes(bytes, xq + (size_t)t * cols + 32 * ib + part);
            s[t] += d * (float)sum * xd[(size_t)t * groups + ib];
        }
    }
    MATMUL_I8_EPILOGUE
}

// Q2_0: a block is a scale and 64 weights of two bits, two groups of the input. A lane takes
// half a block, 32 weights (one input group) in eight bytes, so a warp reads sixteen blocks at a
// time and loads the quantized inputs as two aligned int4 vectors.
template <int N>
__device__ __forceinline__ void q2_0_i8(const u8* w, const s8* xq, const float* xd, const float*,
                                        float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    MATMUL_I8_PROLOGUE
    const int nb = cols / 64;
    const u8* row = w + (size_t)r * nb * 18;
    const int part = within & 1;
    const bool aligned2 = (((size_t)w & 1) == 0);
    for (int ib = within >> 1; live && ib < nb; ib += (WARP / 2) * shared) {
        const u8* b = row + (size_t)ib * 18;
        const float d = aligned2 ? h2f(b) : __half2float(__ushort_as_half((unsigned short)(b[0] | (b[1] << 8))));
        const u8* p = b + 2 + 8 * part;
        unsigned pk0, pk1;
        if (aligned2 && (part == 0 || ib + 1 < nb)) {
            const size_t paddr = (size_t)p;
            const unsigned sh = (unsigned)(paddr & 3) * 8;
            const unsigned* pa = reinterpret_cast<const unsigned*>(paddr & ~(size_t)3);
            const unsigned u0 = pa[0], u1 = pa[1], u2 = pa[2];
            pk0 = __funnelshift_r(u0, u1, sh);
            pk1 = __funnelshift_r(u1, u2, sh);
        } else {
            pk0 = load32_bytes(p);
            pk1 = load32_bytes(p + 4);
        }
        const int w0 = (int)q2_bytes(pk0 & 0xffu), w1 = (int)q2_bytes((pk0 >> 8) & 0xffu);
        const int w2 = (int)q2_bytes((pk0 >> 16) & 0xffu), w3 = (int)q2_bytes(pk0 >> 24);
        const int w4 = (int)q2_bytes(pk1 & 0xffu), w5 = (int)q2_bytes((pk1 >> 8) & 0xffu);
        const int w6 = (int)q2_bytes((pk1 >> 16) & 0xffu), w7 = (int)q2_bytes(pk1 >> 24);
        #pragma unroll
        for (int t = 0; t < N; t++) {
            if (t >= n) break;
            const s8* xp = xq + (size_t)t * cols + 64 * ib + 32 * part;
            const int4 xa = *reinterpret_cast<const int4*>(xp);
            const int4 xb = *reinterpret_cast<const int4*>(xp + 16);
            int sum = dot4_i8(w0, xa.x, 0);
            sum = dot4_i8(w1, xa.y, sum);
            sum = dot4_i8(w2, xa.z, sum);
            sum = dot4_i8(w3, xa.w, sum);
            sum = dot4_i8(w4, xb.x, sum);
            sum = dot4_i8(w5, xb.y, sum);
            sum = dot4_i8(w6, xb.z, sum);
            sum = dot4_i8(w7, xb.w, sum);
            s[t] += d * (float)sum * xd[(size_t)t * groups + 2 * ib + part];
        }
    }
    MATMUL_I8_EPILOGUE
}

// MXFP4, Q4_0 and IQ4_NL (NIB 39, 2 and 20, mxfp4.cuh): a block is a scale and 32 weights of four bits, one
// group of the input. One lane owns one whole block (32 blocks per warp), loading both scale and
// 16 quant bytes in five aligned 32-bit loads. The input occupies two or four int4s.
// A lane's terms of a row, added to s. Extreme scales are rare: the loop that is not CAREFUL only
// notes whether it met one, and the lane then sums its terms again with those in FP64. A branch to
// FP64 inside the loop halved gpt-oss:20b's decode on an RTX A4000 (docs/performance.md).
template<int NIB, bool CAREFUL, int N, typename Code>
__device__ __forceinline__ bool nib_i8_terms(float (&s)[N], const u8* w, const Code* xq, const float* xd,
                                             int r, int cols, int groups, int n, int within, int shared, bool live) {
    const u8* row = w + (size_t)r * groups * nib_size<NIB>();
    const bool aligned2 = (NIB == 39) || (((size_t)w & 1) == 0);
    float most = 0.0f, least = __int_as_float(0x7f800000); // of |combined|: the limits are looked at once, after the loop
    for (int ib = within; live && ib < groups; ib += WARP * shared) {
        const u8* b = row + (size_t)ib * nib_size<NIB>();
        const bool safe = (ib > 0 || (((size_t)b & 3) == 0)) && (ib + 1 < groups);
        float scale;
        unsigned pk[4];
        nib_load_block<NIB>(b, aligned2, safe, scale, pk);
        const uint4 lo = nib_sixteen<NIB>(pk, 0), hi = nib_sixteen<NIB>(pk, 1);
        #pragma unroll
        for (int t = 0; t < N; ++t) {
            if (t >= n) break;
            const Code* xp = xq + (size_t)t * cols + ib * 32;
            const int dot = dot16_bytes(lo, xp) + dot16_bytes(hi, xp + 16);
            if constexpr (NIB == 39) {
                const float d = xd[(size_t)t * groups + ib], combined = scale * d;
                if (CAREFUL && mx_scales_at_limits(combined, d))
                    s[t] = (float)fma((double)scale * d, (double)dot, (double)s[t]);
                else s[t] = fmaf(combined, (float)dot, s[t]);
                if (!CAREFUL) {
                    const float ac = fabsf(combined);
                    most = fmaxf(most, ac);
                    least = fminf(least, d == 0.0f ? 1.0f : ac);
                }
            } else s[t] += scale * (float)dot * xd[(size_t)t * groups + ib];
        }
    }
    return isinf(most) || least <= 0x1p-126f;
}

template<int NIB, int N, typename Code>
__device__ __forceinline__ void nib_i8(const u8* w, const Code* xq, const float* xd, const float*,
                                       float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    MATMUL_I8_PROLOGUE
    if (nib_i8_terms<NIB, false>(s, w, xq, xd, r, cols, groups, n, within, shared, live)) {
        for (int t = 0; t < N; t++) s[t] = 0.0f;
        nib_i8_terms<NIB, true>(s, w, xq, xd, r, cols, groups, n, within, shared, live);
    }
    MATMUL_I8_EPILOGUE
}

template<int N>
__device__ __forceinline__ void mxfp4_i8(const u8* w, const s8* xq, const float* xd, const float* xs,
                                         float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    nib_i8<39, N>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
}

template<int N, typename Code>
__device__ __forceinline__ void q4_0_i8(const u8* w, const Code* xq, const float* xd, const float* xs,
                                        float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    nib_i8<2, N>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
}

template<int N, typename Code>
__device__ __forceinline__ void iq4_nl_i8(const u8* w, const Code* xq, const float* xd, const float* xs,
                                          float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    nib_i8<20, N>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
}

// IQ4_XS: eight lanes take a block, a lane one group of 32 weights with the scales of all eight.
// Blocks start at multiples of eight bytes.
template<int N, typename Code>
__device__ __forceinline__ void iq4_xs_i8(const u8* w, const Code* xq, const float* xd, const float*,
                                          float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    MATMUL_I8_PROLOGUE
    const int nb = cols / 256;
    const u8* row = w + (size_t)r * nb * 136;
    const int g = within % 8;
    for (int ib = within / 8; live && ib < nb; ib += 4 * shared) {
        const uint2* b = reinterpret_cast<const uint2*>(row + (size_t)ib * 136);
        const uint2 head = b[0], p = b[1 + 2 * g], q = b[2 + 2 * g];
        const uint2 a = uneven_levels(p.x), c = uneven_levels(p.y), e = uneven_levels(q.x), f = uneven_levels(q.y);
        const uint4 lo = make_uint4(a.x, c.x, e.x, f.x), hi = make_uint4(a.y, c.y, e.y, f.y);
        const float d = xs_scale(head, g);
        #pragma unroll
        for (int t = 0; t < N; t++) {
            if (t >= n) break;
            const Code* x = xq + (size_t)t * cols + 256 * ib + 32 * g;
            const int dot = dot16_bytes(lo, x) + dot16_bytes(hi, x + 16);
            s[t] += d * (float)dot * xd[(size_t)t * groups + 8 * ib + g];
        }
    }
    MATMUL_I8_EPILOGUE
}

// NVFP4: a lane takes 32 weights, one group of the input, which are two runs of sixteen with a
// scale each.
template<int N, typename Code>
__device__ __forceinline__ void nvfp4_i8(const u8* w, const Code* xq, const float* xd, const float*,
                                         float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    MATMUL_I8_PROLOGUE
    const size_t first = (size_t)r * groups;
    const float factor = nvfp4_factor(w);
    for (int ib = within; live && ib < groups; ib += WARP * shared) {
        const unsigned* codes = nvfp4_codes(w, first + ib);
        const float2 d = nvfp4_scales(w, first + ib, factor);
        const uint4 a = nvfp4_levels(codes), b = nvfp4_levels(codes + 2);
        #pragma unroll
        for (int t = 0; t < N; t++) {
            if (t >= n) break;
            const Code* x = xq + (size_t)t * cols + 32 * ib;
            s[t] += (d.x * (float)dot16_bytes(a, x) + d.y * (float)dot16_bytes(b, x + 16)) * xd[(size_t)t * groups + ib];
        }
    }
    MATMUL_I8_EPILOGUE
}

// The codebook formats (iq.cuh): eight lanes take a block, a lane one group of 32 weights.
template<int FMT, int N, typename Code>
__device__ __forceinline__ void iq_i8(const u8* w, const Code* xq, const float* xd, const float*,
                                      float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    MATMUL_I8_PROLOGUE
    const int nb = cols / 256;
    const u8* row = w + (size_t)r * nb * IqTraits<FMT>::bytes;
    const int g = within % 8;
    for (int ib = within / 8; live && ib < nb; ib += 4 * shared) {
        const u8* b = row + (size_t)ib * IqTraits<FMT>::bytes;
        const IqCodes c = iq_codes<FMT>(b, g);
        const float2 d = iq_scales<FMT>(b, c);
        const uint4 lo = iq_half_group<FMT>(c, 0), hi = iq_half_group<FMT>(c, 1);
        #pragma unroll
        for (int t = 0; t < N; t++) {
            if (t >= n) break;
            const Code* x = xq + (size_t)t * cols + 256 * ib + 32 * g;
            const int first = dot16_bytes(lo, x), second = dot16_bytes(hi, x + 16);
            const float scale = xd[(size_t)t * groups + 8 * ib + g];
            if constexpr (IqTraits<FMT>::halves == 2) s[t] += (d.x * (float)first + d.y * (float)second) * scale;
            else s[t] += d.x * (float)(first + second) * scale;
        }
    }
    MATMUL_I8_EPILOGUE
}

#define IQ_ROW(BODY, FMT) \
template<int N, typename Code> \
__device__ __forceinline__ void BODY(const u8* w, const Code* xq, const float* xd, const float* xs, \
                                     float* y, int rows, int cols, int n, bool adding, int shared, int block) { \
    iq_i8<FMT, N>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block); \
}
IQ_ROW(iq2_xxs_i8, 16)
IQ_ROW(iq2_xs_i8, 17)
IQ_ROW(iq3_xxs_i8, 18)
IQ_ROW(iq3_s_i8, 21)
IQ_ROW(iq2_s_i8, 22)
IQ_ROW(iq1_m_i8, 29)
#undef IQ_ROW

// Only instantiate the row and expert products that read this module's input width.
// Each has one entry point per number of input rows (i8_rows.cuh).
#define I8_ENTRY_POINTS(NAME)                                                           \
    I8_FOR_ROWS(NAME, 1) I8_FOR_ROWS(NAME, 2) I8_FOR_ROWS(NAME, 3) I8_FOR_ROWS(NAME, 4) \
    I8_FOR_ROWS(NAME, 5) I8_FOR_ROWS(NAME, 6) I8_FOR_ROWS(NAME, 7) I8_FOR_ROWS(NAME, 8)

#ifdef WIDE_INPUT
// Four lanes share a Q4_0 block for several 16-bit inputs. A lane
// decodes eight adjacent levels once, then reads one int4 per input.
// For one input retain the existing reduction and its rounding.
template<int N>
__device__ __forceinline__ void q4_0_i16(const u8* w, const short* xq, const float* xd, const float* xs,
                                        float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    if constexpr (N == 1) {
        q4_0_i8<N>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
        return;
    }
    MATMUL_I8_PROLOGUE
    const u8* row = w + (size_t)r * groups * 18;
    const int part = 8 * (within % 4);
    const bool odd = (size_t)w & 1;
    for (int ib = within / 4; live && ib < groups; ib += WARP / 4 * shared) {
        const u8* b = row + (size_t)ib * 18;
        const float scale = nib_scale<2>(b);
        const u8* p = b + 2 + part % 16;
        const unsigned a = q4_0_word_packed(odd ? load32_bytes(p) : load32(p), part / 16 * 4);
        const unsigned c = q4_0_word_packed(odd ? load32_bytes(p + 4) : load32(p + 4), part / 16 * 4);
        #pragma unroll
        for (int t = 0; t < N; t++) {
            if (t >= n) break;
            const int4 x = *reinterpret_cast<const int4*>(xq + (size_t)t * cols + 32 * ib + part);
            const int sum = dot4_i16(c, make_int2(x.z, x.w), dot4_i16(a, make_int2(x.x, x.y), 0));
            s[t] += scale * (float)sum * xd[(size_t)t * groups + ib];
        }
    }
    // Opposite half-blocks can overflow before they cancel. Leave room for
    // up to 1024 partials in the reduction, or redo the integer dots whole.
    bool large = false;
    #pragma unroll
    for (int t = 0; t < N; ++t) large |= !(fabsf(s[t]) < 0x1p+118f);
    if (shared == 1 ? __any_sync(0xffffffffu, large) : __syncthreads_or(large)) {
        q4_0_i8<N>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
        return;
    }
    MATMUL_I8_EPILOGUE
}

#define WIDE_KERNELS(N)                                  \
    INTEGER_FOR_ROWS(q4_k_i16, N, short, q4_k_i16_rows)  \
    INTEGER_FOR_ROWS(q5_k_i16, N, short, q5_k_i8)        \
    INTEGER_FOR_ROWS(q6_k_i16, N, short, q6_k_i16_rows)  \
    INTEGER_FOR_ROWS(q4_0_i16, N, short, q4_0_i16)       \
    INTEGER_FOR_ROWS(q8_0_i16, N, short, q8_0_i8)
WIDE_KERNELS(1) WIDE_KERNELS(2) WIDE_KERNELS(3) WIDE_KERNELS(4)
WIDE_KERNELS(5) WIDE_KERNELS(6) WIDE_KERNELS(7) WIDE_KERNELS(8)
INTEGER_FOR_ROWS(q4_groups_i16, 1, short, q4_groups_i8)
INTEGER_FOR_ROWS(q6_groups_i16, 1, short, q6_groups_i8)
#undef WIDE_KERNELS
#ifdef UNEVEN
#define WIDE_UNEVEN(N)                                   \
    INTEGER_FOR_ROWS(iq4_nl_i16, N, short, iq4_nl_i8)    \
    INTEGER_FOR_ROWS(iq4_xs_i16, N, short, iq4_xs_i8)    \
    INTEGER_FOR_ROWS(nvfp4_i16, N, short, nvfp4_i8)
WIDE_UNEVEN(1) WIDE_UNEVEN(2) WIDE_UNEVEN(3) WIDE_UNEVEN(4)
WIDE_UNEVEN(5) WIDE_UNEVEN(6) WIDE_UNEVEN(7) WIDE_UNEVEN(8)
#undef WIDE_UNEVEN
#endif
#ifdef CODEBOOK
#define WIDE_CODEBOOK(N)                                 \
    INTEGER_FOR_ROWS(iq2_xxs_i16, N, short, iq2_xxs_i8)  \
    INTEGER_FOR_ROWS(iq2_xs_i16, N, short, iq2_xs_i8)    \
    INTEGER_FOR_ROWS(iq3_xxs_i16, N, short, iq3_xxs_i8)  \
    INTEGER_FOR_ROWS(iq3_s_i16, N, short, iq3_s_i8)      \
    INTEGER_FOR_ROWS(iq2_s_i16, N, short, iq2_s_i8)      \
    INTEGER_FOR_ROWS(iq1_m_i16, N, short, iq1_m_i8)
WIDE_CODEBOOK(1) WIDE_CODEBOOK(2) WIDE_CODEBOOK(3) WIDE_CODEBOOK(4)
WIDE_CODEBOOK(5) WIDE_CODEBOOK(6) WIDE_CODEBOOK(7) WIDE_CODEBOOK(8)
#undef WIDE_CODEBOOK
#endif
#if __CUDA_ARCH__ >= 800
#include "few_q4.cuh"
#include "few_q4_wide.cuh"
#include "few_q8_wide.cuh"
#include "q4_half.cuh"
#include "few_q6.cuh"
#include "few_uneven_wide.cuh"
#define FEW_TWO_BLOCKS __launch_bounds__(256, 2)
#define FEW_FOUR_BLOCKS __launch_bounds__(256, 4)
FEW_ENTRY_BOUNDED(few_q6_k_i16, few_q6_k, short, 8, FEW_TWO_BLOCKS)
FEW_ENTRY_BOUNDED(few_q6_k_i16_t2, few_q6_k_many<2>, short, 16, FEW_TWO_BLOCKS)
FEW_ENTRY_BOUNDED(few_q6_k_i16_t4, few_q6_k_many<4>, short, 32, FEW_TWO_BLOCKS)
FEW_ENTRY_BOUNDED(few_q4_k_i16, few_q4_k_wide<false>, short, 8, FEW_TWO_BLOCKS)
FEW_ENTRY_BOUNDED(few_q4_k_i16_t2, few_q4_k_wide_many<2>, short, 16, FEW_TWO_BLOCKS)
FEW_ENTRY_BOUNDED(few_q4_k_i16_t4, few_q4_k_wide_many<4>, short, 32, FEW_TWO_BLOCKS)
FEW_ENTRY_BOUNDED(few_q5_k_i16, few_q4_k_wide<true>, short, 8, FEW_TWO_BLOCKS)
FEW_ENTRY_BOUNDED(few_q5_k_i16_t2, few_q5_k_wide_many<2>, short, 16, FEW_TWO_BLOCKS)
FEW_ENTRY_BOUNDED(few_q5_k_i16_t4, few_q5_k_wide_many<4>, short, 32, FEW_TWO_BLOCKS)
FEW_ENTRY_BOUNDED(few_q4_0_i16, few_q4_0_wide<1>, short, 8, __launch_bounds__(256, 6))
FEW_ENTRY_AS(few_q4_0_i16_t2, few_q4_0_wide<2>, short, 16)
FEW_ENTRY_AS(few_q4_0_i16_t4, few_q4_0_wide<4>, short, 32)
FEW_ENTRY_BOUNDED(few_q8_0_i16, few_q8_0_wide_dense<1>, short, 8, FEW_FOUR_BLOCKS)
FEW_ENTRY_AS(few_q8_0_i16_t2, few_q8_0_wide<2>, short, 16)
FEW_ENTRY_BOUNDED(few_q8_0_i16_t4, few_q8_0_wide<4>, short, 32, FEW_TWO_BLOCKS)
#define NAMED_TILES(NAME)                                         \
    FEW_ENTRY_AS(few_##NAME##_i16, NAME##_wide<1>, short, 8)      \
    FEW_ENTRY_AS(few_##NAME##_i16_t2, NAME##_wide<2>, short, 16)  \
    FEW_ENTRY_AS(few_##NAME##_i16_t4, NAME##_wide<4>, short, 32)
#ifdef UNEVEN
NAMED_TILES(iq4_nl) NAMED_TILES(iq4_xs) NAMED_TILES(nvfp4)
#endif
#ifdef CODEBOOK
NAMED_TILES(iq2_xxs) NAMED_TILES(iq2_xs) NAMED_TILES(iq3_xxs) NAMED_TILES(iq3_s) NAMED_TILES(iq2_s) NAMED_TILES(iq1_m)
#endif
#undef NAMED_TILES
#endif
#else
I8_ENTRY_POINTS(q2_k_i8)
I8_ENTRY_POINTS(q3_k_i8)
I8_ENTRY_POINTS(q4_k_i8)
I8_FOR_ROWS(q4_groups_i8, 1)
I8_FOR_ROWS(q4_stock_i8, 1)
I8_ENTRY_POINTS(q5_k_i8)
I8_ENTRY_POINTS(q6_k_i8)
I8_FOR_ROWS(q6_groups_i8, 1)
I8_FOR_ROWS(q6_stock_i8, 1)
I8_ENTRY_POINTS(q8_0_i8)
I8_ENTRY_POINTS(mxfp4_i8)
I8_ENTRY_POINTS(q4_0_i8)
I8_ENTRY_POINTS(q2_0_i8)
#ifdef UNEVEN
I8_ENTRY_POINTS(iq4_nl_i8)
I8_ENTRY_POINTS(iq4_xs_i8)
I8_ENTRY_POINTS(nvfp4_i8)
#endif
#ifdef CODEBOOK
I8_ENTRY_POINTS(iq2_xxs_i8)
I8_ENTRY_POINTS(iq2_xs_i8)
I8_ENTRY_POINTS(iq3_xxs_i8)
I8_ENTRY_POINTS(iq3_s_i8)
I8_ENTRY_POINTS(iq2_s_i8)
I8_ENTRY_POINTS(iq1_m_i8)
#endif
#endif

#include "expert_group.cuh"

#if defined(WIDE_INPUT) && __CUDA_ARCH__ >= 800
FEW_GROUPED_BOUNDED(few_q4_k_i16_grouped, few_q4_k_wide<false>, short, FEW_TWO_BLOCKS)
FEW_GROUPED_BOUNDED(few_q4_k_i16_grouped_t2, few_q4_k_wide_many<2>, short, FEW_TWO_BLOCKS)
FEW_GROUPED_BOUNDED(few_q4_k_i16_grouped_t4, few_q4_k_wide_many<4>, short, FEW_TWO_BLOCKS)
FEW_GROUPED_BOUNDED(few_q5_k_i16_grouped, few_q4_k_wide<true>, short, FEW_TWO_BLOCKS)
FEW_GROUPED_BOUNDED(few_q5_k_i16_grouped_t2, few_q5_k_wide_many<2>, short, FEW_TWO_BLOCKS)
FEW_GROUPED_BOUNDED(few_q5_k_i16_grouped_t4, few_q5_k_wide_many<4>, short, FEW_TWO_BLOCKS)
FEW_GROUPED_BOUNDED(few_q6_k_i16_grouped, few_q6_k, short, FEW_TWO_BLOCKS)
FEW_GROUPED_BOUNDED(few_q6_k_i16_grouped_t2, few_q6_k_many<2>, short, FEW_TWO_BLOCKS)
FEW_GROUPED_AS(few_q6_k_i16_grouped_t4, few_q6_k_many<4>, short)
FEW_GROUPED_AS(few_q8_0_i16_grouped, few_q8_0_wide<1>, short)
FEW_GROUPED_AS(few_q8_0_i16_grouped_t2, few_q8_0_wide<2>, short)
FEW_GROUPED_BOUNDED(few_q8_0_i16_grouped_t4, few_q8_0_wide<4>, short, FEW_TWO_BLOCKS)
#define NAMED_GROUPED(NAME)                                            \
    FEW_GROUPED_AS(few_##NAME##_i16_grouped, NAME##_wide<1>, short)    \
    FEW_GROUPED_AS(few_##NAME##_i16_grouped_t2, NAME##_wide<2>, short) \
    FEW_GROUPED_AS(few_##NAME##_i16_grouped_t4, NAME##_wide<4>, short)
#ifdef UNEVEN
NAMED_GROUPED(iq4_nl) NAMED_GROUPED(iq4_xs) NAMED_GROUPED(nvfp4)
#endif
#ifdef CODEBOOK
NAMED_GROUPED(iq2_xxs) NAMED_GROUPED(iq2_xs) NAMED_GROUPED(iq3_xxs) NAMED_GROUPED(iq3_s) NAMED_GROUPED(iq2_s) NAMED_GROUPED(iq1_m)
#endif
#undef NAMED_GROUPED
#undef FEW_TWO_BLOCKS
#undef FEW_FOUR_BLOCKS
#endif

// One or two consecutive slots per group. The table supplies the input
// offset normally taken from grid.y. Keep the exact FP32 reduction order.
template<int Bits>
__device__ __forceinline__ void expert_pairs(const ExpertGroup* groups, size_t offset, const float* x,
                                              float* y, int rows, int cols) {
    const ExpertGroup group = groups[blockIdx.y];
    if (!group.count) return; // Padding from expert_tiles can start beyond the final slot.
    const u8* w = group.base + offset;
    x += (size_t)group.first * cols;
    y += (size_t)group.first * rows;
    // The 17-byte MXFP4 blocks scatter reads when a warp switches
    // between four adjacent weight rows on every 32 columns.
    constexpr int outputs = Bits == 39 ? 1 : 4;
    if (group.count == 1) matmul_k_rows<Bits, 1, outputs, true>(w, x, y, rows, cols, 1);
    else matmul_k_rows<Bits, 2, outputs, true>(w, x, y, rows, cols, 2);
}

#define EXPERT_PAIRS(NAME, BITS) \
    extern "C" __global__ void NAME(const ExpertGroup* groups, size_t offset, const float* x, \
                                      float* y, int rows, int cols) { \
        expert_pairs<BITS>(groups, offset, x, y, rows, cols); \
    }
EXPERT_PAIRS(expert_pairs_q4_k, 4)
EXPERT_PAIRS(expert_pairs_q6_k, 6)
EXPERT_PAIRS(expert_pairs_mxfp4, 39)
EXPERT_PAIRS(expert_pairs_q4_0, 2)
#undef EXPERT_PAIRS

// out[slot] = x[rows[slot]], rows of width `dim`: the input rows in the order the expert groups
// take them. grid = (ceil(dim / blockDim), slots).
extern "C" __global__ void expert_gather(const float* x, const int* rows, float* out, int dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) out[(size_t)blockIdx.y * dim + i] = x[(size_t)rows[blockIdx.y] * dim + i];
}

// Where every expert of a layer is on the device, the device chooses too, and a decode step is
// launches from its first to its last: nothing is read back in a layer, so the step can be
// given to the device ahead. Against the host's way (scores read back, four tables uploaded)
// that is 123 against 82 microseconds for a layer's experts with one row on an RTX A4000, and
// 345 against 270 with four (research/experiments/engines/moe_route.cu).
#define ROUTE_MAX 1024 // most experts of a layer
#define ROUTE_USED 32  // most experts a row uses

// Chooses the `used` best of a row's `count` scores, best first, the lower index first among
// equals (a score that is no number counts as the least: the places are then still each one
// thread's), and their shares: softmax or sigmoid on the chosen scores, in double as
// on the host (`Routing.select`). A thread to an expert, which counts the scores that come
// before its own. Writes for slot `row * used + k`, the row's k-th choice: where its expert
// is (`bases`, from the layer's table `where`), its share, and which it is.
// The ordered form can omit both address tables when the host places weights.
// With `pick`, a number per expert, the experts are chosen by their sigmoid shares plus that
// number, and their shares stay what they are without it (Inkling 2).
// grid = (1, n), a block of whole warps, at least `used` threads; `scores` is [n x count].
template<bool Ordered, bool Sigmoid = false>
__device__ __forceinline__ void route_experts(const float* __restrict__ scores, const u8* const* __restrict__ where,
                                               const u8** __restrict__ bases, float* __restrict__ shares,
                                               int* __restrict__ ids, int count, int used, const float* __restrict__ bias,
                                               bool normalize = true, float scale = 1.0f, const float* __restrict__ pick = nullptr) {
    __shared__ float s[ROUTE_MAX];
    __shared__ float chosenBy[Sigmoid ? ROUTE_MAX : 1];
    __shared__ int chosen[ROUTE_USED];
    const size_t t = blockIdx.y;
    const float* rank = Sigmoid && pick ? chosenBy : s;
    for (int j = threadIdx.x; j < count; j += blockDim.x) {
        float v = scores[t * count + j];
        if (bias) v += bias[j];
        s[j] = v == v ? v : __int_as_float(0xff800000);
        if (Sigmoid && pick) chosenBy[j] = (float)(1.0 / (1.0 + exp(-(double)s[j]))) + pick[j];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < count; e += blockDim.x) {
        const float mine = rank[e];
        int before = 0;
        // Evaluate both comparisons together so equal scores cost no branch within the warp.
        #pragma unroll 32
        for (int j = 0; j < count; j++) before += (rank[j] > mine) | ((rank[j] == mine) & (j < e));
        if (before < used) chosen[before] = e;
    }
    __syncthreads();
    if (threadIdx.x < WARP) {
        const float best = s[chosen[0]];
        const bool active = threadIdx.x < used;
        const int e = active ? chosen[threadIdx.x] : 0;
        // Softmax gives tied maxima unit weight, avoiding infinity - infinity.
        const double w = !active ? 0.0
                       : Sigmoid ? 1.0 / (1.0 + exp(-(double)s[e]))
                       : s[e] == best ? 1.0 : exp((double)(s[e] - best));
        double sum = w;
        if (Ordered && normalize) {
            // Match Routing.select's addition order. At a float midpoint
            // the last bit of the double sum can change a share.
            sum = 0.0;
            for (int i = 0; i < used; ++i) sum += __shfl_sync(0xffffffffu, w, i);
        } else if (!Ordered) {
            #pragma unroll
            for (int o = WARP / 2; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        if (active) {
            const size_t slot = t * used + threadIdx.x;
            // A partial exact pool needs the choices before it can place weights.
            if (!Ordered || where) bases[slot] = where[e];
            const double share = !normalize ? w : w / (Sigmoid ? sum + 1e-20 : sum);
            shares[slot] = (float)(share * scale);
            ids[slot] = e;
        }
    }
}

#define EXPERT_ROUTE(NAME, ORDERED)                                                                        \
    extern "C" __global__ void NAME(const float* scores, const u8* const* where, const u8** bases,           \
                                    float* shares, int* ids, int count, int used, const float* bias) {       \
        route_experts<ORDERED>(scores, where, bases, shares, ids, count, used, bias);                        \
    }
EXPERT_ROUTE(expert_route, false)
EXPERT_ROUTE(expert_route_exact, true)
#undef EXPERT_ROUTE

// Both product precisions take sigmoid shares in selection order. When the host
// needs the IDs first the same launch can omit the expert addresses.
extern "C" __global__ void expert_route_sigmoid(const float* scores, const u8* const* where, const u8** bases,
                                                float* shares, int* ids, int count, int used, const float* bias,
                                                int normalize, float scale, const float* pick) {
    route_experts<true, true>(scores, where, bases, shares, ids, count, used, bias, normalize != 0, scale, pick);
}

// The expert products slot by slot: block row `slot` of the grid multiplies the
// matrix at `offset` bytes into the expert at bases[slot] with input row `slot / per` and
// writes output row `slot`. `per` is how many experts a row uses where they all read the
// row's quantized input (gate and up), and one where every slot has an input of its own
// (down). Two matrices of one shape go in one launch: the first `blocks0` blocks of a grid
// row are the first's, the rest the second's; for one matrix blocks0 is the grid's width.
// A slot is always one row: a row's product does not depend on what else is in the pass.
// grid = (blocks of the one or of both matrices, slots).
#define ROUTED_AS(NAME, BODY, CODE)                                                                       \
    extern "C" __global__ void matmul_##NAME##_routed(const u8* const* bases, size_t offset0, size_t offset1,\
            const CODE* xq, const float* xd, const float* xs, float* y0, float* y1, int rows, int cols,   \
            int per, int blocks0) {                                                                       \
        const size_t slot = blockIdx.y, in = slot / per;                                                  \
        const bool second = blockIdx.x >= blocks0;                                                        \
        BODY<1>(bases[slot] + (second ? offset1 : offset0), xq + in * cols, xd + in * (cols / WARP),      \
                xs + in * (cols / WARP), (second ? y1 : y0) + slot * rows, rows, cols, 1, false, 1,       \
                blockIdx.x - (second ? blocks0 : 0));                                                     \
    }

#ifdef WIDE_INPUT
ROUTED_AS(q4_k_i16, q4_stock_i8, short)
ROUTED_AS(q5_k_i16, q5_k_i8, short)
ROUTED_AS(q6_k_i16, q6_stock_i8, short)
ROUTED_AS(q8_0_i16, q8_0_i8, short)
#ifdef UNEVEN
ROUTED_AS(iq4_nl_i16, iq4_nl_i8, short)
ROUTED_AS(iq4_xs_i16, iq4_xs_i8, short)
ROUTED_AS(nvfp4_i16, nvfp4_i8, short)
#endif
#ifdef CODEBOOK
ROUTED_AS(iq2_xxs_i16, iq2_xxs_i8, short)
ROUTED_AS(iq2_xs_i16, iq2_xs_i8, short)
ROUTED_AS(iq3_xxs_i16, iq3_xxs_i8, short)
ROUTED_AS(iq3_s_i16, iq3_s_i8, short)
ROUTED_AS(iq2_s_i16, iq2_s_i8, short)
ROUTED_AS(iq1_m_i16, iq1_m_i8, short)
#endif
#else
#define I8_ROUTED(NAME) ROUTED_AS(NAME, NAME, s8)
I8_ROUTED(q4_stock_i8)
I8_ROUTED(q6_stock_i8)
I8_ROUTED(q2_k_i8)
I8_ROUTED(q3_k_i8)
I8_ROUTED(q4_k_i8)
I8_ROUTED(q5_k_i8)
I8_ROUTED(q6_k_i8)
I8_ROUTED(q8_0_i8)
I8_ROUTED(mxfp4_i8)
I8_ROUTED(q4_0_i8)
I8_ROUTED(q2_0_i8)
#ifdef UNEVEN
I8_ROUTED(iq4_nl_i8)
I8_ROUTED(iq4_xs_i8)
I8_ROUTED(nvfp4_i8)
#endif
#ifdef CODEBOOK
I8_ROUTED(iq2_xxs_i8)
I8_ROUTED(iq2_xs_i8)
I8_ROUTED(iq3_xxs_i8)
I8_ROUTED(iq3_s_i8)
I8_ROUTED(iq2_s_i8)
I8_ROUTED(iq1_m_i8)
#endif
#endif

// Group a resident batch on the device. Each expert has one block. First
// count all lower expert IDs to find the start in the sorted slot array.
// Each warp owns a consecutive span of input slots, so a second pass can
// write its matches in router order without atomics or a global barrier.
// A group has at most `tile` slots and none on both sides of a multiple of `slice`.
extern "C" __global__ void expert_tiles(const int* ids, const u8* const* where, ExpertGroup* groups,
                                         const u8** ordered, int* rowOf, int* slotOf, int slots, int used, int tile, int slice) {
    constexpr int WARPS = 8;
    __shared__ int before[WARPS], matching[WARPS];
    const int expert = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int span = ((slots + WARPS * WARP - 1) / (WARPS * WARP)) * WARP;
    const int lo = warp * span, end = min(slots, lo + span);
    int less = 0, same = 0;
    for (int i = lo; i < end; i += 32) {
        const int s = i + lane, id = s < end ? ids[s] : (int)gridDim.x;
        less += __popc(__ballot_sync(0xffffffff, id < expert));
        same += __popc(__ballot_sync(0xffffffff, id == expert));
    }
    if (!lane) {
        before[warp] = less;
        matching[warp] = same;
    }
    __syncthreads();
    int first = 0, count = 0, preceding = 0;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        first += before[w];
        count += matching[w];
        if (w < warp) preceding += matching[w];
    }
    // Both prefix functions advance by at least the groups of this expert:
    // ceil(count / tile), and one more where a slice ends among its slots.
    // Their minimum therefore leaves enough rows too. It caps the grid at
    // one descriptor per slot on sparse prompts.
    const int start = min(first, expert + first / tile + first / slice);
    const int next = min(first + count, expert + 1 + (first + count) / tile + (first + count) / slice);
    for (int g = start, from = first; g < next; g++) {
        const int size = min(min(tile, first + count - from), slice - from % slice);
        if ((g - start) % (int)blockDim.x == (int)threadIdx.x) groups[g] = {where[expert], from, size};
        from += size;
    }
    int at = first + preceding;
    for (int i = lo; i < end; i += 32) {
        const int s = i + lane;
        const bool selected = s < end && ids[s] == expert;
        const unsigned mask = __ballot_sync(0xffffffff, selected);
        if (selected) {
            const int place = at + __popc(mask & ((1u << lane) - 1u));
            rowOf[place] = s / used;
            slotOf[s] = place;
            ordered[place] = where[expert];
        }
        at += __popc(mask);
    }
}

// Several rows of a pass often choose the same expert (18 experts for the 32 slots of four
// requests of qwen3:30b-a3b), and an expert's weights are then read once for all its rows.
// For that the slots are put in the order of their experts, so that the slots of an expert
// follow each other: slot s goes to place slotOf[s], whose row is rowOf[place], and the
// place of an expert's first slot has the group (the expert, that place, how many slots);
// the places of its other slots have groups of no rows. One block of at least `slots`
// threads (at most EXPERT_SLOTS), a thread to a slot, which counts the slots before its own.
#define EXPERT_SLOTS 256
extern "C" __global__ void expert_groups(const int* ids, const u8* const* bases, ExpertGroup* groups, int* rowOf,
                                         int* slotOf, int slots, int used) {
    __shared__ int id[EXPERT_SLOTS];
    const int s = threadIdx.x;
    if (s < slots) id[s] = ids[s];
    __syncthreads();
    if (s >= slots) return;
    int place = 0, same = 0, earlier = 0;
    for (int j = 0; j < slots; j++) {
        place += (id[j] < id[s] || (id[j] == id[s] && j < s)) ? 1 : 0;
        same += id[j] == id[s] ? 1 : 0;
        earlier += (id[j] == id[s] && j < s) ? 1 : 0;
    }
    ExpertGroup g;
    g.base = bases[s];
    g.first = place;
    g.count = earlier == 0 ? same : 0;
    groups[place] = g;
    rowOf[place] = s / used;
    slotOf[s] = place;
}

// The quantized input of place p is that of row rowOf[p]: the rows' forms in the order of the
// groups, which read consecutive rows. Each thread copies 16 codes; `cols` is a
// multiple of WARP (32) and buffers are 16-byte aligned. grid = (ceil((cols / 16) / blockDim), places).
extern "C" __global__ void expert_gather_rows(const RowCode* __restrict__ xq, const float* __restrict__ xd,
                                            const float* __restrict__ xs, const int* __restrict__ rowOf,
                                            RowCode* __restrict__ oq, float* __restrict__ od, float* __restrict__ os,
                                            int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int chunks = cols >> 4;
    if (i >= chunks) return;
    const size_t p = blockIdx.y, row = rowOf[p];
    #pragma unroll
    for (int part = 0; part < (int)sizeof(RowCode); part++) {
        const size_t at = i * sizeof(RowCode) + part;
        reinterpret_cast<int4*>(oq + p * cols)[at] = reinterpret_cast<const int4*>(xq + row * cols)[at];
    }
    if ((i & 1) == 0) {
        const size_t groups = cols / WARP;
        const int g = i >> 1;
        od[p * groups + g] = xd[row * groups + g];
        os[p * groups + g] = xs[row * groups + g];
    }
}

// The expert products by such groups: block row p of the grid takes the group at place p, if
// it has rows: an expert's matrix and `count` consecutive rows of the input and of the output
// from row `first` on. A group of one row is multiplied as a slot by itself is (ONE), a
// group of several by the kernel for several rows (MANY). The block rows of the other places
// are idle. (Tried, 27 November 2026: the block rows of a group's places sharing its weight
// rows among them, so that none is idle. Slower, 282 against 268 microseconds a layer with
// 20 experts for 32 slots on an RTX A4000 and 297 against 246 with 13: blocks of which half
// the warps or more have left hold their multiprocessor's places all the same.) Two matrices
// of one shape in one launch, as in the kernels slot by slot.
// grid = (blocks of the one or of both matrices, places).
#define GROUPED_AS(NAME, ONE, MANY, CODE, BOUNDS)                                                         \
    extern "C" __global__ void BOUNDS matmul_##NAME##_grouped(const ExpertGroup* groups, size_t offset0, size_t offset1,\
            const CODE* xq, const float* xd, const float* xs, float* y0, float* y1, int rows, int cols,   \
            int blocks0) {                                                                                \
        const ExpertGroup g = groups[blockIdx.y];                                                         \
        if (g.count == 0) return;                                                                         \
        const size_t f = (size_t)g.first;                                                                 \
        const bool second = blockIdx.x >= blocks0;                                                        \
        const u8* w = g.base + (second ? offset1 : offset0);                                              \
        float* y = (second ? y1 : y0) + f * rows;                                                         \
        const int block = blockIdx.x - (second ? blocks0 : 0);                                            \
        if (g.count == 1) ONE<1>(w, xq + f * cols, xd + f * (cols / WARP), xs + f * (cols / WARP), y, rows, cols, 1, false, 1, block);\
        else MANY<NMAX>(w, xq + f * cols, xd + f * (cols / WARP), xs + f * (cols / WARP), y, rows, cols, g.count, false, 1, block);\
    }

#ifdef WIDE_INPUT
// Leave room for four blocks of eight warps. The wide paths reuse
// registers across the two sets of byte products.
GROUPED_AS(q4_k_i16, q4_stock_i8, q4_stock_i8, short, __launch_bounds__(256, 4))
GROUPED_AS(q5_k_i16, q5_k_i8, q5_k_i8, short, __launch_bounds__(256, 4))
GROUPED_AS(q6_k_i16, q6_stock_i8, q6_stock_i8, short, __launch_bounds__(256, 4))
GROUPED_AS(q8_0_i16, q8_0_i8, q8_0_i8, short, __launch_bounds__(256, 4))
#ifdef UNEVEN
GROUPED_AS(iq4_nl_i16, iq4_nl_i8, iq4_nl_i8, short, __launch_bounds__(256, 4))
GROUPED_AS(iq4_xs_i16, iq4_xs_i8, iq4_xs_i8, short, __launch_bounds__(256, 4))
GROUPED_AS(nvfp4_i16, nvfp4_i8, nvfp4_i8, short, __launch_bounds__(256, 4))
#endif
#ifdef CODEBOOK
GROUPED_AS(iq2_xxs_i16, iq2_xxs_i8, iq2_xxs_i8, short, __launch_bounds__(256, 4))
GROUPED_AS(iq2_xs_i16, iq2_xs_i8, iq2_xs_i8, short, __launch_bounds__(256, 4))
GROUPED_AS(iq3_xxs_i16, iq3_xxs_i8, iq3_xxs_i8, short, __launch_bounds__(256, 4))
GROUPED_AS(iq3_s_i16, iq3_s_i8, iq3_s_i8, short, __launch_bounds__(256, 4))
GROUPED_AS(iq2_s_i16, iq2_s_i8, iq2_s_i8, short, __launch_bounds__(256, 4))
GROUPED_AS(iq1_m_i16, iq1_m_i8, iq1_m_i8, short, __launch_bounds__(256, 4))
#endif
#else
#define I8_GROUPED(ONE, MANY) GROUPED_AS(ONE, ONE, MANY, s8, )
I8_GROUPED(q4_stock_i8, q4_k_i8)
I8_GROUPED(q6_stock_i8, q6_k_i8)
I8_GROUPED(q2_k_i8, q2_k_i8)
I8_GROUPED(q3_k_i8, q3_k_i8)
I8_GROUPED(q4_k_i8, q4_k_i8)
I8_GROUPED(q5_k_i8, q5_k_i8)
I8_GROUPED(q6_k_i8, q6_k_i8)
I8_GROUPED(q8_0_i8, q8_0_i8)
I8_GROUPED(mxfp4_i8, mxfp4_i8)
I8_GROUPED(q4_0_i8, q4_0_i8)
I8_GROUPED(q2_0_i8, q2_0_i8)
#ifdef UNEVEN
I8_GROUPED(iq4_nl_i8, iq4_nl_i8)
I8_GROUPED(iq4_xs_i8, iq4_xs_i8)
I8_GROUPED(nvfp4_i8, nvfp4_i8)
#endif
#ifdef CODEBOOK
I8_GROUPED(iq2_xxs_i8, iq2_xxs_i8)
I8_GROUPED(iq2_xs_i8, iq2_xs_i8)
I8_GROUPED(iq3_xxs_i8, iq3_xxs_i8)
I8_GROUPED(iq3_s_i8, iq3_s_i8)
I8_GROUPED(iq2_s_i8, iq2_s_i8)
I8_GROUPED(iq1_m_i8, iq1_m_i8)
#endif
#endif

// out[t] = sum over k < used of shares[t, k] * y[place of slot t * used + k], rows of width
// `dim`: the experts' results of a row, mixed; with `adding`, added to what `out` holds, which
// is then the residual stream. A slot's place is
// slotOf's, or the slot itself where there is no such table. grid = (ceil(dim / blockDim), n).
extern "C" __global__ void expert_mix(const float* y, const float* shares, const int* slotOf, float* out, int dim,
                                      int used, int adding) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const size_t t = blockIdx.y;
    float s = 0.0f;
    for (int k = 0; k < used; k++) {
        const size_t slot = t * used + k;
        s += shares[slot] * y[(slotOf ? (size_t)slotOf[slot] : slot) * dim + i];
    }
    out[t * dim + i] = adding ? out[t * dim + i] + s : s;
}

// The down bias shares the slot address, including when a staged slot changed
// occupant. slotOf maps the router order back to the product's row.
extern "C" __global__ void expert_mix_bias(const float* y, const float* shares, const int* slotOf, float* out, int dim,
                                      int used, int adding, const u8* const* bases, size_t offset) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const size_t t = blockIdx.y;
    float s = 0.0f;
    for (int k = 0; k < used; k++) {
        const size_t slot = t * used + k;
        const float* bias = reinterpret_cast<const float*>(bases[slot] + offset);
        s += shares[slot] * (y[(slotOf ? (size_t)slotOf[slot] : slot) * dim + i] + bias[i]);
    }
    out[t * dim + i] = adding ? out[t * dim + i] + s : s;
}

// ---------------------------------------------------------------------------------------------
// Conversion of whole matrices to float16, one thread per element: grid = ceil(elems / blockDim).
// Large batches hand the converted weights and inputs to cuBLAS, which multiplies half-precision
// inputs on tensor cores while accumulating in float32.
// ---------------------------------------------------------------------------------------------

#define CONVERT_PROLOGUE                                                    \
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;         \
    if (i >= elems) return;

extern "C" __global__ void to_half(const float* x, __half* out, size_t elems) {
    CONVERT_PROLOGUE
    out[i] = saturated(x[i]);
}

extern "C" __global__ void dequant_bf16(const u8* w, __half* out, size_t elems) {
    CONVERT_PROLOGUE
    out[i] = saturated(bf16_value(w + 2 * i));
}

// One thread per eight weights, the low or the high nibbles of half a block, in one store of
// 16 bytes: `units` = elems / 8, `out` aligned to 16 bytes. A weight a thread with a store of
// two bytes each took 99 µs for an expert of gpt-oss (2,880 x 2,880), 213 GB/s on the RTX
// A4000. The values are mx_value's.
extern "C" __global__ void dequant_mxfp4(const u8* w, __half* out, size_t units) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= units) return;
    const u8* b = w + (i / 4) * 17;
    const int part = (int)(i % 4), from = 1 + 8 * (part & 1), shift = 4 * (part >> 1);
    const float scale = mx_half_scale(b[0]);
    float v[8];
    for (int j = 0; j < 8; j++) {
        const unsigned c = b[from + j] >> shift;
        const float level = scale * (float)mx_magnitude(c);
        v[j] = (c & 8) ? -level : level;
    }
    *reinterpret_cast<uint4*>(out + (i / 4) * 32 + 8 * part) = pack8_sat(v);
}

// One thread per eight weights, matching dequant_mxfp4's layout and 16-byte store: `units` = elems / 8.
extern "C" __global__ void dequant_q4_0(const u8* __restrict__ w, __half* __restrict__ out, size_t units) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= units) return;
    const u8* b = w + (i / 4) * 18;
    const int part = (int)(i & 3), from = 2 + 8 * (part & 1), shift = 4 * (part >> 1);
    const float d = nib_scale<2>(b);
    const unsigned w0 = ((size_t)b & 1) == 0 ? load32(b + from) : load32_bytes(b + from);
    const unsigned w1 = ((size_t)b & 1) == 0 ? load32(b + from + 4) : load32_bytes(b + from + 4);
    const unsigned q0 = (w0 >> shift) & 0x0f0f0f0fu;
    const unsigned q1 = (w1 >> shift) & 0x0f0f0f0fu;
    float v[8];
    v[0] = d * (float)((int)(q0 & 0xffu) - 8);
    v[1] = d * (float)((int)((q0 >> 8) & 0xffu) - 8);
    v[2] = d * (float)((int)((q0 >> 16) & 0xffu) - 8);
    v[3] = d * (float)((int)(q0 >> 24) - 8);
    v[4] = d * (float)((int)(q1 & 0xffu) - 8);
    v[5] = d * (float)((int)((q1 >> 8) & 0xffu) - 8);
    v[6] = d * (float)((int)((q1 >> 16) & 0xffu) - 8);
    v[7] = d * (float)((int)(q1 >> 24) - 8);
    *reinterpret_cast<uint4*>(out + i * 8) = pack8_sat(v);
}

// IQ4_NL, IQ4_XS and NVFP4 (NIB 20, 23 and 40), one thread per eight weights: `units` = elems / 8.
// The eight are the low or the high nibbles of eight bytes of a group of 32: NVFP4 has both
// nibbles of a byte in the same sixteen weights, the others sixteen apart.
template<int NIB>
__device__ __forceinline__ void nib_decode(const u8* __restrict__ w, __half* __restrict__ out, size_t units) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= units) return;
    const size_t group = i / 4;
    const int part = (int)(i & 3), half = NIB == 40 ? part >> 1 : part & 1, high = NIB == 40 ? part & 1 : part >> 1;
    unsigned c0, c1;
    float d;
    if constexpr (NIB == 40) {
        const unsigned* codes = nvfp4_codes(w, group) + 2 * half;
        const float2 both = nvfp4_scales(w, group, nvfp4_factor(w));
        c0 = codes[0], c1 = codes[1], d = half ? both.y : both.x;
    } else {
        const u8* codes = nib_codes<NIB>(w, group) + 8 * half;
        const bool even = NIB == 23 || ((size_t)w & 1) == 0;
        c0 = even ? load32(codes) : load32_bytes(codes), c1 = even ? load32(codes + 4) : load32_bytes(codes + 4);
        d = nib_group_scale<NIB>(w, group);
    }
    const uint2 l0 = NIB == 40 ? mx_levels(c0) : uneven_levels(c0), l1 = NIB == 40 ? mx_levels(c1) : uneven_levels(c1);
    const unsigned q0 = high ? l0.y : l0.x, q1 = high ? l1.y : l1.x;
    float v[8];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        v[j] = d * (float)(s8)(q0 >> (8 * j));
        v[j + 4] = d * (float)(s8)(q1 >> (8 * j));
    }
    *reinterpret_cast<uint4*>(out + i * 8) = pack8_sat(v);
}
#ifdef UNEVEN
extern "C" __global__ void dequant_iq4_nl(const u8* __restrict__ w, __half* __restrict__ out, size_t units) { nib_decode<20>(w, out, units); }
extern "C" __global__ void dequant_iq4_xs(const u8* __restrict__ w, __half* __restrict__ out, size_t units) { nib_decode<23>(w, out, units); }
extern "C" __global__ void dequant_nvfp4(const u8* __restrict__ w, __half* __restrict__ out, size_t units) { nib_decode<40>(w, out, units); }
#endif
#ifdef CODEBOOK
template<int FMT>
__device__ __forceinline__ void iq_decode(const u8* __restrict__ w, __half* __restrict__ out, size_t units) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= units) return;
    const u8* b = w + (i >> 5) * IqTraits<FMT>::bytes;
    const int l = (int)(i & 3);
    const IqCodes c = iq_codes<FMT>(b, (int)(i >> 2) & 7);
    const unsigned lo = iq_four_weights<FMT>(c, 2 * l), hi = iq_four_weights<FMT>(c, 2 * l + 1);
    const float2 both = iq_scales<FMT>(b, c);
    const float d = l < 2 ? both.x : both.y;
    float v[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = d * (float)(s8)(lo >> (8 * j));
        v[j + 4] = d * (float)(s8)(hi >> (8 * j));
    }
    *reinterpret_cast<uint4*>(out + i * 8) = pack8_sat(v);
}
extern "C" __global__ void dequant_iq2_xxs(const u8* __restrict__ w, __half* __restrict__ out, size_t units) { iq_decode<16>(w, out, units); }
extern "C" __global__ void dequant_iq2_xs(const u8* __restrict__ w, __half* __restrict__ out, size_t units) { iq_decode<17>(w, out, units); }
extern "C" __global__ void dequant_iq3_xxs(const u8* __restrict__ w, __half* __restrict__ out, size_t units) { iq_decode<18>(w, out, units); }
extern "C" __global__ void dequant_iq3_s(const u8* __restrict__ w, __half* __restrict__ out, size_t units) { iq_decode<21>(w, out, units); }
extern "C" __global__ void dequant_iq2_s(const u8* __restrict__ w, __half* __restrict__ out, size_t units) { iq_decode<22>(w, out, units); }
extern "C" __global__ void dequant_iq1_m(const u8* __restrict__ w, __half* __restrict__ out, size_t units) { iq_decode<29>(w, out, units); }
#endif

// One thread per eight weights (2 quant bytes -> 16-byte store): `units` = elems / 8.
extern "C" __global__ void dequant_q2_0(const u8* __restrict__ w, __half* __restrict__ out, size_t units) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= units) return;
    const u8* b = w + (i / 8) * 18;
    const int part = (int)(i & 7);
    const float d = ((size_t)b & 1) ? __half2float(__ushort_as_half((unsigned short)(b[0] | (b[1] << 8)))) : h2f(b);
    const unsigned q = (unsigned)b[2 + 2 * part] | ((unsigned)b[3 + 2 * part] << 8);
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = d * (float)((int)((q >> (2 * j)) & 3u) - 1);
    *reinterpret_cast<uint4*>(out + i * 8) = pack8_sat(v);
}

// One thread per eight weights (8 signed bytes -> 16-byte store): `units` = elems / 8.
extern "C" __global__ void dequant_q8_0(const u8* __restrict__ w, __half* __restrict__ out, size_t units) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= units) return;
    const u8* b = w + (i / 4) * 34;
    const int part = (int)(i & 3);
    const float d = ((size_t)b & 1) ? __half2float(__ushort_as_half((unsigned short)(b[0] | (b[1] << 8)))) : h2f(b);
    const unsigned w0 = ((size_t)b & 1) == 0 ? load32(b + 2 + 8 * part) : load32_bytes(b + 2 + 8 * part);
    const unsigned w1 = ((size_t)b & 1) == 0 ? load32(b + 6 + 8 * part) : load32_bytes(b + 6 + 8 * part);
    float v[8];
    v[0] = d * (float)(s8)(w0 & 0xffu);
    v[1] = d * (float)(s8)((w0 >> 8) & 0xffu);
    v[2] = d * (float)(s8)((w0 >> 16) & 0xffu);
    v[3] = d * (float)(s8)(w0 >> 24);
    v[4] = d * (float)(s8)(w1 & 0xffu);
    v[5] = d * (float)(s8)((w1 >> 8) & 0xffu);
    v[6] = d * (float)(s8)((w1 >> 16) & 0xffu);
    v[7] = d * (float)(s8)(w1 >> 24);
    *reinterpret_cast<uint4*>(out + i * 8) = pack8_sat(v);
}

// One thread per 4 quant bytes (8 weights), laid out like a lane of the first matmul_q4_k:
// `units` = elems / 8.
extern "C" __global__ void dequant_q4_k(const u8* w, __half* out, size_t units) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= units) return;
    const u8* b = w + (i / 32) * 144;
    const int lane = (int)(i % 32), g = lane / 8, xo = 64 * g + 4 * (lane % 8);
    float s1, m1, s2, m2;
    scale_min_k4(b + 4, 2 * g, s1, m1);
    scale_min_k4(b + 4, 2 * g + 1, s2, m2);
    const float d = h2f(b), dmin = h2f(b + 2);
    const float d1 = d * s1, o1 = dmin * m1, d2 = d * s2, o2 = dmin * m2;
    const unsigned q = *reinterpret_cast<const unsigned*>(b + 16 + 4 * lane);
    uint2* o = reinterpret_cast<uint2*>(out + (i / 32) * 256 + xo);
    o[0] = pack4_sat(d1 * (float)(q & 0xF) - o1, d1 * (float)((q >> 8) & 0xF) - o1,
                 d1 * (float)((q >> 16) & 0xF) - o1, d1 * (float)((q >> 24) & 0xF) - o1);
    o[8] = pack4_sat(d2 * (float)((q >> 4) & 0xF) - o2, d2 * (float)((q >> 12) & 0xF) - o2,
                 d2 * (float)((q >> 20) & 0xF) - o2, d2 * (float)(q >> 28) - o2);
}

// One thread per 4 quant bytes (8 weights), matching dequant_q4_k's layout: `units` = elems / 8.
extern "C" __global__ void dequant_q5_k(const u8* __restrict__ w, __half* __restrict__ out, size_t units) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= units) return;
    const u8* b = w + (i / 32) * 176;
    const int lane = (int)(i & 31), g = lane >> 3, l4 = (lane & 7) * 4;
    const int xo = 64 * g + l4;
    float s1, m1, s2, m2;
    scale_min_k4(b + 4, 2 * g, s1, m1);
    scale_min_k4(b + 4, 2 * g + 1, s2, m2);
    const bool aligned4 = (((size_t)b & 3) == 0);
    const float d = aligned4 ? h2f(b) : f16_value(b);
    const float dmin = aligned4 ? h2f(b + 2) : f16_value(b + 2);
    const float d1 = d * s1, o1 = dmin * m1, d2 = d * s2, o2 = dmin * m2;
    const unsigned q = aligned4 ? *reinterpret_cast<const unsigned*>(b + 48 + 4 * lane) : load32_bytes(b + 48 + 4 * lane);
    const unsigned h = aligned4 ? *reinterpret_cast<const unsigned*>(b + 16 + l4) : load32_bytes(b + 16 + l4);
    const int sh0 = 2 * g, sh1 = 2 * g + 1;
    const unsigned lo = (q & 0x0f0f0f0fu) | (((h >> sh0) & 0x01010101u) << 4);
    const unsigned hi = ((q >> 4) & 0x0f0f0f0fu) | (((h >> sh1) & 0x01010101u) << 4);
    uint2* o = reinterpret_cast<uint2*>(out + (i / 32) * 256 + xo);
    o[0] = pack4_sat(d1 * (float)(lo & 0xffu) - o1, d1 * (float)((lo >> 8) & 0xffu) - o1,
                 d1 * (float)((lo >> 16) & 0xffu) - o1, d1 * (float)(lo >> 24) - o1);
    o[8] = pack4_sat(d2 * (float)(hi & 0xffu) - o2, d2 * (float)((hi >> 8) & 0xffu) - o2,
                 d2 * (float)((hi >> 16) & 0xffu) - o2, d2 * (float)(hi >> 24) - o2);
}

// One thread per 16 weights, laid out like a lane of matmul_q6_k: `units` = elems / 16.
extern "C" __global__ void dequant_q6_k(const u8* w, __half* out, size_t units) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= units) return;
    const u8* b = w + (i / 16) * 210;
    const int n = (int)(i % 16) / 8, k = (int)(i % 8);
    const float d = h2f(b + 208);
    const s8* sc = reinterpret_cast<const s8*>(b + 192 + 8 * n) + k / 4;
    const unsigned qa = load32(b + 64 * n + 4 * k);
    const unsigned qb = load32(b + 64 * n + 4 * k + 32);
    const unsigned qh = load32(b + 128 + 32 * n + 4 * k);
    float v[4][4];
    for (int j = 0; j < 4; j++) {
        const unsigned a = (qa >> (8 * j)) & 0xFF, c = (qb >> (8 * j)) & 0xFF, h = (qh >> (8 * j)) & 0xFF;
        v[0][j] = d * (float)(sc[0] * ((int)((a & 0xF) | ((h & 3) << 4)) - 32));
        v[1][j] = d * (float)(sc[2] * ((int)((c & 0xF) | (((h >> 2) & 3) << 4)) - 32));
        v[2][j] = d * (float)(sc[4] * ((int)((a >> 4) | (((h >> 4) & 3) << 4)) - 32));
        v[3][j] = d * (float)(sc[6] * ((int)((c >> 4) | (((h >> 6) & 3) << 4)) - 32));
    }
    uint2* o = reinterpret_cast<uint2*>(out + (i / 16) * 256 + 128 * n + 4 * k);
    for (int run = 0; run < 4; run++) o[8 * run] = pack4_sat(v[run][0], v[run][1], v[run][2], v[run][3]);
}

#include "normalization.cuh"

// RMS normalization of n rows of width dim. One block per row: grid = n. blockDim.x is a
// multiple of 32, at most 256; wide rows use more warps.
extern "C" __global__ void rms_norm(const float* x, const float* __restrict__ gain, float* out,
                                    int n, int dim, float eps) {
    __shared__ NormPartial partial;
    const float* xr = x + (size_t)blockIdx.x * dim;
    float* outr = out + (size_t)blockIdx.x * dim;
    normalize_rms_row(xr, gain, outr, dim, eps, partial);
}

// Normalization of n rows of width dim to zero mean and unit variance, then gain and bias.
// One block per row, as rms_norm. `out` may be `x`.
extern "C" __global__ void layer_norm(const float* x, const float* __restrict__ gain,
                                      const float* __restrict__ bias, float* out, int n, int dim,
                                      float eps) {
    __shared__ NormPartial partial;
    const int tid = threadIdx.x, B = blockDim.x;
    const float* xr = x + (size_t)blockIdx.x * dim;
    float* outr = out + (size_t)blockIdx.x * dim;
    const bool vec = (dim & 3) == 0 && ((((size_t)xr | (size_t)gain | (size_t)bias | (size_t)outr) & 15) == 0);
    const int n4 = dim >> 2;
    if (vec && n4 <= B * NORM_REG_CHUNKS) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* g4 = reinterpret_cast<const float4*>(gain);
        const float4* b4 = reinterpret_cast<const float4*>(bias);
        float4* o4 = reinterpret_cast<float4*>(outr);
        float4 reg[NORM_REG_CHUNKS];
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < NORM_REG_CHUNKS; k++) {
            const int i = tid + k * B;
            if (i < n4) {
                const float4 v = x4[i];
                reg[k] = v;
                s += (v.x + v.y) + (v.z + v.w);
            }
        }
        const float mean = block_sum(s, partial.f) / (float)dim;
        float ss = 0.0f;
        if (isfinite(mean)) {
            #pragma unroll
            for (int k = 0; k < NORM_REG_CHUNKS; k++) {
                const int i = tid + k * B;
                if (i < n4) {
                    const float4 v = reg[k];
                    const float dx = v.x - mean, dy = v.y - mean, dz = v.z - mean, dw = v.w - mean;
                    ss += dx * dx + dy * dy + dz * dz + dw * dw;
                }
            }
            ss = block_sum(ss, partial.f);
        }
        if (refine_layer_norm(mean, ss, dim)) {
            layer_norm_f64([=](int i) { return xr[i]; }, gain, bias, outr, dim, eps, partial.d);
            return;
        }
        const float scale = rsqrtf(ss / (float)dim + eps);
        #pragma unroll
        for (int k = 0; k < NORM_REG_CHUNKS; k++) {
            const int i = tid + k * B;
            if (i < n4) {
                const float4 v = reg[k], g = g4[i], b = b4[i];
                o4[i] = make_float4((v.x - mean) * scale * g.x + b.x, (v.y - mean) * scale * g.y + b.y,
                                    (v.z - mean) * scale * g.z + b.z, (v.w - mean) * scale * g.w + b.w);
            }
        }
        return;
    }
    float s = 0.0f;
    for (int i = tid; i < dim; i += B) s += xr[i];
    const float mean = block_sum(s, partial.f) / (float)dim;
    float ss = 0.0f;
    if (isfinite(mean)) {
        for (int i = tid; i < dim; i += B) ss += (xr[i] - mean) * (xr[i] - mean);
        ss = block_sum(ss, partial.f);
    }
    if (refine_layer_norm(mean, ss, dim)) {
        layer_norm_f64([=](int i) { return xr[i]; }, gain, bias, outr, dim, eps, partial.d);
        return;
    }
    const float scale = rsqrtf(ss / (float)dim + eps);
    for (int i = tid; i < dim; i += B) outr[i] = (xr[i] - mean) * scale * gain[i] + bias[i];
}

// ---------------------------------------------------------------------------------------------
// Fused steps of a layer. Decoding a token launches a few hundred small kernels, and each costs
// more to launch than to run; these do in one launch what several did.
// ---------------------------------------------------------------------------------------------

// A row can be shared among the blocks of a grid row: block b of k takes every k-th stretch of
// blockDim elements. What needs the whole row (its sum of squares) each block computes for
// itself, which costs less than waiting for one block to do everything.
#define SHARE_BEGIN (threadIdx.x + blockDim.x * blockIdx.x)
#define SHARE_STEP (blockDim.x * gridDim.x)

// rms_norm followed by quantization, without the floats in between. With blocks of whole warps,
// the lanes of a warp always hold groups of 32. grid = (blocks per row, n).
extern "C" __global__ void norm_quantize(const float* __restrict__ x, const float* __restrict__ gain,
                                         RowCode* __restrict__ xq, float* __restrict__ xd, float* __restrict__ xs,
                                         int dim, float eps) {
    __shared__ NormPartial partial;
    const size_t t = blockIdx.y;
    const bool aligned = (dim & 31) == 0 && ((size_t)xq & (4 * sizeof(RowCode) - 1)) == 0;
    rms_row(x + t * dim, gain, dim, eps, partial, aligned, blockIdx.x, gridDim.x,
            [=](int i, float v) { quantize_group(v, t, i, dim, xq, xd, xs); },
            [=](int i, float4 v) { quantize_group4(v, t, i, dim, xq, xd, xs); });
}

// The same, and the normalized floats kept as well: for rows whose products are some for the
// integer kernels and some for the float ones (a layer with float16 weights beside quantized
// ones), in place of separate normalization and quantization.
extern "C" __global__ void norm_quantize_keep(const float* x, const float* __restrict__ gain,
                                              float* out, RowCode* __restrict__ xq, float* __restrict__ xd,
                                              float* __restrict__ xs, int dim, float eps) {
    __shared__ NormPartial partial;
    const size_t t = blockIdx.y;
    float* row = out + t * dim;
    const bool aligned = (dim & 31) == 0 && ((size_t)xq & (4 * sizeof(RowCode) - 1)) == 0 && ((size_t)row & 15) == 0;
    rms_row(x + t * dim, gain, dim, eps, partial, aligned, blockIdx.x, gridDim.x,
            [=](int i, float v) {
                row[i] = v;
                quantize_group(v, t, i, dim, xq, xd, xs);
            },
            [=](int i, float4 v) {
                reinterpret_cast<float4*>(row)[i] = v;
                quantize_group4(v, t, i, dim, xq, xd, xs);
            });
}

// rms_norm producing both float16 for cuBLAS and integer activations for
// mixed projection groups in one pass.
extern "C" __global__ void norm_quantize_half(const float* __restrict__ x, const float* __restrict__ gain,
                                              __half* __restrict__ outHalf, RowCode* __restrict__ xq,
                                              float* __restrict__ xd, float* __restrict__ xs, int dim, float eps) {
    __shared__ NormPartial partial;
    const size_t t = blockIdx.y;
    __half* row = outHalf + t * dim;
    const bool aligned = (dim & 31) == 0 && ((size_t)xq & (4 * sizeof(RowCode) - 1)) == 0 && ((size_t)row & 7) == 0;
    rms_row(x + t * dim, gain, dim, eps, partial, aligned, blockIdx.x, gridDim.x,
            [=](int i, float v) {
                row[i] = saturated(v);
                quantize_group(v, t, i, dim, xq, xd, xs);
            },
            [=](int i, float4 v) {
                reinterpret_cast<uint2*>(row)[i] = pack4_sat(v.x, v.y, v.z, v.w);
                quantize_group4(v, t, i, dim, xq, xd, xs);
            });
}

// Quantize act(gate) * up. One warp per group of 32, grid = (ceil(dim / 256), n).
extern "C" __global__ void gated_quantize(const float* gate, const float* up, RowCode* xq, float* xd, float* xs, int dim,
                                          int which) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const size_t t = blockIdx.y;
    quantize_group(gated_value(gate[t * dim + i], up[t * dim + i], which), t, i, dim, xq, xd, xs);
}

// Product rows may be in router order or grouped by expert. Every group-table
// entry carries its slot base, including the later rows of a repeated expert.
extern "C" __global__ void expert_gated_quantize(const float* gate, const float* up, RowCode* xq, float* xd, float* xs, int dim,
                                          int which, const u8* const* bases, const ExpertGroup* groups, size_t gateAt, size_t upAt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const size_t t = blockIdx.y;
    const u8* base = groups ? groups[t].base : bases[t];
    const float g = gate[t * dim + i] + reinterpret_cast<const float*>(base + gateAt)[i];
    const float u = up[t * dim + i] + reinterpret_cast<const float*>(base + upAt)[i];
    quantize_group(gated_value(g, u, which), t, i, dim, xq, xd, xs);
}

// gated for a batch's slots with the gate and up biases of each slot's expert, which `bases`
// has in the order of the rows: one pass over the products where adding the biases first was
// two more (add_bias, a launch for every expert). grid = (ceil(dim / 256), rows), block = 256.
extern "C" __global__ void expert_gated_bias(float* gate, const float* up, int dim, int which, const u8* const* bases,
                                             size_t gateAt, size_t upAt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const size_t t = blockIdx.y;
    const u8* base = bases[t];
    const float g = gate[t * dim + i] + reinterpret_cast<const float*>(base + gateAt)[i];
    const float u = up[t * dim + i] + reinterpret_cast<const float*>(base + upAt)[i];
    gate[t * dim + i] = gated_value(g, u, which);
}

// rms_norm followed by to_half, and gated followed by to_half, without the floats in between:
// for rows whose products all go to cuBLAS. A thousand rows of activations are a few tens of
// megabytes, and these steps take as long as the card's memory needs to move them, so what
// counts is how often they are moved. Grids as norm_quantize and as to_half.
extern "C" __global__ void norm_half(const float* __restrict__ x, const float* __restrict__ gain,
                                     __half* __restrict__ out, int dim, float eps) {
    __shared__ NormPartial partial;
    const size_t t = blockIdx.y;
    __half* row = out + t * dim;
    rms_row(x + t * dim, gain, dim, eps, partial, ((size_t)row & 7) == 0, blockIdx.x, gridDim.x,
            [=](int i, float v) { row[i] = saturated(v); },
            [=](int i, float4 v) { reinterpret_cast<uint2*>(row)[i] = pack4_sat(v.x, v.y, v.z, v.w); });
}

extern "C" __global__ void gated_half(const float* gate, const float* up, __half* out, size_t elems, int which) {
    CONVERT_PROLOGUE
    out[i] = saturated(gated_value(gate[i], up[i], which));
}

// x = (x + y') * factor, with y' = rms_norm(y) * gain where a gain is given, else y.
// grid = (blocks per row, n).
extern "C" __global__ void residual(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ gain,
                                    int dim, float eps, float factor) {
    __shared__ NormPartial partial;
    const size_t t = blockIdx.y;
    const int tid = threadIdx.x, B = blockDim.x;
    float* xr = x + t * dim;
    const float* yr = y + t * dim;
    const bool vec = (dim & 3) == 0 && ((((size_t)xr | (size_t)yr | (size_t)gain) & 15) == 0);
    const int n4 = dim >> 2;
    if (gain && vec && gridDim.x == 1 && n4 <= B * NORM_REG_CHUNKS) {
        float4* x4 = reinterpret_cast<float4*>(xr);
        const float4* y4 = reinterpret_cast<const float4*>(yr);
        const float4* g4 = reinterpret_cast<const float4*>(gain);
        float4 reg[NORM_REG_CHUNKS];
        float ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < NORM_REG_CHUNKS; k++) {
            const int i = tid + k * B;
            if (i < n4) {
                const float4 v = y4[i];
                reg[k] = v;
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        ss = block_sum(ss, partial.f);
        if (isinf(ss)) {
            const double scale64 = rms_scale_f64(yr, dim, eps, partial.d);
            for (int i = tid; i < dim; i += B) xr[i] = (xr[i] + (float)((double)yr[i] * scale64) * gain[i]) * factor;
            return;
        }
        const float scale = rsqrtf(ss / (float)dim + eps);
        #pragma unroll
        for (int k = 0; k < NORM_REG_CHUNKS; k++) {
            const int i = tid + k * B;
            if (i < n4) {
                const float4 xv = x4[i], yv = reg[k], g = g4[i];
                x4[i] = make_float4((xv.x + yv.x * scale * g.x) * factor, (xv.y + yv.y * scale * g.y) * factor,
                                    (xv.z + yv.z * scale * g.z) * factor, (xv.w + yv.w * scale * g.w) * factor);
            }
        }
        return;
    }
    float scale = 1.0f;
    if (gain) {
        float ss = vec ? vec_sum_sq(yr, dim) : 0.0f;
        if (!vec) for (int i = tid; i < dim; i += B) ss += yr[i] * yr[i];
        ss = block_sum(ss, partial.f);
        if (isinf(ss)) {
            const double scale64 = rms_scale_f64(yr, dim, eps, partial.d);
            for (int i = SHARE_BEGIN; i < dim; i += SHARE_STEP)
                xr[i] = (xr[i] + (float)((double)yr[i] * scale64) * gain[i]) * factor;
            return;
        }
        scale = rsqrtf(ss / (float)dim + eps);
    }
    if (vec) {
        float4* x4 = reinterpret_cast<float4*>(xr);
        const float4* y4 = reinterpret_cast<const float4*>(yr);
        if (gain) {
            const float4* g4 = reinterpret_cast<const float4*>(gain);
            for (int i = SHARE_BEGIN; i < n4; i += SHARE_STEP) {
                const float4 xv = x4[i], yv = y4[i], g = g4[i];
                x4[i] = make_float4((xv.x + yv.x * scale * g.x) * factor, (xv.y + yv.y * scale * g.y) * factor,
                                    (xv.z + yv.z * scale * g.z) * factor, (xv.w + yv.w * scale * g.w) * factor);
            }
        } else {
            for (int i = SHARE_BEGIN; i < n4; i += SHARE_STEP) {
                const float4 xv = x4[i], yv = y4[i];
                x4[i] = make_float4((xv.x + yv.x) * factor, (xv.y + yv.y) * factor,
                                    (xv.z + yv.z) * factor, (xv.w + yv.w) * factor);
            }
        }
    } else {
        for (int i = SHARE_BEGIN; i < dim; i += SHARE_STEP) xr[i] = (xr[i] + (gain ? yr[i] * scale * gain[i] : yr[i])) * factor;
    }
}

#include "head_vector.cuh"
// The queries of n rows made ready for attention, in place: rms_norm per head and rope in one
// launch. grid = n * heads, blockDim = headDim / 2 rounded up to whole warps.
extern "C" __global__ void prepare_queries(float* q, const float* gain, const double* invFreq, int heads, int headDim,
                                           int pos0, int lead, const int* at, const int* axes, float eps) {
    __shared__ float partial[8];
    float* v = q + (size_t)blockIdx.x * headDim;
    head_vector(v, v, gain, invFreq, headDim, blockIdx.x / heads, pos0, lead, at, axes, eps, partial);
}

// Keys (block row 0) and values (block row 1) of n rows into the cache: keys normalized and
// turned, values normalized, each where a gain is given. grid = (n * kvHeads, 2).
#define STORE_KV(NAME, KV)                                                                               \
    extern "C" __global__ void NAME(const float* k, const float* v, KV* kc, KV* vc, const float* gainK,  \
                                    const float* gainV, const double* invFreq, int kvHeads, int headDim, \
                                    int pos0, int lead, const int* at, const int* axes, float eps) { \
        __shared__ float partial[8];                                                                     \
        const size_t o = (size_t)blockIdx.x * headDim;                                                   \
        const int row = blockIdx.x / kvHeads;                                                            \
        if (blockIdx.y == 0)                                                                             \
            head_vector(k + o, kc + o, gainK, invFreq, headDim, row, pos0, lead, at, axes, eps, partial); \
        else                                                                                             \
            head_vector(v + o, vc + o, gainV, (const double*)0, headDim, row, pos0, lead, at, axes, eps, partial); \
    }

STORE_KV(store_kv_f32, float)
STORE_KV(store_kv_f16, __half)

// prepare_queries and store_kv in one launch, for the rows of one sequence: of the blocks of a
// row the first `heads` take its query heads, the next `kvHeads` its keys and the last its
// values. A launch less in every layer, which is what such small kernels cost.
// grid = n * (heads + 2 * kvHeads).
#define PREPARE_QKV(NAME, KV)                                                                            \
    extern "C" __global__ void NAME(float* q, const float* k, const float* v, KV* kc, KV* vc, const float* gainQ, \
                                    const float* gainK, const float* gainV, const double* invFreq, int heads, \
                                    int kvHeads, int headDim, int pos0, int lead, const int* at, const int* axes, \
                                    float eps) {                                                         \
        __shared__ float partial[8];                                                                     \
        const int each = heads + 2 * kvHeads, row = blockIdx.x / each, which = blockIdx.x % each;        \
        if (which < heads) {                                                                             \
            float* h = q + ((size_t)row * heads + which) * headDim;                                      \
            head_vector(h, h, gainQ, invFreq, headDim, row, pos0, lead, at, axes, eps, partial);         \
        } else if (which < heads + kvHeads) {                                                            \
            const size_t o = ((size_t)row * kvHeads + which - heads) * headDim;                          \
            head_vector(k + o, kc + o, gainK, invFreq, headDim, row, pos0, lead, at, axes, eps, partial); \
        } else {                                                                                         \
            const size_t o = ((size_t)row * kvHeads + which - heads - kvHeads) * headDim;                \
            head_vector(v + o, vc + o, gainV, (const double*)0, headDim, row, pos0, lead, at, axes, eps, partial); \
        }                                                                                                \
    }

PREPARE_QKV(prepare_qkv_f32, float)
PREPARE_QKV(prepare_qkv_f16, __half)

// When many sequences advance by one token each, every row of a pass belongs to another
// sequence: it has its own position and its own cache. The kernels below take such rows in one
// launch, as the ones above take the rows of one sequence. Where each row is, they read from a
// table that holds for one pass (`RowPlace`); the caches are float16.

// As prepare_queries. grid = n * heads.
extern "C" __global__ void prepare_queries_rows(float* q, const float* gain, const double* invFreq, int heads, int headDim,
                                                const RowPlace* rows, int lead, float eps) {
    __shared__ float partial[8];
    float* v = q + (size_t)blockIdx.x * headDim;
    head_vector(v, v, gain, invFreq, headDim, 0, (int)rows[blockIdx.x / heads].pos, lead, (const int*)0, (const int*)0, eps, partial);
}

// As store_kv, each row into the cache of its sequence, whose layer starts `layer` bytes in.
// grid = (n * kvHeads, 2).
extern "C" __global__ void store_kv_rows(const float* k, const float* v, const RowPlace* rows, size_t layer, const float* gainK,
                                         const float* gainV, const double* invFreq, int kvHeads, int headDim, int lead,
                                         float eps) {
    __shared__ float partial[8];
    const RowPlace place = rows[blockIdx.x / kvHeads];
    const size_t from = (size_t)blockIdx.x * headDim;
    const size_t to = ((size_t)place.pos * kvHeads + blockIdx.x % kvHeads) * headDim;
    if (blockIdx.y == 0)
        head_vector(k + from, reinterpret_cast<__half*>(reinterpret_cast<char*>(place.k) + layer) + to, gainK, invFreq, headDim, 0, (int)place.pos,
                    lead, (const int*)0, (const int*)0, eps, partial);
    else
        head_vector(v + from, reinterpret_cast<__half*>(reinterpret_cast<char*>(place.v) + layer) + to, gainV, (const double*)0, headDim, 0,
                    (int)place.pos, lead, (const int*)0, (const int*)0, eps, partial);
}

// Rotary position embedding. One thread per rotated pair; which components a pair is, `lead`
// says as in head_vector.
// The angle is formed in double precision and reduced to one turn before the float sin/cos,
// which keeps it accurate at large positions.
// Row t is at position pos0 + t, unless `at` is given: then pair i turns by position
// at[3 * t + axes[i]] of the row, and not at all where axes[i] is negative.
extern "C" __global__ void rope(float* x, const double* invFreq, int n, int heads, int headDim, int pos0, int lead,
                                const int* at, const int* axes) {
    const int half = headDim / 2;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n * heads * half) return;
    const int i = (int)(idx % half);
    const size_t th = idx / half;
    const int t = (int)(th / heads);
    const double invTwoPi = 0.15915494309189533577;
    const double twoPi = 6.2831853071795864769;
    if ((lead >= 0 && i >= lead) || (at && axes[i] < 0)) return;
    const double angle = (double)(at ? at[3 * t + axes[i]] : pos0 + t) * invFreq[i];
    const double reduced = fma(-twoPi, floor(angle * invTwoPi), angle);
    float sn, c;
    sincosf((float)reduced, &sn, &c);
    float* a = x + th * headDim + (i < lead ? i : 2 * i);
    const int other = i < lead ? lead : 1;
    const float xa = a[0], xb = a[other];
    a[0] = xa * c - xb * sn;
    a[other] = xa * sn + xb * c;
}

// Multiplies every component of row t, at position pos0 + t, by 1 + scale * log(1 + floor(position / context)). grid = rows.
extern "C" __global__ void scale_queries(float* q, int width, int pos0, float scale, int context) {
    const int steps = (pos0 + (int)blockIdx.x) / context;
    const float factor = (float)(1.0 + (double)scale * log1p((double)steps));
    float* row = q + (size_t)blockIdx.x * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) row[i] *= factor;
}

// Adjacent lanes read adjacent components of a key. A full warp takes part
// in every shuffle, repeating the last key for any missing groups at the end.
template<int LANES>
__device__ __forceinline__ float stripe_scores(const float* q, const __half* k, float* scores,
                                               unsigned count, size_t width, int dim, float scale) {
    const int lane = threadIdx.x % LANES;
    const int group = (threadIdx.x % WARP) / LANES;
    const unsigned start = (threadIdx.x / WARP) * (WARP / LANES);
    float mx = __int_as_float(0xff800000);
    for (unsigned first = start; first < count; first += blockDim.x / LANES) {
        const unsigned j = first + group;
        const __half* key = k + min(j, count - 1) * width;
        float dot = 0.0f;
        for (int d = lane; d < dim; d += LANES) dot += q[d] * __half2float(key[d]);
        for (int offset = LANES / 2; offset > 0; offset /= 2)
            dot += __shfl_down_sync(0xffffffffu, dot, offset, LANES);
        if (lane == 0 && j < count) {
            const float score = CAPPED(dot * scale);
            scores[j] = score;
            mx = fmaxf(mx, score);
        }
    }
    return mx;
}

// Causal grouped-query attention for head widths without a specialized row kernel.
// One block of 1,024 threads per (head, query), one warp per narrow component.
// Scores have one slot per visible key, indexed from the left edge of the window.
extern "C" __global__ void __launch_bounds__(1024) attention_f16(const float* q, const __half* kc, const __half* vc, float* scores,
                                         float* out, int pos0, int heads, int kvHeads, int headDim,
                                         int stride, float scale, int window, const float* sinks) {
    __shared__ float partial[WARP], red[1024];
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, B = blockDim.x;
    const unsigned len = pos0 + t + 1, count = min(len, (unsigned)window);
    const size_t th = (size_t)t * heads + h;
    const size_t kvWidth = (size_t)kvHeads * headDim;
    const size_t kv = (len - count) * kvWidth + (h / (heads / kvHeads)) * (size_t)headDim;
    const float* qv = q + th * headDim;
    float* sc = scores + th * stride;

    // Choose one, four or eight lanes per key as a row gets wider.
    const float local = headDim < 16 ? stripe_scores<1>(qv, kc + kv, sc, count, kvWidth, headDim, scale)
                      : headDim < 32 ? stripe_scores<4>(qv, kc + kv, sc, count, kvWidth, headDim, scale)
                                     : stripe_scores<8>(qv, kc + kv, sc, count, kvWidth, headDim, scale);
    const float mx = block_max(local, partial);

    float sum = 0.0f;
    for (unsigned j = tid; j < count; j += B) {
        const float e = sc[j] == mx ? 1.0f : expf(sc[j] - mx);
        sc[j] = e;
        sum += e;
    }
    const float inv = sink_div(1.0f, block_sum(sum, partial), mx, sinks, h);

    // Only full stripes contribute. The final partial stripe still joins the barrier.
    const int stripes = B / headDim, stripe = tid / headDim, d = tid % headDim;
    float acc = 0.0f;
    if (stripe < stripes) {
        const __half* v = vc + kv + d;
        for (unsigned j = stripe; j < count; j += stripes) acc += sc[j] * __half2float(v[j * kvWidth]);
    }
    red[tid] = acc;
    __syncthreads();
    // For narrow heads a warp sums the stripes for each component.
    if (headDim < WARP) {
        const int component = tid / WARP, lane = tid % WARP;
        if (component < headDim) {
            float sum = 0.0f;
            for (int s = lane; s < stripes; s += WARP) sum += red[s * headDim + component];
            sum = warp_sum(sum);
            if (lane == 0) out[th * headDim + component] = sum * inv;
        }
    } else if (tid < headDim) {
        for (int s = 1; s < stripes; ++s) acc += red[s * headDim + tid];
        out[th * headDim + tid] = acc * inv;
    }
}

// A finite float product is a multiple of 2^-298 below 2^256. One warp
// covers that range in 32 digits of 18 bits. Each lane can sum its signed
// digit over even INT_MAX products in double without losing a bit. Combine
// from the top down so large terms cancel before small ones are rounded.
__device__ __noinline__ double wide_score(const float* q, const float* k, int dim, float scale) {
    const double shift = ldexp(1.0, 298 - 18 * (int)(threadIdx.x % WARP));
    double digit = 0.0, score = 0.0;
    for (int d = 0; d < dim; ++d) {
        const double term = (double)q[d] * k[d];
        if (isfinite(term)) {
            const double units = trunc(term * shift);
            digit += units - trunc(units * 0x1p-18) * 0x1p18;
        } else score += term;
    }
    for (int lane = WARP - 1; lane >= 0; --lane)
        score = score * 0x1p18 + __shfl_sync(0xffffffffu, digit, lane);
    score = (score * 0x1p-298) * scale;
#ifdef SOFT_CAP
    return CAPPED((float)score);
#else
    return score;
#endif
}

// Even when a probability underflows in float, its product with a value may be
// representable. Retain the ordinary row's FP32 exponential and reduction order.
__device__ __forceinline__ double score_mass(double score, double top) {
    if (score == top) return 1.0;
    const double gap = score - top;
    return gap < -80.0 ? exp(gap) : expf((float)gap);
}

// Exact row path. One 256-thread block per query head. Target four resident
// blocks to allow enough independent FP64 value sums. Warps score keys from the
// query's lower mask edge; the same lane always sums the same components. The output sum
// visits just the visible values, in logical order even when the cache was copied from a ring.
extern "C" __global__ void __launch_bounds__(256, 4) attention(const float* q, const float* kc, const float* vc, double* scores,
        float* out, int pos0, int heads, int kvHeads, int headDim,
        int stride, float scale, int window, int end, const float* sinks) {
    __shared__ double partial[WARP];
    __shared__ double masses[WARP];
    const int tid = threadIdx.x, lane = tid % WARP, warp = tid / WARP, warps = blockDim.x / WARP;
    const int head = blockIdx.x, here = pos0 + blockIdx.y + 1;
    const int lo = max(0, here - window);
    const unsigned count = attention_until(here, window, end) - lo;
    const size_t query = (size_t)blockIdx.y * heads + head;
    const size_t kvWidth = (size_t)kvHeads * headDim;
    const size_t kv = (size_t)lo * kvWidth + (head / (heads / kvHeads)) * (size_t)headDim;
    const float* queryHead = q + query * headDim;
    double* sc = scores + query * stride;

    bool overflow = false;
    float mx = __int_as_float(0xff800000);
    for (unsigned j = warp; j < count; j += warps) {
        const float* key = kc + kv + j * kvWidth;
        float dot = 0.0f;
        for (int d = lane; d < headDim; d += WARP) dot += queryHead[d] * key[d];
        const float scaled = warp_sum(dot) * scale;
        if (lane == 0) {
            overflow |= !isfinite(scaled);
            const float score = CAPPED(scaled);
            sc[j] = score;
            mx = fmaxf(mx, score);
        }
    }
    if (lane == 0) partial[warp] = mx;
    const double sink = sinks ? sinks[head] : __int_as_float(0xff800000);
    double top = sink;
    if (__syncthreads_or(overflow)) {
        // Use one precision for all the keys of this query, even across warps.
        for (unsigned j = warp; j < count; j += warps) {
            const double score = wide_score(queryHead, kc + kv + j * kvWidth, headDim, scale);
            if (lane == 0) {
                sc[j] = score;
                top = fmax(top, score);
            }
        }
        if (lane == 0) partial[warp] = top;
        __syncthreads();
    }
    for (int w = 0; w < warps; ++w) top = fmax(top, partial[w]);

    double sum = 0.0;
    for (unsigned j = tid; j < count; j += blockDim.x) {
        const double e = score_mass(sc[j], top);
        sc[j] = e;
        sum += e;
    }
    for (int offset = WARP / 2; offset > 0; offset /= 2) sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0) masses[warp] = sum;
    __syncthreads();
    double total = sink == __int_as_float(0xff800000) ? 0.0 : score_mass(sink, top);
    for (int w = 0; w < warps; ++w) total += masses[w];
    // A long uniform row should reproduce a constant value. Accumulating
    // thousands of individually normalized FP32 terms loses that invariant.
    for (int d = tid; d < headDim; d += blockDim.x) {
        double value = 0.0;
        #pragma unroll 16
        for (unsigned j = 0; j < count; ++j) value += sc[j] * vc[kv + j * kvWidth + d];
        out[query * headDim + d] = (float)(value / total);
    }
}

#include "attention_once.cuh"

struct LinearHalfRows {
    const __half* k;
    const __half* v;
    CacheView view;
    __device__ __forceinline__ HalfPair pair(unsigned j, size_t width) const {
        const size_t off = (size_t)view.slot(j) * width;
        return {k + off, v + off};
    }
};

#define ATTENTION_ONCE(G, E)                                                                         \
    extern "C" __global__ void attention_once_g##G##_e##E(                                           \
        const float* q, const __half* kc, const __half* vc, float* partial, float* out, int pos0,    \
        int heads, int kvHeads, float scale, int window, int slices, int share, const float* sinks,   \
        unsigned first, unsigned capacity) {                                                         \
        __shared__ float shReduce[ONCE_SHMEM(G, E)];                                                 \
        attention_once<G, E>(shReduce, q, LinearHalfRows{kc, vc, {first, capacity}}, partial, out, pos0 + blockIdx.y + 1, heads, \
                             kvHeads, scale, window, slices, share, sinks);                                 \
    }                                                                                                \
    /* The same for rows of different sequences (see RowPlace); `layer` as in store_kv_rows. */      \
    extern "C" __global__ void attention_once_rows_g##G##_e##E(                                      \
        const float* q, const RowPlace* rows, size_t layer, float* partial, float* out, int heads,   \
        int kvHeads, float scale, int window, int slices, int share, const float* sinks) {                               \
        __shared__ float shReduce[ONCE_SHMEM(G, E)];                                                 \
        const RowPlace place = rows[blockIdx.y];                                                     \
        const LinearHalfRows cache{reinterpret_cast<const __half*>(reinterpret_cast<const u8*>(place.k) + layer), \
                                   reinterpret_cast<const __half*>(reinterpret_cast<const u8*>(place.v) + layer), {0, 0}}; \
        attention_once<G, E>(shReduce, q, cache,                                                     \
                             partial, out, (unsigned)place.pos + 1, heads, kvHeads, scale, window, slices, share, sinks); \
    }

ONCE_SHAPES(ATTENTION_ONCE)

// Combines the slices `attention_once` wrote to `partial`, per (row, block of G heads):
// grid = (blocks per row, n). With `stripes` > 1 a block has G * headDim * stripes threads and
// each stripe takes every `stripes`-th slice; otherwise its threads share the components.
extern "C" __global__ void attention_merge(float* partial, float* out, int heads, int blocks,
                                           int headDim, int slices, int stripes, const float* sinks) {
    __shared__ float red[1024];
    const int part = blockIdx.x, t = blockIdx.y, G = heads / blocks, GH = G * headDim;
    const int tid = threadIdx.x, B = blockDim.x;
    float* base = partial + ((size_t)t * blocks + part) * slices * (size_t)(GH + 2 * G);
    const float* sums = base + (size_t)2 * G * slices;
    // The share of each slice in the whole takes the place of its largest score.
    if (G == 1 && B >= WARP) {
        if (tid < WARP) {
            float* m = base;
            const float* sm = m + slices;
            float mx = AG_NEG;
            bool any = false;
            for (int p = tid; p < slices; p += WARP)
                if (sm[p] > 0.0f) { mx = any ? fmaxf(mx, m[p]) : m[p]; any = true; }
            #pragma unroll
            for (int o = WARP / 2; o > 0; o >>= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, mx, o);
                const int oa = __shfl_xor_sync(0xffffffffu, any ? 1 : 0, o);
                if (oa) { mx = any ? fmaxf(mx, om) : om; any = true; }
            }
            float den = 0.0f;
            for (int p = tid; p < slices; p += WARP)
                den += (sm[p] > 0.0f ? (m[p] == mx ? 1.0f : expf(m[p] - mx)) : 0.0f) * sm[p];
            #pragma unroll
            for (int o = WARP / 2; o > 0; o >>= 1) den += __shfl_xor_sync(0xffffffffu, den, o);
            __syncwarp();
            for (int p = tid; p < slices; p += WARP)
                m[p] = sink_div(sm[p] > 0.0f ? (m[p] == mx ? 1.0f : expf(m[p] - mx)) : 0.0f, den, mx, sinks, part);
        }
    } else {
        for (int g = tid; g < G; g += B) {
            float* m = base + (2 * g) * slices;
            const float* sm = m + slices;
            float mx = AG_NEG, den = 0.0f;
            bool any = false;
            for (int p = 0; p < slices; p++) if (sm[p] > 0.0f) { mx = any ? fmaxf(mx, m[p]) : m[p]; any = true; }
            for (int p = 0; p < slices; p++) den += (sm[p] > 0.0f ? (m[p] == mx ? 1.0f : expf(m[p] - mx)) : 0.0f) * sm[p];
            for (int p = 0; p < slices; p++) m[p] = sink_div(sm[p] > 0.0f ? (m[p] == mx ? 1.0f : expf(m[p] - mx)) : 0.0f, den, mx, sinks, part * G + g);
        }
    }
    __syncthreads();
    float* o = out + ((size_t)t * heads + (size_t)part * G) * headDim;
    if (stripes == 1) {
        for (int i = tid; i < GH; i += B) {
            const float* f = base + (2 * (i / headDim)) * slices;
            float num = 0.0f;
            for (int p = 0; p < slices; p++) num += f[p] * sums[(size_t)p * GH + i];
            o[i] = num;
        }
    } else {
        const int i = tid % GH, s = tid / GH;
        const float* f = base + (2 * (i / headDim)) * slices;
        float num = 0.0f;
        for (int p = s; p < slices; p += stripes) num += f[p] * sums[(size_t)p * GH + i];
        red[tid] = num;
        __syncthreads();
        if (s == 0) {
            float total = 0.0f;
            for (int k = 0; k < stripes; k++) total += red[i + k * GH];
            o[i] = total;
        }
    }
}

// Row-wise causal softmax for batched attention. `scores` is [heads][n][positions]; row t of
// every head keeps the last `window` positions up to pos0 + t and is zero elsewhere in
// 0 .. pos0 + n. With `end` > 0 the rows are not causal: each keeps the positions from the
// start of its window up to `end`, and the scores reach that far. The probabilities go to
// `probs`, as float16 for the product with float16 values. The scores come scaled, and are
// soft-capped here where the model has a cap. grid = (n, heads).
extern "C" __global__ void causal_softmax_f16(float* scores, __half* probs, int n, int pos0, int positions, int window, int end, const float* sinks) {
    __shared__ float red[WARP];
    // Warp zero can reuse red[0] for its sum while other warps still read the maximum.
    __shared__ float maximum;
    const int t = blockIdx.x, tid = threadIdx.x, B = blockDim.x, lane = tid & 31, warp = tid >> 5, W = B >> 5;
    const size_t row = ((size_t)blockIdx.y * n + t) * positions;
    float* sc = scores + row;
    __half* pr = probs + row;
    const int here = pos0 + t + 1, len = attention_until(here, window, end);
    const int total = end == 0 ? pos0 + n : abs(end), lo = max(0, here - window);

    float mx = __int_as_float(0xff800000);
    for (int j = lo + tid; j < len; j += B) {
        const float v = CAPPED(sc[j]);
        sc[j] = v;
        mx = fmaxf(mx, v);
    }
    for (int o = WARP / 2; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, o));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float m = lane < W ? red[lane] : __int_as_float(0xff800000);
        for (int o = WARP / 2; o > 0; o >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
        if (lane == 0) maximum = m;
    }
    __syncthreads();
    mx = maximum;

    float sum = 0.0f;
    for (int j = lo + tid; j < len; j += B) {
        const float e = sc[j] == mx ? 1.0f : expf(sc[j] - mx);
        sc[j] = e;
        sum += e;
    }
    sum = warp_sum(sum);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float s = lane < W ? red[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) red[0] = s;
    }
    __syncthreads();
    const float inv = sink_div(1.0f, red[0], mx, sinks, blockIdx.y);
    for (int j = tid; j < total; j += B) put(pr + j, j >= lo && j < len ? sc[j] * inv : 0.0f);
}

// to = from, for stretches that do not overlap. A launch like any other, which the driver's own
// copy is not: that one makes the host wait until the device has done everything before it.
extern "C" __global__ void copy_floats(const float* from, float* to, size_t elems) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elems) to[i] = from[i];
}

// Reads `words` words and does nothing else worth the name: every thread adds up its share
// and a block keeps one sum. For finding out how much the card's cache holds: a stretch read
// twice in a row is read faster the second time if it is still there (Trials).
extern "C" __global__ void read_words(const unsigned* in, unsigned* sums, size_t words) {
    const size_t share = words / ((size_t)gridDim.x * blockDim.x);
    const unsigned* mine = in + ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * share;
    unsigned sum = 0;
    for (size_t i = 0; i < share; i++) sum += mine[i];
    if (threadIdx.x == 0) sums[blockIdx.x] = sum;
}

extern "C" __global__ void add(float* x, const float* y, int elems) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)elems) x[i] += y[i];
}

#include "row_bias.cuh"

// x = act(x), with act as in `gated`.
extern "C" __global__ void activate(float* x, size_t elems, int which) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elems) x[i] = activation(x[i], which);
}

// `elems` values that are vectors of `width` in pairs (first, second, first, second, ...), to
// two buffers of half the size.
extern "C" __global__ void unzip(const float* pairs, float* first, float* second, size_t elems, int width) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elems) return;
    const size_t vector = i / width, to = (vector / 2) * width + i % width;
    if (vector % 2 == 0) first[to] = pairs[i];
    else second[to] = pairs[i];
}

// The Hadamard transform over the root of its size, of blocks of blockDim * 2 values of rows of
// `width`, each value first times its sign where signs are given. One block per block of values:
// grid = elems / (2 * blockDim); a thread takes one pair of values in every round.
// For blocks of 64+ values, the first six butterfly stages (span 1..32, 64 values per warp) run
// entirely in registers via warp shuffles before touching shared memory.
extern "C" __global__ void hadamard(const float* x, float* out, const float* signs, int width) {
    __shared__ float v[1024];
    const int size = 2 * blockDim.x, t = threadIdx.x;
    const size_t base = (size_t)blockIdx.x * size;
    const int woff = (int)(base % (size_t)width);
    if (size >= 64) {
        const int lane = t & 31, warp = t >> 5;
        const int gbase = warp * 64 + lane;
        float a = x[base + gbase] * (signs ? signs[woff + gbase] : 1.0f);
        float b = x[base + gbase + 32] * (signs ? signs[woff + gbase + 32] : 1.0f);
        #pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            const float oa = __shfl_xor_sync(0xffffffffu, a, s);
            const float ob = __shfl_xor_sync(0xffffffffu, b, s);
            const bool hi = (lane & s) != 0;
            a = hi ? (oa - a) : (a + oa);
            b = hi ? (ob - b) : (b + ob);
        }
        const float na = a + b, nb = a - b;
        if (size == 64) {
            const float scale = rsqrtf(64.0f);
            out[base + gbase] = na * scale;
            out[base + gbase + 32] = nb * scale;
            return;
        }
        v[gbase] = na;
        v[gbase + 32] = nb;
        __syncthreads();
        for (int span = 64; span < size; span <<= 1) {
            const int lo = ((t & ~(span - 1)) << 1) | (t & (span - 1));
            const float va = v[lo], vb = v[lo + span];
            v[lo] = va + vb;
            v[lo + span] = va - vb;
            __syncthreads();
        }
        const float scale = rsqrtf((float)size);
        out[base + gbase] = v[gbase] * scale;
        out[base + gbase + 32] = v[gbase + 32] * scale;
    } else {
        for (int i = t; i < size; i += blockDim.x) v[i] = x[base + i] * (signs ? signs[woff + i] : 1.0f);
        __syncthreads();
        for (int span = 1; span < size; span <<= 1) {
            const int lo = ((t & ~(span - 1)) << 1) | (t & (span - 1));
            const float a = v[lo], b = v[lo + span];
            v[lo] = a + b;
            v[lo + span] = a - b;
            __syncthreads();
        }
        const float scale = rsqrtf((float)size);
        for (int i = t; i < size; i += blockDim.x) out[base + i] = v[i] * scale;
    }
}

// Of rows of `width` in src, the `count` values from `from` on, row after row.
extern "C" __global__ void columns(const float* src, float* dst, size_t elems, int width, int from, int count) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elems) dst[i] = src[(i / count) * width + from + i % count];
}

// Every vector of `width` in x times the sigmoid of its entry in `gate`.
extern "C" __global__ void gate_by(float* x, const float* gate, size_t elems, int width) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elems) x[i] /= 1.0f + expf(-gate[i / width]);
}

extern "C" __global__ void scale(float* x, float factor, int elems) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)elems) x[i] *= factor;
}

// A convolution of three by three per channel over a grid of rows x columns cells of `width`:
// one thread per value. Tap t of a channel weighs the neighbour at (t / 3 - 1, t % 3 - 1).
extern "C" __global__ void grid_conv(const float* x, float* out, const float* taps, int columns, int rows, int width) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * columns * width) return;
    const int c = (int)(i % width), cell = (int)(i / width), row = cell / columns, column = cell % columns;
    float sum = 0.0f;
    for (int t = 0; t < 9; t++) {
        const int y = row + t / 3 - 1, x0 = column + t % 3 - 1;
        if (y >= 0 && y < rows && x0 >= 0 && x0 < columns) sum += x[((size_t)y * columns + x0) * width + c] * taps[(size_t)c * 9 + t];
    }
    out[i] = sum;
}

// A convolution of three by three in steps of two over a grid of rows x columns cells of `in`
// channels: one thread per value of the result, which has `made` rows of (columns + 1) / 2
// cells of `out` channels. Tap t weighs the cell at (2j + offset + t / 3, 2p - 1 + t % 3); a
// channel out has a weight per channel in, or one for its own channel (`perChannel`).
extern "C" __global__ void halving_conv(const float* x, float* y, const float* taps, int rows, int columns, int in, int out,
                                        int perChannel, int offset, int made) {
    const int halved = (columns + 1) / 2;
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)made * halved * out) return;
    const int o = (int)(i % out), cell = (int)(i / out), j = cell / halved, p = cell % halved;
    float sum = 0.0f;
    for (int t = 0; t < 9; t++) {
        const int row = 2 * j + offset + t / 3, column = 2 * p - 1 + t % 3;
        if (row < 0 || row >= rows || column < 0 || column >= columns) continue;
        const float* at = x + ((size_t)row * columns + column) * in;
        if (perChannel) {
            sum += at[o] * taps[(size_t)o * 9 + t];
        } else {
            const float* w = taps + ((size_t)o * 9 + t) * in;
            float part = 0.0f;
            for (int c = 0; c < in; c++) part += at[c] * w[c];
            sum += part;
        }
    }
    y[i] = sum;
}

extern "C" __global__ void clamp(float* x, float low, float high, int elems) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)elems) {
        const float v = x[i];
        if (v == v) x[i] = fminf(fmaxf(v, low), high);
    }
}

// x = cap * tanh(x / cap)
extern "C" __global__ void soft_cap(float* x, float cap, int elems) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)elems) x[i] = cap * tanhf(x[i] / cap);
}

// gate = act(gate) * up, with act as `activation` numbers it.
extern "C" __global__ void gated(float* gate, const float* up, int elems, int which) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)elems) gate[i] = gated_value(gate[i], up[i], which);
}

// A convolution along n rows of `width`, channel by channel: one thread per value. Tap j
// weighs the row `behind - j` rows before.
extern "C" __global__ void row_conv(const float* x, float* out, const float* taps, int n, int width, int kernel, int behind) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * width) return;
    const int t = (int)(i / width), c = (int)(i % width);
    float sum = 0.0f;
    for (int j = 0; j < kernel; j++) {
        const int row = t + j - behind;
        if (row >= 0 && row < n) sum += x[(size_t)row * width + c] * taps[(size_t)c * kernel + j];
    }
    out[i] = sum;
}

// Attention in which the distance between two rows counts (Backend.attendByDistance): a block
// per head of a row. Its threads share out the keys in reach for the scores, which become
// shares in place, and then the values of the head for the weighed sum.
#define REACH_MAX 1024
extern "C" __global__ void attend_by_distance(const float* q, const float* qd, const float* k, const float* v, const float* dist,
                                              const float* gain, float* out, int n, int heads, int headDim, int back, int ahead,
                                              int offset, float scale, float cap) {
    __shared__ float share[REACH_MAX];
    __shared__ float partial[8];
    const int i = blockIdx.x / heads, head = (blockIdx.x % heads) * headDim, width = heads * headDim;
    const int first = max(0, i - back), count = min(n - 1, i + ahead) - first + 1;
    const float* qi = q + (size_t)i * width + head;
    const float* qdi = qd + (size_t)i * width + head;
    float most = AG_NEG;
    for (int s = threadIdx.x; s < count; s += blockDim.x) {
        const float* kj = k + (size_t)(first + s) * width + head;
        const float* dj = dist + (size_t)(offset + i - first - s) * width + head;
        float sum = 0.0f;
        for (int d = 0; d < headDim; d++) sum += (gain ? gain[d] : 1.0f) * (qi[d] * kj[d] + qdi[d] * dj[d]);
        sum *= scale;
        if (cap > 0.0f) sum = cap * tanhf(sum / cap);
        share[s] = sum;
        most = fmaxf(most, sum);
    }
    most = block_max(most, partial);
    float total = 0.0f;
    for (int s = threadIdx.x; s < count; s += blockDim.x) {
        share[s] = expf(share[s] - most);
        total += share[s];
    }
    total = block_sum(total, partial);
    for (int d = threadIdx.x; d < headDim; d += blockDim.x) {
        float sum = 0.0f;
        for (int s = 0; s < count; s++) sum += share[s] * v[(size_t)(first + s) * width + head + d];
        out[(size_t)i * width + head + d] = sum / total;
    }
}

#include "spectrogram.cuh"

// ---------------------------------------------------------------------------------------------
// The largest few of a row. A token is sampled from the k largest logits, or is the largest,
// and the logits of a vocabulary are 600 KB to 1 MB to bring to the host and look through there.
// Find the maximum of each chunk in parallel. Greedy decoding returns just the first
// winner. For larger k, the k-th largest of the maxima is a lower bound for the k-th
// largest score. Gather all candidates that reach it and put them in order on the host.
// ---------------------------------------------------------------------------------------------
#define TOP_CHUNK 256

// grid = (chunks, n) of TOP_CHUNK threads. maxima[n x chunks]. `chunk` is a positive multiple
// of TOP_CHUNK (1024 for large vocabularies, 256 for small rows).
extern "C" __global__ void top_maxima(const float* __restrict__ x, float* __restrict__ maxima, int width, int chunks, int chunk) {
    __shared__ float partial[TOP_CHUNK / WARP];
    const size_t t = blockIdx.y;
    const float* row = x + t * width;
    const int start = blockIdx.x * chunk;
    const int count = min(chunk, width - start);
    float v = __int_as_float(0xff800000); // minus infinity beyond the row
    bool any = false;
    if (count == chunk && (chunk & 3) == 0 && ((((size_t)(row + start)) & 15) == 0)) {
        const float4* r4 = reinterpret_cast<const float4*>(row + start);
        const int n4 = chunk >> 2;
        for (int i = threadIdx.x; i < n4; i += TOP_CHUNK) {
            const float4 q = r4[i];
            const float m = fmaxf(fmaxf(q.x, q.y), fmaxf(q.z, q.w));
            v = any ? fmaxf(v, m) : m;
            any = true;
        }
    } else {
        for (int j = threadIdx.x; j < count; j += TOP_CHUNK) {
            const float m = row[start + j];
            v = any ? fmaxf(v, m) : m;
            any = true;
        }
    }
    for (int o = WARP / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (threadIdx.x % WARP == 0) partial[threadIdx.x / WARP] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < TOP_CHUNK / WARP; w++) v = fmaxf(v, partial[w]);
        maxima[t * chunks + blockIdx.x] = v;
    }
}

// Return the first match. A missing value leaves the width as a sentinel.
__device__ __forceinline__ int top_first(int i, int* partial) {
#if __CUDA_ARCH__ >= 800
    i = __reduce_min_sync(0xffffffffu, i);
#else
    for (int o = WARP / 2; o > 0; o >>= 1) i = min(i, __shfl_down_sync(0xffffffffu, i, o));
#endif
    if (threadIdx.x % WARP == 0) partial[threadIdx.x / WARP] = i;
    __syncthreads();
    int first = partial[0];
    for (int w = 1; w < TOP_CHUNK / WARP; w++) first = min(first, partial[w]);
    __syncthreads();
    return first;
}

// One block of TOP_CHUNK threads per row. Find the earliest winning chunk, then its first
// matching element. Recover the original bits even when +0 and -0 tie.
extern "C" __global__ void top_winner(const float* __restrict__ x, const float* __restrict__ maxima,
                                       int* __restrict__ found, int width, int chunks, int chunk) {
    __shared__ float best[TOP_CHUNK / WARP];
    __shared__ int first[TOP_CHUNK / WARP];
    const size_t t = blockIdx.y;
    float v = __int_as_float(0xff800000);
    int c = chunks;
    for (int j = threadIdx.x; j < chunks; j += TOP_CHUNK) {
        const float m = maxima[t * chunks + j];
        if (m > v || (m == v && c == chunks)) {
            c = j;
            v = m;
        }
    }
    const float target = block_max(v, best);
    c = top_first(v == target ? c : chunks, first);
    const float* row = x + t * width;
    const int start = c < chunks ? c * chunk : width;
    const int count = min(width - start, chunk);
    int index = width;
    for (int j = threadIdx.x; j < count; j += TOP_CHUNK) {
        if (row[start + j] == target) index = min(index, start + j);
    }
    index = top_first(index, first);
    if (threadIdx.x == 0) {
        found[2 * t] = index;
        found[2 * t + 1] = index < width ? __float_as_int(row[index]) : 0;
    }
}

// grid = (ceil(chunks / blockDim), n). Each thread counts the chunks with a larger
// maximum or a tie at an earlier position. Only the thread at rank k writes the threshold.
// Block zero also initializes the whole row we copy back (count, padding, place/value pairs).
#define TOP_CHUNKS 1024
extern "C" __global__ void top_threshold(const float* __restrict__ maxima, float* __restrict__ threshold,
                                         int* __restrict__ found, int chunks, int k, int stride) {
    __shared__ float m[TOP_CHUNKS];
    const size_t t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x == 0) {
        for (int j = threadIdx.x; j < stride; j += blockDim.x) found[t * stride + j] = 0;
    }
    bool invalid = false;
    for (int j = threadIdx.x; j < chunks; j += blockDim.x) {
        const float v = maxima[t * chunks + j];
        m[j] = v;
        invalid |= isnan(v);
    }
    // A NaN maximum has no rank. A NaN threshold makes the gather empty for this row.
    if (__syncthreads_or(invalid)) {
        if (i == 0) threshold[t] = __int_as_float(0x7fc00000);
        return;
    }
    if (i >= chunks) return;
    const float mine = m[i];
    int before = 0;
    #pragma unroll 4
    for (int j = 0; j < chunks; j++) before += (m[j] > mine || (m[j] == mine && j < i)) ? 1 : 0;
    if (before == k - 1) threshold[t] = mine;
}

// grid = (chunks, n) of TOP_CHUNK threads. A chunk whose largest is below the threshold has
// nothing to give. More than `room` finds are counted and not kept: the host sees the count.
extern "C" __global__ void top_gather(const float* __restrict__ x, const float* __restrict__ maxima,
                                      const float* __restrict__ threshold, int* __restrict__ found, int width,
                                      int chunks, int chunk, int room, int stride) {
    const size_t t = blockIdx.y;
    const float least = threshold[t];
    if (maxima[t * chunks + blockIdx.x] < least) return;
    const int start = blockIdx.x * chunk;
    const int count = min(chunk, width - start);
    const float* row = x + t * width;
    for (int j = threadIdx.x; j < count; j += TOP_CHUNK) {
        const int i = start + j;
        const float v = row[i];
        if (v >= least) {
            const int at = atomicAdd(found + t * stride, 1);
            if (at < room) {
                found[t * stride + 2 + 2 * at] = i;
                found[t * stride + 3 + 2 * at] = __float_as_int(v);
            }
        }
    }
}
