// The down matrix of an expert, as the file stores it, written anew as the Q8_0 blocks that the
// card's products read, with the expert's factor in them (`cuda.RewrittenDown`). Compiled when a
// model first has such experts. A thread writes a block of 32 weights.
//
// The bytes are those of `gguf.Dequant` followed by `gguf.Recode.eightBit`: the same operations in
// the same order, each rounded by itself, none fused with the next. A Q8_0 block keeps its levels
// where float16 holds its scale times the factor.

#include "mxfp4.cuh"
#include "i8_rows.cuh"
#include "quant_decode.cuh"

// Numbered as `RewrittenDown.Stored` lists them.
enum { FROM_Q8_0, FROM_Q5_1, FROM_Q5_0, FROM_Q4_1, FROM_Q4_0, FROM_IQ4_NL, FROM_MXFP4, FROM_NVFP4, FROM_BF16, FROM_F16, FROM_F32,
       FROM_Q2_K, FROM_Q3_K, FROM_Q4_K, FROM_Q5_K, FROM_Q6_K, FROM_IQ4_XS, FROM_Q1_0, FROM_Q2_0 };

__device__ __forceinline__ float down_half(const u8* p) { return __half2float(*reinterpret_cast<const __half*>(p)); }
__device__ __forceinline__ int down_nibble(const u8* codes, int i) { return (codes[i & 15] >> (i < 16 ? 0 : 4)) & 15; }
__device__ __forceinline__ int down_fifth(const u8* bits, int i) { return ((bits[i >> 3] >> (i & 7)) & 1) << 4; }

__constant__ const s8 down_uneven[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// Weight i of the 32 that block `at` of a matrix stands for. `own` is the factor of an NVFP4 matrix.
template <int FROM> __device__ __forceinline__ float down_weight(const u8* in, size_t at, int i, float own) {
    if (FROM == FROM_F32) return reinterpret_cast<const float*>(in)[32 * at + i];
    if (FROM == FROM_F16) return down_half(in + 2 * (32 * at + i));
    if (FROM == FROM_BF16) return __uint_as_float((unsigned)reinterpret_cast<const unsigned short*>(in)[32 * at + i] << 16);
    if (FROM == FROM_MXFP4) return mx_value(in + 17 * at, i);
    if (FROM == FROM_NVFP4) {
        const u8* block = in + at / 2 * 36;
        const int half = (int)(at % 2), code = block[4 + 16 * half + i / 16 * 8 + i % 8] >> (i % 16 < 8 ? 0 : 4);
        const float v = __fmul_rn(__fmul_rn(own, nvfp4_scale(block[2 * half + i / 16])), (float)mx_magnitude(code));
        return (code & 8) ? -v : v;
    }
    const u8* block = in + at * (FROM == FROM_Q8_0 ? 34 : FROM == FROM_Q5_1 ? 24 : FROM == FROM_Q5_0 ? 22 : FROM == FROM_Q4_1 ? 20 : 18);
    const float d = down_half(block);
    if (FROM == FROM_Q8_0) return __fmul_rn(d, (float)(s8)block[2 + i]);
    if (FROM == FROM_Q5_1) return __fadd_rn(__fmul_rn(d, (float)(down_nibble(block + 8, i) | down_fifth(block + 4, i))), down_half(block + 2));
    if (FROM == FROM_Q5_0) return __fmul_rn(d, (float)((down_nibble(block + 6, i) | down_fifth(block + 2, i)) - 16));
    if (FROM == FROM_Q4_1) return __fadd_rn(__fmul_rn(d, (float)down_nibble(block + 4, i)), down_half(block + 2));
    const int code = down_nibble(block + 2, i);
    return __fmul_rn(d, (float)(FROM == FROM_IQ4_NL ? down_uneven[code] : code - 8));
}

// The 32 weights of block `at` of a matrix, decoded as `gguf.Dequant` decodes them.
template <int FROM> __device__ __forceinline__ void down_values(const u8* in, size_t at, float own, float (&v)[32]) {
    if constexpr (FROM == FROM_Q2_K || FROM == FROM_Q3_K) {
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            const float4 f = FROM == FROM_Q2_K ? low_k_four<2>(in, at * 8 + t) : low_k_four<3>(in, at * 8 + t);
            v[4 * t + 0] = f.x; v[4 * t + 1] = f.y; v[4 * t + 2] = f.z; v[4 * t + 3] = f.w;
        }
    } else if constexpr (FROM == FROM_Q4_K || FROM == FROM_Q5_K) {
        constexpr int bytes = FROM == FROM_Q4_K ? 144 : 176;
        const u8* b = in + at / 8 * bytes;
        const int sub = (int)(at % 8), g = sub / 2, half = sub % 2;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float lane[8];
            if constexpr (FROM == FROM_Q4_K) q4_k_lane(b, 8 * g + k, lane);
            else q5_k_lane(b, 8 * g + k, lane);
            #pragma unroll
            for (int j = 0; j < 4; j++) v[4 * k + j] = lane[4 * half + j];
        }
    } else if constexpr (FROM == FROM_Q6_K) {
        const u8* b = in + at / 8 * 210;
        const int sub = (int)(at % 8), n = sub / 4, run = sub % 4;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float lane[4][4];
            q6_k_lane(b, 8 * n + k, lane);
            #pragma unroll
            for (int j = 0; j < 4; j++) v[4 * k + j] = lane[run][j];
        }
    } else if constexpr (FROM == FROM_IQ4_XS) {
        #pragma unroll
        for (int j = 0; j < 32; j++) v[j] = nib_value<23>(in, at, j);
    } else if constexpr (FROM == FROM_Q1_0) {
        const u8* b = in + at / 4 * 18;
        const int sub = (int)(at % 4);
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            float part[8];
            q1_0_eight(b, 4 * sub + t, part);
            #pragma unroll
            for (int j = 0; j < 8; j++) v[8 * t + j] = part[j];
        }
    } else if constexpr (FROM == FROM_Q2_0) {
        const u8* b = in + at / 2 * 18;
        const int sub = (int)(at % 2);
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            float part[8];
            q2_0_eight(b, 4 * sub + t, part);
            #pragma unroll
            for (int j = 0; j < 8; j++) v[8 * t + j] = part[j];
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 32; i++) v[i] = down_weight<FROM>(in, at, i, own);
    }
}

template <int FROM> __device__ __forceinline__ void down_block(const u8* in, u8* out, size_t at, float factor, float own) {
    unsigned short* to = reinterpret_cast<unsigned short*>(out + 34 * at);
    if (FROM == FROM_Q8_0) {
        const unsigned short* from = reinterpret_cast<const unsigned short*>(in + 34 * at);
        const float scale = __fmul_rn(down_half(in + 34 * at), factor);
        if (fabsf(scale) <= 65504.0f) {
            to[0] = __half_as_ushort(__float2half_rn(scale));
            for (int i = 1; i < 17; i++) to[i] = from[i];
            return;
        }
    }
    float v[32];
    down_values<FROM>(in, at, own, v);
#pragma unroll
    for (int i = 0; i < 32; i++) v[i] = __fmul_rn(v[i], factor);
    // The first of the largest, as `argMax` finds it: what is no number never replaces it.
    float most = fabsf(v[0]);
#pragma unroll
    for (int i = 1; i < 32; i++) most = fabsf(v[i]) > most ? fabsf(v[i]) : most;
    const __half scale = __float2half_rn(__fdiv_rn(most, 127.0f));
    const float stored = __half2float(scale);
    const bool held = stored != 0.0f && isfinite(stored);
    const float inverse = held ? __fdiv_rn(1.0f, stored) : 0.0f;
    to[0] = held ? __half_as_ushort(scale) : 0;
#pragma unroll
    for (int i = 0; i < 16; i++) {
        unsigned both = 0;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const float level = roundf(__fmul_rn(v[2 * i + j], inverse)); // half away from zero
            both |= (level == level ? (unsigned)(int)fmaxf(-127.0f, fminf(127.0f, level)) & 255u : 0u) << (8 * j);
        }
        to[1 + i] = (unsigned short)both;
    }
}

extern "C" __global__ void rewrite_down(const u8* in, u8* out, float factor, float own, int blocks, int from) {
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= blocks) return;
    switch (from) {
        case FROM_Q8_0: return down_block<FROM_Q8_0>(in, out, at, factor, own);
        case FROM_Q5_1: return down_block<FROM_Q5_1>(in, out, at, factor, own);
        case FROM_Q5_0: return down_block<FROM_Q5_0>(in, out, at, factor, own);
        case FROM_Q4_1: return down_block<FROM_Q4_1>(in, out, at, factor, own);
        case FROM_Q4_0: return down_block<FROM_Q4_0>(in, out, at, factor, own);
        case FROM_IQ4_NL: return down_block<FROM_IQ4_NL>(in, out, at, factor, own);
        case FROM_MXFP4: return down_block<FROM_MXFP4>(in, out, at, factor, own);
        case FROM_NVFP4: return down_block<FROM_NVFP4>(in, out, at, factor, own);
        case FROM_BF16: return down_block<FROM_BF16>(in, out, at, factor, own);
        case FROM_F16: return down_block<FROM_F16>(in, out, at, factor, own);
        case FROM_F32: return down_block<FROM_F32>(in, out, at, factor, own);
        case FROM_Q2_K: return down_block<FROM_Q2_K>(in, out, at, factor, own);
        case FROM_Q3_K: return down_block<FROM_Q3_K>(in, out, at, factor, own);
        case FROM_Q4_K: return down_block<FROM_Q4_K>(in, out, at, factor, own);
        case FROM_Q5_K: return down_block<FROM_Q5_K>(in, out, at, factor, own);
        case FROM_Q6_K: return down_block<FROM_Q6_K>(in, out, at, factor, own);
        case FROM_IQ4_XS: return down_block<FROM_IQ4_XS>(in, out, at, factor, own);
        case FROM_Q1_0: return down_block<FROM_Q1_0>(in, out, at, factor, own);
        default: return down_block<FROM_Q2_0>(in, out, at, factor, own);
    }
}
