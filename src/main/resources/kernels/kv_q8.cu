#include "head_vector.cuh"
#include "kv_q8_online.cuh"
#include "kv_q8_pack.cuh"

__device__ __forceinline__ float kv_input(const u8* p) {
    if (((size_t)p & 3) == 0) return *reinterpret_cast<const float*>(p);
    const unsigned bits = p[0] | (p[1] << 8) | (p[2] << 16) | ((unsigned)p[3] << 24);
    return __uint_as_float(bits);
}

__device__ __forceinline__ unsigned kv_load32(const u8* p) {
    if (((size_t)p & 3) == 0) return *reinterpret_cast<const unsigned*>(p);
    if (((size_t)p & 1) == 0) return load32(p);
    return p[0] | (p[1] << 8) | (p[2] << 16) | ((unsigned)p[3] << 24);
}

// A warp writes all 34 bytes, including zero codes for a short final block.
extern "C" __global__ void store_kv_q8(const u8* src, u8* dst, int width, int rows) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int blocks = (width - 1) / WARP + 1, block = col / WARP;
    if (block >= blocks) return;
    for (size_t row = blockIdx.y; row < (size_t)rows; row += gridDim.y) {
        float x = col < width ? kv_input(src + 4 * (row * width + col)) : 0.0f;
        pack_kv_q8(x, dst + (row * blocks + block) * 34);
    }
}

// Normalize, rotate, and pack Q8 keys/values directly without a float32 workspace round-trip.
// Requires headDim % 32 == 0 and headDim <= 512 so whole 32-component blocks belong to each head.
extern "C" __global__ void store_kv_heads_q8(const float* k, const float* v, u8* kc, u8* vc,
        const float* gainK, const float* gainV, const double* invFreq,
        int kvHeads, int headDim, int pos0, int lead, const int* at, const int* axes, float eps) {
    __shared__ float partial[8];
    __shared__ float prepared[512];
    const size_t head = blockIdx.x;
    const int row = blockIdx.x / kvHeads;
    const bool key = blockIdx.y == 0;
    u8* dst = (key ? kc : vc) + head * (headDim / WARP) * 34;
    q8_store((key ? k : v) + head * headDim, dst, key, prepared, key ? gainK : gainV, key ? invFreq : nullptr,
             headDim, row, pos0, lead, at, axes, eps, partial);
}

extern "C" __global__ void prepare_queries_q8(float* q, const float* gain, const double* invFreq, int heads, int headDim,
        int pos0, int lead, const int* at, const int* axes, float eps) {
    __shared__ float partial[8];
    __shared__ float prepared[512];
    q8_query(q + (size_t)blockIdx.x * headDim, prepared, gain, invFreq, headDim, blockIdx.x / heads, pos0, lead, at, axes, eps, partial);
}

extern "C" __global__ void prepare_qkv_q8(float* q, const float* k, const float* v, u8* kc, u8* vc,
        const float* gainQ, const float* gainK, const float* gainV, const double* invFreq,
        int heads, int kvHeads, int headDim, int pos0, int lead, const int* at, const int* axes, float eps) {
    __shared__ float partial[8];
    __shared__ float prepared[512];
    const int each = heads + 2 * kvHeads, row = blockIdx.x / each, which = blockIdx.x % each;
    if (which < heads) {
        float* h = q + ((size_t)row * heads + which) * headDim;
        q8_query(h, prepared, gainQ, invFreq, headDim, row, pos0, lead, at, axes, eps, partial);
    } else {
        const bool key = which < heads + kvHeads;
        const size_t head = (size_t)row * kvHeads + (which - heads - (key ? 0 : kvHeads));
        u8* dst = (key ? kc : vc) + head * (headDim / WARP) * 34;
        q8_store((key ? k : v) + head * headDim, dst, key, prepared, key ? gainK : gainV, key ? invFreq : nullptr,
                 headDim, row, pos0, lead, at, axes, eps, partial);
    }
}

// Decode 8 contiguous Q8 components per thread into FP16 (4 threads per 32-component block).
extern "C" __global__ void gather_kv_q8(const u8* __restrict__ src, u8* __restrict__ dst, int width, int rows) {
    const int col0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (col0 >= width) return;
    const int blocks = (width - 1) / WARP + 1, blk = col0 / WARP, sub = col0 % WARP, rem = width - col0;
    for (size_t row = blockIdx.y; row < (size_t)rows; row += gridDim.y) {
        const u8* block = src + (row * blocks + blk) * 34;
        const float s = kv_q8_scale(block);
        u8* p = dst + 2 * (row * width + col0);
        if (rem >= 8) {
            const unsigned c0 = kv_load32(block + 2 + sub), c1 = kv_load32(block + 6 + sub);
            __half h[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                h[i]     = __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, s * (float)(s8)((c0 >> (8 * i)) & 0xffu))));
                h[i + 4] = __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, s * (float)(s8)((c1 >> (8 * i)) & 0xffu))));
            }
            if (((size_t)p & 15) == 0) *reinterpret_cast<uint4*>(p) = *reinterpret_cast<const uint4*>(h);
            else if (((size_t)p & 7) == 0) {
                const uint2* v = reinterpret_cast<const uint2*>(h);
                reinterpret_cast<uint2*>(p)[0] = v[0];
                reinterpret_cast<uint2*>(p)[1] = v[1];
            } else if (((size_t)p & 1) == 0) {
                __half* hp = reinterpret_cast<__half*>(p);
                #pragma unroll
                for (int i = 0; i < 8; ++i) hp[i] = h[i];
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const unsigned bits = __half_as_ushort(h[i]);
                    p[2 * i] = (u8)bits;
                    p[2 * i + 1] = (u8)(bits >> 8);
                }
            }
        } else {
            for (int i = 0; i < rem; ++i) {
                const __half value = __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, s * (float)(s8)block[2 + sub + i])));
                u8* q = p + 2 * i;
                if (((size_t)q & 1) == 0) *reinterpret_cast<__half*>(q) = value;
                else {
                    const unsigned bits = __half_as_ushort(value);
                    q[0] = (u8)bits;
                    q[1] = (u8)(bits >> 8);
                }
            }
        }
    }
}

#define ATTEND_KV_Q8(D) \
extern "C" __global__ void attend_kv_q8_d##D(const float* q, const u8* keys, const u8* values, \
        float* out, float* partial, int heads, int kvHeads, unsigned firstSlot, unsigned capacity, int count, float scale, const float* sinks) { \
    attend_kv_q8<D>(q, Q8Ring{{keys, values}, firstSlot, capacity}, out, partial, blockIdx.x, heads, kvHeads, count, gridDim.y, scale, sinks); \
}
ATTEND_KV_Q8(32)
ATTEND_KV_Q8(64)
ATTEND_KV_Q8(80)
ATTEND_KV_Q8(96)
ATTEND_KV_Q8(128)
ATTEND_KV_Q8(256)
ATTEND_KV_Q8(512)
