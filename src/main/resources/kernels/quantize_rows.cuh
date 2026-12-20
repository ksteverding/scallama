#ifdef WIDE_INPUT
using RowCode = short;
#else
using RowCode = s8;
#endif

// Quantizes n rows of width cols. One warp per group of 32: grid = (ceil(cols / 256), n).
//   xq[n x cols]      signed bytes or, for WIDE_INPUT, signed shorts
//   xd[n x cols/32]   scale of each group (value = scale * code)
//   xs[n x cols/32]   sum of each group's quantized values, scaled; used by formats with an
//                     offset term. It must be the sum of the rounded values, not of the
//                     originals: only then do the rounding errors meet the centred weights.
// Writes one group of 32 quantized values. Called by all lanes of
// a warp with the lane's value; `at` is the index of the lane's value in the row.
template<class T>
__device__ __forceinline__ void quantize_group(float v, size_t t, int at, int cols, T* xq, float* xd, float* xs) {
    constexpr float limit = sizeof(T) == 2 ? 32767.0f : 127.0f;
    const unsigned any_nan = __ballot_sync(0xffffffffu, v != v);
    float amax = fabsf(v);
    for (int o = WARP / 2; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    // For a tiny group the reciprocal can overflow. Divide before scaling then.
    const float inv = amax > 0.0f ? limit / amax : 0.0f;
    const int q = isinf(inv) ? __float2int_rn(v / amax * limit) : __float2int_rn(v * inv);
    int sum = q;
    for (int o = WARP / 2; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    xq[t * cols + at] = (T)q;
    if (at % WARP == 0) {
        const float d = any_nan ? __int_as_float(0x7fc00000) : bounded_i8_scale(amax / limit);
        xd[t * (cols / WARP) + at / WARP] = d;
        xs[t * (cols / WARP) + at / WARP] = d * (float)sum;
    }
}

// Quantizes one 32-element group across 8 consecutive lanes (4 floats/lane, float4-aligned).
// Every 8-lane sub-warp is convergent whenever cols % 32 == 0, including dim = 32 or 2,880.
template<class T>
__device__ __forceinline__ void quantize_group4(float4 v, size_t t, int g4, int cols, T* __restrict__ xq,
                                                float* __restrict__ xd, float* __restrict__ xs) {
    constexpr float limit = sizeof(T) == 2 ? 32767.0f : 127.0f;
    const unsigned sub_mask = 0xffu << (threadIdx.x & 24);
    const bool any_nan = __ballot_sync(sub_mask, (v.x != v.x) | (v.y != v.y) | (v.z != v.z) | (v.w != v.w)) != 0u;
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 1));
    const float inv = amax > 0.0f ? limit / amax : 0.0f;
    const bool big_inv = isinf(inv);
    const int q0 = big_inv ? __float2int_rn(v.x / amax * limit) : __float2int_rn(v.x * inv);
    const int q1 = big_inv ? __float2int_rn(v.y / amax * limit) : __float2int_rn(v.y * inv);
    const int q2 = big_inv ? __float2int_rn(v.z / amax * limit) : __float2int_rn(v.z * inv);
    const int q3 = big_inv ? __float2int_rn(v.w / amax * limit) : __float2int_rn(v.w * inv);
    int sum = q0 + q1 + q2 + q3;
    sum += __shfl_xor_sync(sub_mask, sum, 4);
    sum += __shfl_xor_sync(sub_mask, sum, 2);
    sum += __shfl_xor_sync(sub_mask, sum, 1);
    if constexpr (sizeof(T) == 2) {
        reinterpret_cast<short4*>(xq + t * cols)[g4] = make_short4(q0, q1, q2, q3);
    } else {
        const unsigned packed = ((unsigned)(u8)(s8)q0) | (((unsigned)(u8)(s8)q1) << 8) |
                                (((unsigned)(u8)(s8)q2) << 16) | (((unsigned)(u8)(s8)q3) << 24);
        reinterpret_cast<unsigned*>(xq + t * cols)[g4] = packed;
    }
    if ((threadIdx.x & 7) == 0) {
        const float d = any_nan ? __int_as_float(0x7fc00000) : bounded_i8_scale(amax / limit);
        const size_t goff = t * (cols / WARP) + (g4 >> 3);
        xd[goff] = d;
        xs[goff] = d * (float)sum;
    }
}
