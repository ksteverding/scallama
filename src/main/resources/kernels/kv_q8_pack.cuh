// A normalized Walsh-Hadamard transform over exactly one quantization block.
// Apply it to keys and queries after RoPE. It preserves their inner product and
// spreads an isolated large coordinate over all 32 codes. Values stay unchanged.
__device__ __forceinline__ float rotate32(float x) {
    const int lane = threadIdx.x % WARP;
    #pragma unroll
    for (int s = 1; s < WARP; s <<= 1) {
        const float y = __shfl_xor_sync(0xffffffffu, x, s);
        x = (lane & s) ? y - x : x + y;
    }
    return x * 0x1.6a09e6p-3f;
}

// One warp encodes a block of 32 components at its final row address.
__device__ __forceinline__ void pack_kv_q8(float x, u8* p) {
    const int lane = threadIdx.x % WARP;
    const float largest = 0x1.fffffep127f;
    x = isnan(x) ? 0.0f : fminf(largest, fmaxf(-largest, x));
    float peak = fabsf(x);
#if __CUDA_ARCH__ >= 800
    // Finite nonnegative floats are ordered like their unsigned bits.
    peak = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(peak)));
#else
    for (int offset = WARP / 2; offset > 0; offset >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, offset));
#endif
    const float d = peak == 0 ? 0.0f : fminf(65504.0f, fmaxf(0x1p-24f, __fdiv_rn(peak, 127.0f)));
    const __half scale = __float2half_rn(d);
    const float scaled = peak == 0 ? 0.0f : __fdiv_rn(x, __half2float(scale));
    const int code = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, scaled)));
    if (lane == 0) {
        const unsigned bits = __half_as_ushort(scale);
        p[0] = (u8)bits;
        p[1] = (u8)(bits >> 8);
    }
    p[2 + lane] = (u8)code;
}

// A full split-half rotation gives each warp two consecutive groups of 32.
// Otherwise the pairs may interleave, so gather the head in component order
// before any warp does the transform or writes codes.
template <class Write>
__device__ __forceinline__ void q8_head(const float* in, Write write, float* prepared, const float* gain,
        const double* invFreq, int dim, int row, int pos, int lead, const int* at, const int* axes, float eps, float* partial) {
    if (lead == dim / 2 && dim % (2 * WARP) == 0) {
        head_components(in, write, gain, invFreq, dim, row, pos, lead, at, axes, eps, partial);
    } else {
        head_vector(in, prepared, gain, invFreq, dim, row, pos, lead, at, axes, eps, partial);
        __syncthreads();
        for (int i = threadIdx.x; i < dim; i += blockDim.x) write(i, prepared[i]);
    }
}

__device__ __forceinline__ void q8_query(float* q, float* prepared, const float* gain, const double* invFreq,
        int dim, int row, int pos, int lead, const int* at, const int* axes, float eps, float* partial) {
    q8_head(q, [=](int i, float x) { q[i] = rotate32(x); }, prepared, gain, invFreq, dim, row, pos, lead, at, axes, eps, partial);
}

__device__ __forceinline__ void q8_store(const float* in, u8* dst, bool key, float* prepared, const float* gain,
        const double* invFreq, int dim, int row, int pos, int lead, const int* at, const int* axes, float eps, float* partial) {
    auto write = [=](int i, float x) { pack_kv_q8(key ? rotate32(x) : x, dst + (i / WARP) * 34); };
    q8_head(in, write, prepared, gain, invFreq, dim, row, pos, lead, at, axes, eps, partial);
}
