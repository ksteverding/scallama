// Integer rows and the FP16 batches of Q2_K and Q3_K. low_k_values.cuh has the layout of a block.
template<int Bits>
__device__ __forceinline__ uint4 low_k_values(const u8* b, int run) {
    const int base = (run % 2) * 16;
    return make_uint4(low_k_word<Bits>(b, run / 2, base), low_k_word<Bits>(b, run / 2, base + 4),
                      low_k_word<Bits>(b, run / 2, base + 8), low_k_word<Bits>(b, run / 2, base + 12));
}

template<int Bits, int N>
__device__ __forceinline__ void low_k_rows(const u8* w, const s8* xq, const float* xd,
                                            float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    MATMUL_I8_PROLOGUE
    const int run = within % 16;
    for (int j = within; live && j < cols / 16; j += WARP * shared) {
        const u8* b = w + ((size_t)r * (cols / 256) + j / 16) * low_k_bytes<Bits>();
        float d, minimum;
        low_k_scale<Bits>(b, run, d, minimum);
        const uint4 values = low_k_values<Bits>(b, run);
        #pragma unroll
        for (int t = 0; t < N; ++t) {
            if (t >= n) break;
            const s8* x = xq + (size_t)t * cols + j * 16;
            float v = d * dot16_bytes(values, x);
            if constexpr (Bits == 2) {
                // The two halves have separate minima. The stored sum of all 32 inputs cannot be used.
                constexpr unsigned ones = 0x01010101u;
                v -= minimum * dot16_bytes(make_uint4(ones, ones, ones, ones), x);
            }
            s[t] += v * xd[(size_t)t * groups + j / 2];
        }
    }
    MATMUL_I8_EPILOGUE
}

// One lane decodes four consecutive weights, which share a run's scale and a two-bit group.
template<int Bits>
__device__ __forceinline__ float4 low_k_four(const u8* w, size_t word) {
    const u8* b = w + word / 64 * low_k_bytes<Bits>();
    const int i = word % 64;
    float d, minimum;
    low_k_scale<Bits>(b, i / 4, d, minimum);
    const unsigned q = low_k_word<Bits>(b, i / 8, 4 * (i % 8));
    return make_float4(d * (s8)q - minimum, d * (s8)(q >> 8) - minimum,
                       d * (s8)(q >> 16) - minimum, d * (s8)(q >> 24) - minimum);
}

template<int Bits>
__device__ __forceinline__ void low_k_decode(const u8* w, __half* out, size_t units) {
    const size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= units) return;
    const float4 a = low_k_four<Bits>(w, j);
    reinterpret_cast<uint2*>(out)[j] = pack4_sat(a.x, a.y, a.z, a.w);
}

extern "C" __global__ void dequant_q2_k(const u8* w, __half* out, size_t units) {
    low_k_decode<2>(w, out, units);
}

extern "C" __global__ void dequant_q3_k(const u8* w, __half* out, size_t units) {
    low_k_decode<3>(w, out, units);
}

template<int N>
__device__ __forceinline__ void q2_k_i8(const u8* w, const s8* xq, const float* xd, const float*,
                                         float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    low_k_rows<2, N>(w, xq, xd, y, rows, cols, n, adding, shared, block);
}

template<int N>
__device__ __forceinline__ void q3_k_i8(const u8* w, const s8* xq, const float* xd, const float*,
                                         float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    low_k_rows<3, N>(w, xq, xd, y, rows, cols, n, adding, shared, block);
}
