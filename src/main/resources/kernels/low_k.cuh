// Q2_K and Q3_K store four 32-weight groups in the same 32 bytes.
// Each group uses two different scales, one for each run of 16 weights.
template<int Bits>
__device__ __forceinline__ void low_k_scale(const u8* b, int run, float& d, float& minimum) {
    if constexpr (Bits == 2) {
        d = h2f(b + 80) * (b[run] & 15);
        minimum = h2f(b + 82) * (b[run] >> 4);
    } else {
        const int lo = (b[96 + run % 8] >> (4 * (run / 8))) & 15;
        const int hi = (b[104 + run % 4] >> (2 * (run / 4))) & 3;
        d = h2f(b + 108) * (lo + 16 * hi - 32);
        minimum = 0.0f;
    }
}

// The levels of four consecutive weights as signed bytes. A Q3_K block
// occupies 110 bytes, so even a word inside it may start at 2 mod 4.
template<int Bits>
__device__ __forceinline__ unsigned low_k_word(const u8* b, int group, int offset) {
    const u8* p = b + (Bits == 2 ? 16 : 32) + 32 * (group / 4) + offset;
    const unsigned lo = (load32(p) >> (2 * (group % 4))) & 0x03030303u;
    if constexpr (Bits == 2) return lo;
    // A clear high bit represents a negative value. Set bits 2..7 in its byte.
    const unsigned neg = (~load32(b + offset) >> group) & 0x01010101u;
    return lo | (neg * 252u);
}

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
    constexpr int bytes = Bits == 2 ? 84 : 110;
    const int run = within % 16;
    for (int j = within; live && j < cols / 16; j += WARP * shared) {
        const u8* b = w + ((size_t)r * (cols / 256) + j / 16) * bytes;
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

// One lane decodes four consecutive weights. Keep the run's scale
// and the two-bit group together for both FP32 rows and FP16 batches.
template<int Bits>
__device__ __forceinline__ float4 low_k_four(const u8* w, size_t word) {
    const u8* b = w + word / 64 * (Bits == 2 ? 84 : 110);
    const int i = word % 64;
    float d, minimum;
    low_k_scale<Bits>(b, i / 4, d, minimum);
    const unsigned q = low_k_word<Bits>(b, i / 8, 4 * (i % 8));
    return make_float4(d * (s8)q - minimum, d * (s8)(q >> 8) - minimum,
                       d * (s8)(q >> 16) - minimum, d * (s8)(q >> 24) - minimum);
}

template<int Bits>
__device__ __forceinline__ void low_k_product(const u8* w, const float* x, float* y, int rows, int cols) {
    MATMUL_PROLOGUE
    for (int j = lane; j < cols / 4; j += WARP) {
        const float4 a = low_k_four<Bits>(w, (size_t)r * (cols / 4) + j);
        s += a.x * xt[4*j];
        s += a.y * xt[4*j+1];
        s += a.z * xt[4*j+2];
        s += a.w * xt[4*j+3];
    }
    MATMUL_EPILOGUE
}

template<int Bits>
__device__ __forceinline__ void low_k_decode(const u8* w, __half* out, size_t units) {
    const size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= units) return;
    const float4 a = low_k_four<Bits>(w, j);
    reinterpret_cast<uint2*>(out)[j] = pack4_sat(a.x, a.y, a.z, a.w);
}

extern "C" __global__ void matmul_q2_k(const u8* w, const float* x, float* y, int rows, int cols) {
    low_k_product<2>(w, x, y, rows, cols);
}

extern "C" __global__ void matmul_q3_k(const u8* w, const float* x, float* y, int rows, int cols) {
    low_k_product<3>(w, x, y, rows, cols);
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
