__device__ __forceinline__ float bf16_value(const u8* p) {
    const unsigned bits = ((size_t)p & 1) ? p[0] | (p[1] << 8) : *reinterpret_cast<const unsigned short*>(p);
    return __uint_as_float(bits << 16);
}

// The same BF16 dot under all three epilogues. Each warp owns one complete
// weight row, including the final partial group of vector loads.
__device__ __forceinline__ float bf16_dot(const u8* wr, const float* x, int cols) {
    const int lane = threadIdx.x % WARP;
    float s = 0.0f;
    if (cols % 8 == 0 && (((size_t)wr | (size_t)x) & 15) == 0) {
        for (int i = 8 * lane; i < cols; i += 8 * WARP) {
            const uint4 h = *reinterpret_cast<const uint4*>(wr + 2 * (size_t)i);
            const float4 xa = *reinterpret_cast<const float4*>(x + i);
            const float4 xb = *reinterpret_cast<const float4*>(x + i + 4);
            const unsigned hw[4] = {h.x, h.y, h.z, h.w};
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            for (int j = 0; j < 4; j++) {
                s += __uint_as_float(hw[j] << 16) * xs[2 * j];
                s += __uint_as_float(hw[j] & 0xffff0000u) * xs[2 * j + 1];
            }
        }
    } else {
        // Keep the same terms in each lane when a packed matrix or input view prevents a vector load.
        const int width = cols % 8 == 0 ? 8 : 1;
        for (int i = width * lane; i < cols; i += width * WARP)
            for (int j = 0; j < width; ++j) s += bf16_value(wr + 2 * (size_t)(i + j)) * x[i + j];
    }
    return warp_sum(s);
}

extern "C" __global__ void matmul_bf16(const u8* w, const float* x, float* y, int rows, int cols) {
    const int r = blockIdx.x * ROWS + threadIdx.x / WARP;
    if (r >= rows) return;
    const float s = bf16_dot(w + 2 * (size_t)r * cols, x + (size_t)blockIdx.y * cols, cols);
    if (threadIdx.x % WARP == 0) y[(size_t)blockIdx.y * rows + r] = s;
}

// bfloat16 weights with N float32 input rows, reading each weight row once across all N inputs
// in the exact same lane and accumulation order as matmul_bf16 (bit-for-bit identical output).
template <int N>
__device__ __forceinline__ void matmul_bf16_rows(const u8* w, const float* x, float* y, int rows, int cols) {
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    const int r = blockIdx.x * ROWS + warp;
    if (r >= rows) return;
    const u8* wr = w + 2 * (size_t)r * cols;
    float s[N];
    for (int t = 0; t < N; t++) s[t] = 0.0f;
    if (cols % 8 == 0 && (((size_t)wr | (size_t)x) & 15) == 0) {
        for (int i = 8 * lane; i < cols; i += 8 * WARP) {
            const uint4 h = *reinterpret_cast<const uint4*>(wr + 2 * (size_t)i);
            const unsigned hw[4] = {h.x, h.y, h.z, h.w};
            float wv[8];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                wv[2 * j]     = __uint_as_float(hw[j] << 16);
                wv[2 * j + 1] = __uint_as_float(hw[j] & 0xffff0000u);
            }
            #pragma unroll
            for (int t = 0; t < N; t++) {
                const float* xt = x + (size_t)t * cols;
                const float4 xa = *reinterpret_cast<const float4*>(xt + i);
                const float4 xb = *reinterpret_cast<const float4*>(xt + i + 4);
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                #pragma unroll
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
            for (int j = 0; j < 8; ++j) wv[j] = bf16_value(wr + 2 * (size_t)(i + j));
            for (int t = 0; t < N; t++) {
                const float* xt = x + (size_t)t * cols;
                #pragma unroll
                for (int j = 0; j < 8; ++j) s[t] += wv[j] * xt[i + j];
            }
        }
    } else {
        for (int i = lane; i < cols; i += WARP) {
            const float wv = bf16_value(wr + 2 * (size_t)i);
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

#define BF16_ROWS_ENTRY(N) \
    extern "C" __global__ void matmul_bf16_rows_n##N(const u8* w, const float* x, float* y, int rows, int cols) { \
        matmul_bf16_rows<N>(w, x, y, rows, cols); \
    }

BF16_ROWS_ENTRY(2) BF16_ROWS_ENTRY(3) BF16_ROWS_ENTRY(4) BF16_ROWS_ENTRY(5)
BF16_ROWS_ENTRY(6) BF16_ROWS_ENTRY(7) BF16_ROWS_ENTRY(8)

// The buffers can be separate allocations. A warp selects its matrix once.
extern "C" __global__ void bf16_qkv_bias_row(const u8* qw, const u8* kw,
        const u8* vw, const float* x, float* q, float* k, float* v,
        const float* qb, const float* kb, const float* vb, int qr, int kr, int cols) {
    const int row = blockIdx.x * ROWS + threadIdx.x / WARP;
    if (row >= qr + 2 * kr) return;
    const bool query = row < qr, key = row < qr + kr;
    const int r = query ? row : key ? row - qr : row - qr - kr;
    const u8* w = query ? qw : key ? kw : vw;
    const float* bias = query ? qb : key ? kb : vb;
    float* out = query ? q : key ? k : v;
    const float s = bf16_dot(w + 2 * (size_t)r * cols, x, cols);
    if (threadIdx.x % WARP == 0) out[r] = __fadd_rn(s, bias[r]);
}

extern "C" __global__ void bf16_bias_residual_row(const u8* w, const float* x,
        const float* bias, float* residual, int rows, int cols) {
    const int r = blockIdx.x * ROWS + threadIdx.x / WARP;
    if (r >= rows) return;
    const float s = bf16_dot(w + 2 * (size_t)r * cols, x, cols);
    if (threadIdx.x % WARP == 0) residual[r] = __fadd_rn(residual[r], __fadd_rn(s, bias[r]));
}
