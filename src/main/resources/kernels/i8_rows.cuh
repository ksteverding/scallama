// What the integer products of kernels.cu and rows_stacked.cu share: the reading of a
// half and of a K-quant scale, the four-byte dot product, and the entry points by the
// number of input rows.

__device__ __forceinline__ float h2f(const u8* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

// 6-bit scale and min number j of a K-quant super-block (12 packed bytes).
__device__ __forceinline__ void scale_min_k4(const u8* q, int j, float& sc, float& mn) {
    if (j < 4) {
        sc = (float)(q[j] & 63);
        mn = (float)(q[j + 4] & 63);
    } else {
        sc = (float)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        mn = (float)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Four signed byte products with the same 32-bit wraparound as DP4A.
__device__ __forceinline__ int dot4_i8_scalar(int a, int b, int acc) {
    unsigned sum = (unsigned)acc;
    for (int shift = 0; shift < 32; shift += 8) {
        const int x = (s8)((unsigned)a >> shift);
        const int y = (s8)((unsigned)b >> shift);
        sum += x * y;
    }
    return (int)sum;
}

__device__ __forceinline__ int dot4_i8(int a, int b, int acc) {
#if __CUDA_ARCH__ >= 610
    // NVRTC 11.8 and 12.0 leave the __dp4a intrinsic as an unresolved
    // extern. Name the same signed instruction directly.
    int sum;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(sum) : "r"(a), "r"(b), "r"(acc));
    return sum;
#else
    return dot4_i8_scalar(a, b, acc);
#endif
}

// One entry point for each number of input rows. With the count known when the kernel is
// compiled its row loops are unrolled, which is worth a tenth for one row and more for several.
// With `adding` the sums are added to what `y` holds: a product that ends a sub-block goes
// straight into the residual stream, which saves the launch that would add it.
//
// A launch takes up to three matrices of one format and width, which are multiplied with the
// same input: the queries, keys and values of a layer, or its gate and up projections. The
// first `blocks0` blocks of the grid are the first matrix's, the next `blocks1` the second's,
// the rest the third's. One launch for them saves what lies between two: about 3 µs each on
// an RTX A4000, in which the card's memory is not fully used.
// grid.y repeats the same row reduction on independent inputs in a stable decode pass.
#define I8_FOR_ROWS(NAME, ROWS_) INTEGER_FOR_ROWS(NAME, ROWS_, s8, NAME)
#define INTEGER_FOR_ROWS(NAME, ROWS_, T, BODY)                                                                         \
    extern "C" __global__ void matmul_##NAME##_n##ROWS_(                                                 \
            const u8* __restrict__ w0, const u8* __restrict__ w1, const u8* __restrict__ w2,             \
            float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2,                      \
            int rows0, int rows1, int rows2, int blocks0, int blocks1,                                   \
            const T* __restrict__ xq,  const float* __restrict__ xd, const float* __restrict__ xs,       \
            int cols, int adding, int shared) {                                                          \
        const int b = blockIdx.x;                                                                        \
        const bool second = b >= blocks0, third = b >= blocks0 + blocks1;                                \
        const int rows = third ? rows2 : second ? rows1 : rows0;                                         \
        const size_t first = (size_t)blockIdx.y * ROWS_;                                                 \
        const size_t scale = first * (cols / WARP);                                                      \
        float* out = (third ? y2 : second ? y1 : y0) + first * rows;                                     \
        BODY<ROWS_>(third ? w2 : second ? w1 : w0, xq + first * cols, xd + scale, xs + scale,            \
                    out, rows, cols, ROWS_, adding != 0, shared,                                         \
                    b - (third ? blocks0 + blocks1 : second ? blocks0 : 0));                             \
    }
