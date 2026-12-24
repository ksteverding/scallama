// Rows of a table that stays in host memory, sent as the file stores them and decoded here: the
// embeddings of a prompt's tokens and the hashed n-grams of Qwen4. A prompt and a token read alone
// take the same row, to the last bit (table_value.cuh).

#include "table_value.cuh"

extern "C" __global__ void table_rows(const u8* __restrict__ w, float* __restrict__ out, size_t elems, int format) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elems) out[i] = table_value(w, i, format);
}

// The rows that table_rows decoded, each divided by its root mean square, with `eps` under the root: to the last
// bit what the host makes of a token read alone (unitRms in Loops.scala). The squares are summed in double
// precision, four sums side by side, each in the order of its row, and what a width that is no multiple of four
// leaves over goes to the first; the scale is rounded to single precision once. A block is a warp with `rows` rows
// (1 to 8), thread 4 r + k with sum k of row r: a sum cannot be shared out, and a multiprocessor adds in double
// precision slowly, so the launch says how many rows a warp takes (TableRows.normalize). The square and the sum
// are one instruction, which rounds once as the two would: the square of a single precision value is exact in
// double precision.
extern "C" __global__ void table_rows_norm(float* __restrict__ x, int n, int dim, float eps, int rows) {
    __shared__ double sums[32];
    __shared__ float scales[8];
    const int first = blockIdx.x * rows, r = threadIdx.x / 4, k = threadIdx.x % 4, whole = dim - dim % 4;
    const int here = min(rows, n - first);
    float* block = x + (size_t)first * dim;
    if (r < here) {
        const float* row = block + (size_t)r * dim;
        double sum = 0.0;
        for (int i = k; i < whole; i += 4) sum = __fma_rn((double)row[i], (double)row[i], sum);
        if (k == 0) for (int i = whole; i < dim; i++) sum = __fma_rn((double)row[i], (double)row[i], sum);
        sums[threadIdx.x] = sum;
    }
    __syncwarp();
    if (k == 0 && r < here) {
        const double* s = sums + 4 * r;
        const double mean = __ddiv_rn(__dadd_rn(__dadd_rn(s[0], s[1]), __dadd_rn(s[2], s[3])), (double)dim);
        scales[r] = (float)__ddiv_rn(1.0, __dsqrt_rn(__dadd_rn(mean, (double)eps)));
    }
    __syncwarp();
    for (int i = threadIdx.x; i < here * dim; i += 32) block[i] = __fmul_rn(block[i], scales[i / dim]);
}
