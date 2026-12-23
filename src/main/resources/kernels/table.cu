// Rows of a table that stays in host memory, sent as the file stores them and decoded here: the
// embeddings of a prompt's tokens and the hashed n-grams of Qwen4. A prompt and a token read alone
// take the same row, to the last bit (table_value.cuh).

#include "table_value.cuh"

extern "C" __global__ void table_rows(const u8* __restrict__ w, float* __restrict__ out, size_t elems, int format) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elems) out[i] = table_value(w, i, format);
}
