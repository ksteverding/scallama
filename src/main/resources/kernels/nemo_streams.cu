// One thread owns the same channel of all three streams. A write must use
// the three old values even when the matrix mixes the streams.
__device__ __forceinline__ float nemo_dot3(const float* w, float x, float y, float z) {
    return (float)((double)w[0] * x + (double)w[1] * y + (double)w[2] * z);
}

extern "C" __global__ void nemo_read(const float* state, const float* weights, float* out,
                                       int count, int dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float* s = state + (i / dim) * 3 * dim + i % dim;
    out[i] = nemo_dot3(weights, s[0], s[dim], s[2 * dim]);
}

extern "C" __global__ void nemo_write(float* state, const void* mix, const float* weights,
                                        const float* update, int count, int dim, int bf16) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float* s = state + (i / dim) * 3 * dim + i % dim;
    const float x = s[0], y = s[dim], z = s[2 * dim];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        float w[3];
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int p = j * 3 + k;
            w[k] = bf16 ? __uint_as_float((unsigned)((const unsigned short*)mix)[p] << 16)
                        : ((const float*)mix)[p];
        }
        s[j * dim] = nemo_dot3(w, x, y, z) + weights[j] * update[i];
    }
}

// Join the three products by row for the causal convolution.
extern "C" __global__ void nemo_pack(const float* q, const float* k, const float* v,
                                       float* out, int count, int queries, int keys, int values) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int width = queries + keys + values;
    const int row = i / width, c = i % width;
    out[i] = c < queries ? q[row * queries + c]
           : c < queries + keys ? k[row * keys + (c - queries)]
           : v[row * values + (c - queries - keys)];
}
