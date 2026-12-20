// x[r] += bias for rows of width dim.
extern "C" __global__ void add_bias(float* x, const float* bias, size_t elems, int dim) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elems) x[i] += bias[i % dim];
}

extern "C" __global__ void add_qkv_bias_row(float* q, float* k, float* v, const float* qb, const float* kb,
                                             const float* vb, int width, int kvWidth) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) q[(size_t)blockIdx.y * width + i] += qb[i];
    if (i < kvWidth) {
        const size_t at = (size_t)blockIdx.y * kvWidth + i;
        k[at] += kb[i];
        v[at] += vb[i];
    }
}
