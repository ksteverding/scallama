#include "expert_route.cuh"

// Mistral 5 Flash ranks by logit + bias. Its publisher divides the selected p by their sum, however
// small that is, so the shares are not rounded before the division.
extern "C" __global__ void nemo_route_logit(const float* scores, float* shares, int* ids, int count, int used, const float* bias) {
    route_experts<true, true, true>(scores, nullptr, nullptr, shares, ids, count, used, nullptr, true, 3.16f, bias);
}

// For Nano, expert_route_sigmoid has ranked by p + bias and left the selected p in order.
// One thread per row keeps the sum in that same order, even for a tiny total.
extern "C" __global__ void nemo_shares(float* shares, int rows, int used) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float* p = shares + (size_t)row * used;
    double sum = 0.0;
    for (int j = 0; j < used; ++j) sum += p[j];
    const double denom = fmax(sum, 1.0 / 16384.0);
    for (int j = 0; j < used; ++j) p[j] = (float)((p[j] / denom) * 3.16);
}

// The dense, shared and routed up products all have this unary activation.
extern "C" __global__ void nemo_relu_squared(float* x, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float a = x[i] <= 0.0f ? 0.0f : 16.0f * tanhf(x[i] / 16.0f);
        x[i] = a * a;
    }
}
