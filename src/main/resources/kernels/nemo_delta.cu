#include "normalization.cuh"

// One sequence, with the three raw rows preceding it in history, oldest first.
// A thread owns its channel across the pass so the next row sees the raw input.
extern "C" __global__ void nemo_delta_conv(const float* p, const float* conv, float* history,
                                             float* mixed, int width, int rows) {
    const size_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    const float* w = conv + c * 4;
    float x = history[c], y = history[width + c], z = history[2 * (size_t)width + c];
    for (int t = 0; t < rows; ++t) {
        const size_t i = (size_t)t * width + c;
        const float u = p[i];
        mixed[i] = activation(w[0] * x + w[1] * y + w[2] * z + w[3] * u, 0);
        x = y;
        y = z;
        z = u;
    }
    history[c] = x;
    history[width + c] = y;
    history[2 * (size_t)width + c] = z;
}

// Keep small terms between cancelling products until the whole dot is known.
__device__ __forceinline__ double nemo_warp_total(double x) {
    for (int d = WARP / 2; d > 0; d /= 2) x += __shfl_xor_sync(0xffffffffu, x, d);
    return x;
}

// A block per (head, token). The four warps have the query and the three keys
// respectively. Keys, values and beta in the GGUF put all heads of a step together.
// Keep the decay and three sigmoid weights together for the value rows to share.
// With Bounded = false (Nano, decayMin == 0), the clamp disappears at compile time.
template<bool Bounded>
__device__ __forceinline__ void nemo_delta_prepare_body(float* mixed, const float* alpha, const float* beta,
                                                        const float* a, const float* bias, float* coeff,
                                                        int heads, int keys, int values, float decayMin) {
    const int h = blockIdx.x, group = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const size_t t = blockIdx.y, index = t * heads + h;
    float* vector = mixed + t * heads * (4 * keys + 3 * values) + (group * heads + h) * keys;
    // A finite component can have a square outside the float range.
    double ss = 0.0;
    for (int k = lane; k < keys; k += WARP) ss += (double)vector[k] * vector[k];
    const double scale = 1.0 / sqrt(nemo_warp_total(ss) + 1e-6);
    for (int k = lane; k < keys; k += WARP) vector[k] = (float)(vector[k] * scale);
    if (lane == 0) {
        if (group == 0) {
            const float lift = alpha[index] + bias[h];
            float logDecay = a[h] * (lift > 20.0f ? lift : log1pf(expf(lift)));
            if (Bounded) logDecay = logDecay < decayMin ? decayMin : logDecay;
            coeff[4 * index] = expf(logDecay);
        } else {
            const float b = beta[(3 * t + group - 1) * heads + h];
            coeff[4 * index + group] = 1.0f / (1.0f + expf(-b));
        }
    }
}

extern "C" __global__ void nemo_delta_prepare(float* mixed, const float* alpha, const float* beta,
                                                const float* a, const float* bias, float* coeff,
                                                int heads, int keys, int values) {
    nemo_delta_prepare_body<false>(mixed, alpha, beta, a, bias, coeff, heads, keys, values, 0.0f);
}

extern "C" __global__ void nemo_delta_prepare_bounded(float* mixed, const float* alpha, const float* beta,
                                                        const float* a, const float* bias, float* coeff,
                                                        int heads, int keys, int values, float decayMin) {
    nemo_delta_prepare_body<true>(mixed, alpha, beta, a, bias, coeff, heads, keys, values, decayMin);
}

// Each warp keeps one value row of the rectangular matrix T[head, value, key].
// Four entries per lane cover up to 128 keys. Every lane takes part in the
// sums, contributing zero past the last key. Only the final step reads with q.
extern "C" __global__ void nemo_delta_rule(const float* mixed, const float* coeff, float* state,
                                             float* out, int heads, int keys, int values, int rows) {
    const int i = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (i >= heads * values) return;
    const int h = i / values, lane = threadIdx.x % WARP;
    const size_t keyDim = (size_t)heads * keys, valueDim = (size_t)heads * values;
    float* row = state + (size_t)i * keys;
    float s[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int k = lane + r * WARP;
        s[r] = k < keys ? row[k] : 0.0f;
    }
    const float scale = rsqrtf((float)keys);
    for (int t = 0; t < rows; ++t) {
        const float* m = mixed + t * (4 * keyDim + 3 * valueDim);
        const float* q = m + h * keys;
        const float* weights = coeff + 4 * ((size_t)t * heads + h);
        #pragma unroll
        for (int r = 0; r < 4; ++r) s[r] *= weights[0];
        for (int j = 0; j < 3; ++j) {
            const float* key = q + (j + 1) * keyDim;
            const float value = m[4 * keyDim + j * valueDim + i];
            float part[4];
            double prediction = 0.0;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int k = lane + r * WARP;
                part[r] = k < keys ? key[k] : 0.0f;
                prediction += (double)s[r] * part[r];
            }
            const double delta = weights[j + 1] * (value - nemo_warp_total(prediction));
            #pragma unroll
            for (int r = 0; r < 4; ++r) s[r] = (float)(s[r] + delta * part[r]);
        }
        double read = 0.0;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int k = lane + r * WARP;
            if (k < keys) read += (double)s[r] * q[k];
        }
        read = nemo_warp_total(read);
        if (lane == 0) out[t * valueDim + i] = (float)(read * scale);
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int k = lane + r * WARP;
        if (k < keys) row[k] = s[r];
    }
}

// The RMS is taken over the gated values of just this head, with its own gain.
extern "C" __global__ void nemo_delta_finish(float* out, const float* gate, const float* gain,
                                               int heads, int values) {
    __shared__ double partial[2];
    const int v = threadIdx.x, channel = blockIdx.x * values + v;
    const size_t at = (size_t)blockIdx.y * heads * values + channel;
    const double y = v < values ? (double)out[at] * activation(gate[at], 0) : 0.0;
    const double ss = block_sum_f64(y * y, partial);
    if (v < values) out[at] = (float)(y / sqrt(ss / values + 1e-5) * gain[channel]);
}
