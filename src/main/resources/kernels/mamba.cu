#include "normalization.cuh"

// Recurrent.Run.words, four words per independent sequence segment in this launch.
struct Run {
    float* maps;
    float* inputs;
    int row0, n;
    float* history;
};

// The projection holds [z, xBC, time logits]. One thread owns a channel for
// the entire segment, so it can replace the raw values as it consumes them.
extern "C" __global__ void mamba_prepare(float* rows, const Run* runs, size_t inputsAt, const float* taps,
                                         const float* bias, const float* dtBias, int inner, int mixed, int heads) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= mixed + heads) return;
    const Run run = runs[blockIdx.y];
    const int width = inner + mixed + heads;
    float* first = rows + (size_t)run.row0 * width + inner + c;
    if (c >= mixed) {
        const float b = dtBias[c - mixed];
        for (int t = 0; t < run.n; ++t) {
            const float s = first[(size_t)t * width] + b;
            first[(size_t)t * width] = s > 20.0f ? s : log1pf(expf(s));
        }
        return;
    }

    float* window = run.inputs + inputsAt + c;
    float oldest = window[0], middle = window[mixed], newest = window[2 * mixed];
    const float* w = taps + 4 * c;
    for (int t = 0; t < run.n; ++t) {
        const float x = first[(size_t)t * width];
        const float sum = oldest * w[0] + middle * w[1] + newest * w[2] + x * w[3];
        first[(size_t)t * width] = activation(sum + bias[c], 0);
        oldest = middle;
        middle = newest;
        newest = x;
    }
    window[0] = oldest;
    window[mixed] = middle;
    window[2 * mixed] = newest;
}

// One warp owns one row S[head,channel,:]. The lanes beyond a short row
// still take part in the readout. Only updated state contributes to it.
extern "C" __global__ void mamba_scan(const float* rows, const Run* runs, size_t mapsAt, const float* a,
                                      const float* d, int inner, int heads, int groups, int state, float* out) {
    const int channel = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (channel >= inner) return;
    const Run run = runs[blockIdx.y];
    const int lane = threadIdx.x % WARP;
    const int head = channel / (inner / heads), group = channel / (inner / groups);
    const int width = 2 * inner + 2 * groups * state + heads;
    float* matrix = run.maps + mapsAt + (size_t)channel * state;
    float s[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = lane + r * WARP;
        s[r] = i < state ? matrix[i] : 0.0f;
    }
    for (int t = 0; t < run.n; ++t) {
        const size_t row = run.row0 + t;
        const float* p = rows + row * width;
        const float* b = p + 2 * inner + group * state;
        const float* c = b + groups * state;
        const float dt = p[width - heads + head];
        const float decay = expf(a[head] * dt);
        const float x = p[inner + channel], scaled = x * dt;
        float read = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = lane + r * WARP;
            if (i < state) {
                s[r] = s[r] * decay + b[i] * scaled;
                read += s[r] * c[i];
            }
        }
        read = warp_sum(read);
        if (lane == 0) out[row * inner + channel] = (read + x * d[head]) * activation(p[channel], 0);
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = lane + r * WARP;
        if (i < state) matrix[i] = s[r];
    }
}

// Each contiguous group has its own gains and its own RMS of the gated values.
extern "C" __global__ void mamba_norm(float* out, const float* gain, int groups, int groupDim, float eps) {
    __shared__ NormPartial partial;
    const int first = (blockIdx.x % groups) * groupDim;
    float* group = out + (size_t)blockIdx.x * groupDim;
    normalize_rms_row(group, gain + first, group, groupDim, eps, partial);
}
