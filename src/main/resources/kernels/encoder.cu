// A warp owns one (query, head). The table starts with one sentence index per
// packed row followed by the exclusive sentence offsets. Keys on either side of
// the query are visible up to those offsets. Online softmax needs no score matrix.
//
// A head of up to 512 components is covered by strips of 64, two components a lane; the
// score of a key is the same in every strip, so the dot product and the softmax weights are
// made once per key and each strip only keeps its numerators. Wider heads fall back to the
// strip-at-a-time form below, which recomputes the dot for every strip.
template <int STRIPS>
__device__ __forceinline__ void encoder_attention_strips(const float* q, const float* k, const float* v,
        const int* table, float* out, int rows, int heads, int dim, float scale) {
    const int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (row >= rows) return;
    const int lane = threadIdx.x % WARP, head = blockIdx.y, stride = heads * dim;
    const int first = table ? table[rows + table[row]] : 0;
    const int end = table ? table[rows + table[row] + 1] : rows;
    const size_t at = (size_t)row * stride + head * dim;
    float a[STRIPS], b[STRIPS];
    #pragma unroll
    for (int s = 0; s < STRIPS; s++) { a[s] = 0.0f; b[s] = 0.0f; }
    float top = -__int_as_float(0x7f800000), mass = 0.0f;
    for (int j = first; j < end; ++j) {
        const size_t base = (size_t)j * stride + head * dim;
        float dot = 0.0f;
        for (int i = lane; i < dim; i += WARP) dot += q[at + i] * k[base + i];
        dot = warp_sum(dot);
        const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
        const float next = fmaxf(top, score);
        const float old = expf(top - next), weight = expf(score - next);
        mass = mass * old + weight;
        #pragma unroll
        for (int s = 0; s < STRIPS; s++) {
            const int d = 2 * WARP * s + lane;
            if (d < dim) a[s] = a[s] * old + weight * v[base + d];
            if (d + WARP < dim) b[s] = b[s] * old + weight * v[base + d + WARP];
        }
        top = next;
    }
    #pragma unroll
    for (int s = 0; s < STRIPS; s++) {
        const int d = 2 * WARP * s + lane;
        if (d < dim) out[at + d] = a[s] / mass;
        if (d + WARP < dim) out[at + d + WARP] = b[s] / mass;
    }
}

extern "C" __global__ void encoder_attention(const float* q, const float* k, const float* v,
        const int* table, float* out, int rows, int heads, int dim, float scale) {
    const int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (row >= rows) return;
    const int lane = threadIdx.x % WARP, head = blockIdx.y, stride = heads * dim;
    const int first = table ? table[rows + table[row]] : 0;
    const int end = table ? table[rows + table[row] + 1] : rows;
    const size_t at = (size_t)row * stride + head * dim;
    const int strips = (dim + 2 * WARP - 1) / (2 * WARP);
    if (dim <= 2 * WARP) {
        const float q0 = lane < dim ? q[at + lane] : 0.0f;
        const float q1 = lane + WARP < dim ? q[at + lane + WARP] : 0.0f;
        float top = -__int_as_float(0x7f800000), mass = 0.0f, a = 0.0f, b = 0.0f;
        const int d = lane;
        for (int j = first; j < end; ++j) {
            const size_t base = (size_t)j * stride + head * dim;
            float dot = 0.0f;
            if (lane < dim) dot = q0 * k[base + lane];
            if (lane + WARP < dim) dot += q1 * k[base + lane + WARP];
            dot = warp_sum(dot);
            const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
            const float next = fmaxf(top, score);
            const float old = expf(top - next), weight = expf(score - next);
            mass = mass * old + weight;
            if (d < dim) a = a * old + weight * v[base + d];
            if (d + WARP < dim) b = b * old + weight * v[base + d + WARP];
            top = next;
        }
        if (d < dim) out[at + d] = a / mass;
        if (d + WARP < dim) out[at + d + WARP] = b / mass;
        return;
    }
    switch (strips) {
        case 2: encoder_attention_strips<2>(q, k, v, table, out, rows, heads, dim, scale); return;
        case 3: encoder_attention_strips<3>(q, k, v, table, out, rows, heads, dim, scale); return;
        case 4: encoder_attention_strips<4>(q, k, v, table, out, rows, heads, dim, scale); return;
        case 5: encoder_attention_strips<5>(q, k, v, table, out, rows, heads, dim, scale); return;
        case 6: encoder_attention_strips<6>(q, k, v, table, out, rows, heads, dim, scale); return;
        case 7: encoder_attention_strips<7>(q, k, v, table, out, rows, heads, dim, scale); return;
        case 8: encoder_attention_strips<8>(q, k, v, table, out, rows, heads, dim, scale); return;
        default: break;
    }
    // Wider than 512 components: the old strip-by-strip form, one dot product per strip.
    for (int strip = 0; strip < dim; strip += 2 * WARP) {
        float top = -__int_as_float(0x7f800000), mass = 0.0f, a = 0.0f, b = 0.0f;
        const int d = strip + lane;
        for (int j = first; j < end; ++j) {
            const size_t base = (size_t)j * stride + head * dim;
            float dot = 0.0f;
            for (int i = lane; i < dim; i += WARP) dot += q[at + i] * k[base + i];
            dot = warp_sum(dot);
            const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
            const float next = fmaxf(top, score);
            const float old = expf(top - next), weight = expf(score - next);
            mass = mass * old + weight;
            if (d < dim) a = a * old + weight * v[base + d];
            if (d + WARP < dim) b = b * old + weight * v[base + d + WARP];
            top = next;
        }
        if (d < dim) out[at + d] = a / mass;
        if (d + WARP < dim) out[at + d + WARP] = b / mass;
    }
}

#include "normalization.cuh"

// Affine LayerNorm of the rounded residual sum. The first two reductions finish
// before any thread overwrites the input row.
extern "C" __global__ void encoder_post_norm(float* x, const float* update, const float* projectionBias, const float* gain,
        const float* bias, int dim, float eps) {
    __shared__ NormPartial partial;
    const size_t row = (size_t)blockIdx.x * dim;
    auto residual = [=](int d) {
        const float y = update[row + d];
        return x[row + d] + (projectionBias ? y + projectionBias[d] : y);
    };
    // A thread keeps up to four residual coordinates across the reductions.
    // At 256 threads this reads each input once for widths through 1,024.
    constexpr int N = 4;
    float values[N], sum = 0.0f;
    const int offset = threadIdx.x + N * blockDim.x;
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        const int d = threadIdx.x + i * blockDim.x;
        if (d < dim) {
            values[i] = residual(d);
            sum += values[i];
        }
    }
    for (int d = offset; d < dim; d += blockDim.x) sum += residual(d);
    const float mean = block_sum(sum, partial.f) / dim;
    float squared = 0.0f;
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        const int d = threadIdx.x + i * blockDim.x;
        if (d < dim) {
            const float delta = values[i] - mean;
            squared += delta * delta;
        }
    }
    for (int d = offset; d < dim; d += blockDim.x) {
        const float delta = residual(d) - mean;
        squared += delta * delta;
    }
    const float ss = block_sum(squared, partial.f);
    if (refine_layer_norm(mean, ss, dim)) {
        layer_norm_f64(residual, gain, bias, x + row, dim, eps, partial.d);
        return;
    }
    const float inv = rsqrtf(ss / dim + eps);
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        const int d = threadIdx.x + i * blockDim.x;
        if (d < dim) x[row + d] = (values[i] - mean) * inv * gain[d] + bias[d];
    }
    for (int d = offset; d < dim; d += blockDim.x)
        x[row + d] = (residual(d) - mean) * inv * gain[d] + bias[d];
}

// One block emits one sentence vector. Mean pooling averages in double, as on
// the processor. A zero-length vector of values stays zero after normalization.
extern "C" __global__ void encoder_pool(const float* x, const int* bounds, float* out, int dim, int rows, int mean) {
    __shared__ double partial[256];
    const int text = blockIdx.x, first = bounds ? bounds[text] : 0;
    const int count = mean ? (bounds ? bounds[text + 1] - first : rows) : 1;
    float* vector = out + (size_t)text * dim;
    double squared = 0.0;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        double sum = 0.0;
        for (int j = 0; j < count; ++j) sum += x[(size_t)(first + j) * dim + d];
        const float value = (float)(sum / count);
        vector[d] = value;
        squared += (double)value * value;
    }
    partial[threadIdx.x] = squared;
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        __syncthreads();
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
    const double norm = sqrt(partial[0]);
    if (norm > 0.0f)
        for (int d = threadIdx.x; d < dim; d += blockDim.x) vector[d] /= norm;
}

// A long text's mean is summed by one block per chunk of rows, into double partial sums, as
// the processor adds the whole text in double. The scratch is the pass's freed Q region (the
// caller checks it holds two floats per partial). `offsets` is the chunks before every text in
// that region (absent for one text).
extern "C" __global__ void encoder_pool_sum(const float* x, const int* bounds, const int* offsets, double* partial,
        int dim, int rows, int texts, int chunk) {
    int text = 0, index = blockIdx.x;
    if (offsets) {
        int lo = 0, hi = texts - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (offsets[mid] <= index) lo = mid; else hi = mid - 1;
        }
        text = lo;
        index -= offsets[text];
    }
    const int first = bounds ? bounds[text] : 0;
    const int count = bounds ? bounds[text + 1] - first : rows;
    const int from = first + index * chunk, n = min(chunk, count - index * chunk);
    double* to = partial + (size_t)blockIdx.x * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        double sum = 0.0;
        for (int j = 0; j < n; j++) sum += x[(size_t)(from + j) * dim + d];
        to[d] = sum;
    }
}

// One block per text puts its chunks together, divides by the row count and normalizes.
extern "C" __global__ void encoder_pool_finish(const double* partial, const int* bounds, const int* offsets,
        float* out, int dim, int rows, int chunk) {
    __shared__ double squares[256];
    const int text = blockIdx.x;
    const int first = bounds ? bounds[text] : 0;
    const int count = bounds ? bounds[text + 1] - first : rows;
    const int at = offsets ? offsets[text] : 0;
    const int chunks = (count + chunk - 1) / chunk;
    float* vector = out + (size_t)text * dim;
    double squared = 0.0;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        double sum = 0.0;
        for (int c = 0; c < chunks; c++) sum += partial[(size_t)(at + c) * dim + d];
        const float value = (float)(sum / count);
        vector[d] = value;
        squared += (double)value * value;
    }
    squares[threadIdx.x] = squared;
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        __syncthreads();
        if (threadIdx.x < stride) squares[threadIdx.x] += squares[threadIdx.x + stride];
    }
    __syncthreads();
    const double norm = sqrt(squares[0]);
    if (norm > 0.0f)
        for (int d = threadIdx.x; d < dim; d += blockDim.x) vector[d] /= norm;
}

// One thread per rotary pair of a packed Nomic head. Its position restarts at
// the sentence boundary. Q and K share the sine and cosine and V only moves.
extern "C" __global__ void encoder_split_rotary(const float* packed, float* q, float* k, float* v,
        const int* table, const double* frequencies, int rows, int heads, int width, int lead) {
    const int pairs = (width + 1) / 2, dim = heads * width;
    const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (size_t)rows * heads * pairs) return;
    const int pair = index % pairs, head = index / pairs % heads, row = index / pairs / heads;
    const size_t dst = ((size_t)row * heads + head) * width;
    const float* src = packed + (size_t)row * 3 * dim + head * width;
    if (pair == width / 2 || (lead >= 0 && pair >= lead)) {
        for (int d = 2 * pair; d < width && d < 2 * pair + 2; ++d) {
            q[dst + d] = src[d];
            k[dst + d] = src[dim + d];
            v[dst + d] = src[2 * dim + d];
        }
        return;
    }
    const int a = pair < lead ? pair : 2 * pair, b = pair < lead ? pair + lead : 2 * pair + 1;
    const int position = row - (table ? table[rows + table[row]] : 0);
    const double twoPi = 6.283185307179586;
    double angle = (double)position * frequencies[pair];
    angle -= twoPi * floor(angle / twoPi);
    float sn, c;
    sincosf((float)angle, &sn, &c);
    q[dst + a] = src[a] * c - src[b] * sn;
    q[dst + b] = src[a] * sn + src[b] * c;
    k[dst + a] = src[dim + a] * c - src[dim + b] * sn;
    k[dst + b] = src[dim + a] * sn + src[dim + b] * c;
    v[dst + a] = src[2 * dim + a];
    v[dst + b] = src[2 * dim + b];
}

template<typename T>
__device__ __forceinline__ T encoder_narrow(float v);
template<>
__device__ __forceinline__ float encoder_narrow<float>(float v) { return v; }
template<>
__device__ __forceinline__ __half encoder_narrow<__half>(float v) { return saturated(v); }

template<typename T>
__device__ void encoder_activation(const float* up, const float* upBias, const float* gate, const float* gateBias,
        T* out, size_t elems, int dim, int fn) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elems) return;
    const float u = upBias ? up[i] + upBias[i % dim] : up[i];
    const float value = gate ? gated_value(gateBias ? gate[i] + gateBias[i % dim] : gate[i], u, fn) : activation(u, fn);
    // A finite activation beyond the range of float16 (the product's input) stays finite.
    out[i] = encoder_narrow<T>(value);
}

#define ENCODER_ACTIVATE(name, T)                                                            \
    extern "C" __global__ void name(const float* up, const float* ub, const float* gate,       \
            const float* gb, T* out, size_t elems, int dim, int fn) {                         \
        encoder_activation(up, ub, gate, gb, out, elems, dim, fn);                            \
    }
ENCODER_ACTIVATE(encoder_activate, float)
ENCODER_ACTIVATE(encoder_activate_half, __half)
