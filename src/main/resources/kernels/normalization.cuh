// Shared scratch for block-wide norm reductions; the double view is only used on the cold
// high-precision fallback so normal finite rows execute no FP64 instructions.
union NormPartial {
    float f[8];
    double d[8];
};

// Up to 6 float4s per thread at blockDim.x = 256 (6,144 floats/row) stay in registers across
// the reduction with zero local spills, reading each row from DRAM once instead of 2-5 times.
#define NORM_REG_CHUNKS 6

__device__ __noinline__ double block_sum_f64(double v, double* partial) {
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (threadIdx.x % WARP == 0) partial[threadIdx.x / WARP] = v;
    __syncthreads();
    double s = 0.0;
    for (int i = 0; i < blockDim.x / WARP; i++) s += partial[i];
    __syncthreads();
    return s;
}

__device__ __noinline__ double rms_scale_f64(const float* xr, int dim, float eps, double* partial) {
    double ss = 0.0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const double v = (double)xr[i];
        ss += v * v;
    }
    return 1.0 / sqrt(block_sum_f64(ss, partial) / (double)dim + (double)eps);
}

__device__ __forceinline__ float vec_sum_sq(const float* __restrict__ xr, int dim) {
    float ss = 0.0f;
    if ((dim & 3) == 0 && (((size_t)xr & 15) == 0)) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const int n4 = dim >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = x4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
    }
    return ss;
}

// Each block reduces the entire input. With several blocks per row, each then
// writes its own stripes. In-place callers use a single block per row.
// The scalar writer takes element indices, the vector writer float4 indices.
template <class Scalar, class Vector>
__device__ __forceinline__ void rms_row(const float* xr, const float* __restrict__ gain, int dim, float eps,
                                         NormPartial& partial, bool aligned, int stripe, int stripes,
                                         Scalar scalar, Vector vector) {
    const int tid = threadIdx.x, B = blockDim.x;
    const int first = stripe * B + tid, step = stripes * B, n4 = dim >> 2;
    const bool vec = aligned && (dim & 3) == 0 && ((((size_t)xr | (size_t)gain) & 15) == 0);
    if (vec && stripes == 1 && n4 <= B * NORM_REG_CHUNKS) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* g4 = reinterpret_cast<const float4*>(gain);
        float4 reg[NORM_REG_CHUNKS];
        float ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < NORM_REG_CHUNKS; k++) {
            const int i = tid + k * B;
            if (i < n4) {
                const float4 v = x4[i];
                reg[k] = v;
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        ss = block_sum(ss, partial.f);
        if (isinf(ss)) {
            const double scale = rms_scale_f64(xr, dim, eps, partial.d);
            for (int i = tid; i < dim; i += B) scalar(i, (float)((double)xr[i] * scale) * gain[i]);
            return;
        }
        const float scale = rsqrtf(ss / (float)dim + eps);
        #pragma unroll
        for (int k = 0; k < NORM_REG_CHUNKS; k++) {
            const int i = tid + k * B;
            if (i < n4) {
                const float4 v = reg[k], g = g4[i];
                vector(i, make_float4(v.x * scale * g.x, v.y * scale * g.y, v.z * scale * g.z, v.w * scale * g.w));
            }
        }
        return;
    }
    float ss = vec ? vec_sum_sq(xr, dim) : 0.0f;
    if (!vec) for (int i = tid; i < dim; i += B) ss += xr[i] * xr[i];
    ss = block_sum(ss, partial.f);
    if (isinf(ss)) {
        const double scale = rms_scale_f64(xr, dim, eps, partial.d);
        for (int i = first; i < dim; i += step) scalar(i, (float)((double)xr[i] * scale) * gain[i]);
        return;
    }
    const float scale = rsqrtf(ss / (float)dim + eps);
    if (vec) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* g4 = reinterpret_cast<const float4*>(gain);
        for (int i = first; i < n4; i += step) {
            const float4 v = x4[i], g = g4[i];
            vector(i, make_float4(v.x * scale * g.x, v.y * scale * g.y, v.z * scale * g.z, v.w * scale * g.w));
        }
    } else {
        for (int i = first; i < dim; i += step) scalar(i, xr[i] * scale * gain[i]);
    }
}

__device__ __forceinline__ void normalize_rms_row(const float* xr, const float* __restrict__ gain, float* out,
                                                  int dim, float eps, NormPartial& partial) {
    rms_row(xr, gain, dim, eps, partial, ((size_t)out & 15) == 0, 0, 1,
            [=](int i, float v) { out[i] = v; },
            [=](int i, float4 v) { reinterpret_cast<float4*>(out)[i] = v; });
}

// When the standard deviation is below 1/1024 of the mean magnitude, even a one-ulp
// error in the mean can move the normalized row by 1e-4 or more. A constant row
// should give exactly the bias, even at the small epsilons used by text encoders.
__device__ __forceinline__ bool refine_layer_norm(float mean, float ss, int dim) {
    return !isfinite(mean) || !isfinite(ss) || ss < (0x1p-20f * dim) * mean * mean;
}

// Read either a plain row or the rounded residual. Finish both reductions before
// overwriting the row, with each thread still owning the same coordinates.
template <class Read>
__device__ __noinline__ void layer_norm_f64(Read read, const float* gain, const float* bias, float* out,
                                            int dim, float eps, double* partial) {
    double sum = 0.0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += read(i);
    const double mean = block_sum_f64(sum, partial) / dim;
    double ss = 0.0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const double delta = read(i) - mean;
        ss += delta * delta;
    }
    const double scale = 1.0 / sqrt(block_sum_f64(ss, partial) / dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        out[i] = (float)((read(i) - mean) * scale) * gain[i] + bias[i];
}
