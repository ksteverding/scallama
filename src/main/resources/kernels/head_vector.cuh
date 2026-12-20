__device__ __forceinline__ void put(float* out, float v) { *out = v; }
__device__ __forceinline__ void put(__half* out, float v) { *out = saturated(v); }

// One head vector, by a block with a thread per rotary pair: normalized if `gain` is given,
// turned on each pair's axis if `invFreq` is given, then passed to write(index, value).
// Each component belongs to one pair, so in-place writes are safe.
//
// A negative lead rotates adjacent pairs. Otherwise lead counts the split pairs
// that turn. The remaining components still take part in normalization and storage.
template <class Write>
__device__ __forceinline__ void head_components(const float* in, Write write, const float* gain, const double* invFreq,
                                            int headDim, int row, int pos0, int lead, const int* at,
                                            const int* axes, float eps, float* partial) {
    const int half = headDim / 2, i = threadIdx.x;
    const bool live = i < half;
    const int ia = i < lead ? i : 2 * i, ib = i < lead ? i + lead : 2 * i + 1;
    float a = live ? in[ia] : 0.0f, b = live ? in[ib] : 0.0f;
    if (gain) {
        float squares = block_sum(a * a + b * b, partial), added = eps;
        // An element beyond 1.8e19 has a square that FP32 does not hold, and smaller ones a sum
        // that it does not: the scale would be zero, and the vector with it. Such a vector is
        // summed again 2^70 times smaller, which is exact and holds 512 squares of the largest
        // float; eps is nothing beside them. (Every thread has the same sum, and so the same branch.)
        if (isinf(squares)) {
            a *= 0x1p-70f;
            b *= 0x1p-70f;
            squares = block_sum(a * a + b * b, partial);
            added = 0.0f;
        }
        const float scale = rsqrtf(squares / (float)headDim + added);
        if (live) {
            a *= scale * gain[ia];
            b *= scale * gain[ib];
        }
    }
    if (!live) return;
    if (invFreq && (lead < 0 || i < lead) && !(at && axes[i] < 0)) {
        const double invTwoPi = 0.15915494309189533577;
        const double twoPi = 6.2831853071795864769;
        const double angle = (double)(at ? at[3 * row + axes[i]] : pos0 + row) * invFreq[i];
        const double reduced = fma(-twoPi, floor(angle * invTwoPi), angle);
        float sn, c;
        sincosf((float)reduced, &sn, &c);
        const float ra = a * c - b * sn, rb = a * sn + b * c;
        a = ra;
        b = rb;
    }
    write(ia, a);
    write(ib, b);
}

template <typename OUT>
__device__ __forceinline__ void head_vector(const float* in, OUT* out, const float* gain, const double* invFreq,
                                            int headDim, int row, int pos0, int lead, const int* at,
                                            const int* axes, float eps, float* partial) {
    head_components(in, [=](int i, float x) { put(out + i, x); }, gain, invFreq, headDim, row, pos0, lead, at, axes, eps, partial);
}
