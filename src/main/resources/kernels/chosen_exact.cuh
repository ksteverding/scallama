// The slow path of chosen-block attention for inputs at the limits of float.
// Retry a non-finite score, sum of weights or weighted sum of values. For a
// float cache also retry a weight or rescaling factor below the normal range.
// A tiny weight can have a measurable product with a large finite value.
// Redo the whole head of the row, all its slices, in double, as in backend/CpuBlocks.scala.
// The normalized result goes to the part with the flag CHOSEN_DONE in place
// of its sum. attend_chosen_merge takes that result as it is. Where a query,
// key or value is itself non-finite, the float result stands.

#define CHOSEN_DONE (-1.0f) // in a part's sum: its values are the head's finished result

// The cell that the c-th row read by a row is: its chosen blocks, then its own unfinished block.
__device__ __forceinline__ int chosen_cell(const float* list, int c, int picked, int visible, int block) {
    return c < picked ? (int)list[c / block] * block + c % block : visible * block + (c - picked);
}

// One head of one row in double, by all threads of the block (at least headDim of them, in
// whole warps). `scratch` holds 64 doubles of shared memory that the caller no longer needs.
// Writes the head's values to out[0 .. headDim) and returns true, or, where an input is not
// finite, writes nothing and returns false; the same in every thread.
template <typename Rows>
__device__ __noinline__ bool attend_exact(const float* qh, Rows keys, Rows values, const float* list, int picked, int visible,
                                          int block, int all, int kv, int headDim, float scale, double* scratch, float* out) {
    const int tid = threadIdx.x, lane = tid % WARP, warp = tid / WARP, warps = blockDim.x / WARP;
    double* tops = scratch;          // a warp's largest score
    double* weights = scratch + 32;  // the weights of 32 cells at a time
    bool bad = false;
    auto score = [&](int c) {
        const int cell = chosen_cell(list, c, picked, visible, block);
        double dot = 0.0;
        for (int d = lane; d < headDim; d += WARP) {
            const float a = qh[d], b = keys(cell, kv + d);
            bad |= !isfinite(a) || !isfinite(b);
            dot += (double)a * (double)b;
        }
        for (int o = WARP / 2; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        // Rounded on its own: the weights subtract the largest score from this product, and a compiler that
        // fused the two (NVRTC fuses them for compute capability 12.x) would leave the product's rounding
        // error behind, which at these magnitudes is far beyond the float range.
        return __dmul_rn(dot, (double)scale);
    };
    double top = -__longlong_as_double(0x7ff0000000000000LL); // minus infinity
    for (int c = warp; c < all; c += warps) top = fmax(top, score(c));
    if (lane == 0) tops[warp] = top;
    __syncthreads();
    top = -__longlong_as_double(0x7ff0000000000000LL); // minus infinity
    for (int w = 0; w < warps; w++) top = fmax(top, tops[w]);
    double sum = 0.0, acc = 0.0;
    for (int c0 = 0; c0 < all; c0 += 32) {
        const int n = min(32, all - c0);
        for (int c = warp; c < n; c += warps) {
            const double s = score(c0 + c);
            if (lane == 0) weights[c] = exp(s - top);
        }
        __syncthreads();
        for (int c = 0; c < n; c++) {
            sum += weights[c];
            if (tid < headDim) {
                const float v = values(chosen_cell(list, c0 + c, picked, visible, block), kv + tid);
                bad |= !isfinite(v);
                acc += weights[c] * (double)v;
            }
        }
        __syncthreads();
    }
    if (__syncthreads_or(bad)) return false;
    if (tid < headDim) out[tid] = (float)(acc / sum);
    return true;
}
