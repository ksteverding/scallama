// A guard, because research/experiments/nemo/experts.cu includes both files that read this one.
#ifndef ROUTE_MAX
#define ROUTE_MAX 1024 // most experts of a layer
#define ROUTE_USED 32  // most experts a row uses

// Select the top `used` experts from `count` scores per row, highest first. Each thread
// ranks an expert by counting how many precede it. Treat NaN as negative infinity and
// break ties by lower index so each rank has a unique writer.
// Apply softmax or sigmoid to the selected scores in double precision to get routing
// weights, as in `Routing.select` on the host. For choice k, write the ID, weight and address
// (from `where` to `bases`) at slot `row * used + k`. The ordered form can omit both
// address tables when the host places weights. Inkling 2 adds the per-expert bias
// `pick` to the sigmoid for ranking only, Mistral 5 Flash to the logit (`LogitBias`).
// It leaves the routing weights unchanged.
// grid = (1, n), a block of whole warps, at least `used` threads; `scores` is [n x count].
template<bool Ordered, bool Sigmoid = false, bool LogitBias = false>
__device__ __forceinline__ void route_experts(const float* __restrict__ scores, const u8* const* __restrict__ where,
                                               const u8** __restrict__ bases, float* __restrict__ shares,
                                               int* __restrict__ ids, int count, int used, const float* __restrict__ bias,
                                               bool normalize = true, float scale = 1.0f, const float* __restrict__ pick = nullptr) {
    __shared__ float s[ROUTE_MAX];
    __shared__ float chosenBy[Sigmoid ? ROUTE_MAX : 1];
    __shared__ int chosen[ROUTE_USED];
    const size_t t = blockIdx.y;
    const float* rank = Sigmoid && pick ? chosenBy : s;
    for (int j = threadIdx.x; j < count; j += blockDim.x) {
        float v = scores[t * count + j];
        if (bias) v += bias[j];
        s[j] = v == v ? v : __int_as_float(0xff800000);
        if (Sigmoid && pick) {
            if (LogitBias) chosenBy[j] = s[j] + pick[j];
            else chosenBy[j] = (float)(1.0 / (1.0 + exp(-(double)s[j]))) + pick[j];
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < count; e += blockDim.x) {
        const float mine = rank[e];
        int before = 0;
        // Evaluate both comparisons together so equal scores cost no branch within the warp.
        #pragma unroll 32
        for (int j = 0; j < count; j++) before += (rank[j] > mine) | ((rank[j] == mine) & (j < e));
        if (before < used) chosen[before] = e;
    }
    __syncthreads();
    if (threadIdx.x < WARP) {
        const float best = s[chosen[0]];
        const bool active = threadIdx.x < used;
        const int e = active ? chosen[threadIdx.x] : 0;
        // Softmax gives tied maxima unit weight, avoiding infinity - infinity.
        const double w = !active ? 0.0
                       : Sigmoid ? 1.0 / (1.0 + exp(-(double)s[e]))
                       : s[e] == best ? 1.0 : exp((double)(s[e] - best));
        double sum = w;
        if (Ordered && normalize) {
            // Match Routing.select's addition order. At a float midpoint
            // the last bit of the double sum can change a routing weight.
            sum = 0.0;
            for (int i = 0; i < used; ++i) sum += __shfl_sync(0xffffffffu, w, i);
        } else if (!Ordered) {
            #pragma unroll
            for (int o = WARP / 2; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        if (active) {
            const size_t slot = t * used + threadIdx.x;
            // A partial exact pool needs the choices before it can place weights.
            if (!Ordered || where) bases[slot] = where[e];
            // Mistral 5 Flash divides by the plain sum. Shares that are all zero stay zero here.
            const double share = !normalize ? w
                               : LogitBias ? (sum > 0.0 ? w / sum : 0.0)
                               : w / (Sigmoid ? sum + 1e-20 : sum);
            shares[slot] = (float)(share * scale);
            ids[slot] = e;
        }
    }
}
#endif
