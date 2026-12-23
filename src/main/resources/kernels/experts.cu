// The experts of a prompt's rows in float16 (half_experts.cuh), compiled for one format of weights,
// EXPERT_WEIGHTS.

#include "expert_group.cuh"
#include "mxfp4.cuh"
#include "table_value.cuh"
#ifdef CODEBOOK
#include "iq.cuh"
#endif
#include "half_experts.cuh"

EXPERTS_ENTRY(experts_32, EXPERT_WEIGHTS, 2)
EXPERTS_ENTRY(experts_64, EXPERT_WEIGHTS, 4)
EXPERTS_ENTRY(experts_128, EXPERT_WEIGHTS, 8)

// The input rows in the order of the groups, as halves: place p has row rowOf[p].
// grid = (ceil(cols / 256), places), block = 256 threads.
extern "C" __global__ void experts_inputs(const float* __restrict__ x, const int* __restrict__ rowOf, __half* __restrict__ out, int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cols) out[(size_t)blockIdx.y * cols + i] = saturated(x[(size_t)rowOf[blockIdx.y] * cols + i]);
}

// expert_mix (kernels.cu) for the slots at places [lo, hi), the only ones `y` has: the first ones begin
// the sums and the others add to them.
extern "C" __global__ void experts_mix(const float* __restrict__ y, const float* __restrict__ shares, const int* __restrict__ slotOf, float* __restrict__ out,
                                       int dim, int used, int lo, int hi) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const size_t t = blockIdx.y;
    float s = lo ? out[t * dim + i] : 0.0f;
    for (int k = 0; k < used; k++) {
        const int place = slotOf[t * used + k];
        if (place >= lo && place < hi) s += shares[t * used + k] * y[(size_t)(place - lo) * dim + i];
    }
    out[t * dim + i] = s;
}
