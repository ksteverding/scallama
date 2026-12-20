// An expert's weights and the consecutive input rows routed to it.
struct ExpertGroup {
    const u8* base;
    int first;
    int count;
};

// One launch covers the groups and pairs gate and up if blocks0 < gridDim.x.
// BOUNDS is empty or a `__launch_bounds__` for the entry (FEW_TWO_BLOCKS).
#define FEW_GROUPED_AS(NAME, BODY, CODE) FEW_GROUPED_BOUNDED(NAME, BODY, CODE, )
#define FEW_GROUPED_BOUNDED(NAME, BODY, CODE, BOUNDS)                                                     \
    extern "C" __global__ void BOUNDS NAME(                                                               \
            const ExpertGroup* __restrict__ groups, size_t offset0, size_t offset1,                       \
            const CODE* __restrict__ xq, const float* __restrict__ xd, const float* __restrict__ xs,      \
            float* __restrict__ y0, float* __restrict__ y1, int rows, int cols, int blocks0, int shared) {\
        const ExpertGroup g = groups[blockIdx.y];                                                         \
        if (g.count == 0) return;                                                                         \
        const size_t f = (size_t)g.first;                                                                 \
        const bool second = blockIdx.x >= blocks0;                                                        \
        const u8* w = g.base + (second ? offset1 : offset0);                                              \
        float* y = (second ? y1 : y0) + f * rows;                                                         \
        const int block = blockIdx.x - (second ? blocks0 : 0);                                            \
        BODY(w, xq + f * cols, xd + f * (cols / WARP), xs + f * (cols / WARP), y, rows, cols, g.count,    \
             false, shared, block);                                                                       \
    }
