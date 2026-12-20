#include "paged_rows.cuh"
#include "attention_once.cuh"

struct PagedHalfRows {
    const u8* const* pages;
    size_t kOffset, vOffset;
    __device__ __forceinline__ HalfPair pair(unsigned j, size_t width) const {
        const u8* page = reinterpret_cast<const u8*>(__ldg(reinterpret_cast<const unsigned long long*>(pages) + j / KV_PAGE_ROWS));
        const size_t off = (size_t)(j % KV_PAGE_ROWS) * width;
        return {reinterpret_cast<const __half*>(page + kOffset) + off,
                reinterpret_cast<const __half*>(page + vOffset) + off};
    }
};

#define PAGED_ONCE(G, E) \
    extern "C" __global__ void attention_once_paged_g##G##_e##E(                                     \
        const float* q, const PagedRowPlace* slots, size_t kOffset, size_t vOffset, float* partial,  \
        float* out, int heads, int kvHeads, float scale, int window, int slices, int share, const float* sinks) {        \
        __shared__ float shReduce[ONCE_SHMEM(G, E)];                                                 \
        const PagedRowPlace slot = slots[blockIdx.y];                                                \
        attention_once<G, E>(shReduce, q, PagedHalfRows{slot.pages, kOffset, vOffset},               \
                             partial, out, (unsigned)slot.pos + 1, heads, kvHeads, scale, window, slices, share, sinks); \
    }

ONCE_SHAPES(PAGED_ONCE)
