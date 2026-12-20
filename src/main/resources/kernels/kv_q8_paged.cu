#include "paged_rows.cuh"
#include "kv_q8_online.cuh"
#include "kv_q8_pages.cuh"

// What a slice of the kernel of a block a query head is no shorter than.
#define Q8_POSITION_CHUNK 64

template<int D>
__device__ __forceinline__ void attend_paged_kv_q8(const float* q, float* out, const PagedRowPlace* slots,
        float* partial, int heads, int kvHeads, unsigned window, size_t kOffset, size_t vOffset, float scale, const float* sinks) {
    const unsigned row = blockIdx.x / heads, h = blockIdx.x % heads;
    const PagedRowPlace place = slots[row];
    const unsigned count = q8_visible(place, window), slices = q8_slices(count, Q8_POSITION_CHUNK, gridDim.y);
    if (blockIdx.y >= slices) return;
    const size_t firstHead = (size_t)row * heads;
    const unsigned first = (unsigned)place.pos + 1 - count;
    if (slices > 1) partial += firstHead * gridDim.y * (D + 2);
    attend_kv_q8<D>(q + firstHead * D, Q8Pages{place.pages, kOffset, vOffset, first},
                    out + firstHead * D, partial, h, heads, kvHeads, count, slices, scale, sinks);
}

#define ATTEND_PAGED_KV_Q8(D) \
extern "C" __global__ void attend_paged_kv_q8_d##D(const float* q, float* out, const PagedRowPlace* slots, \
        float* partial, int heads, int kvHeads, unsigned window, size_t kOffset, size_t vOffset, float scale, const float* sinks) { \
    attend_paged_kv_q8<D>(q, out, slots, partial, heads, kvHeads, window, kOffset, vOffset, scale, sinks); \
}
ATTEND_PAGED_KV_Q8(32)
ATTEND_PAGED_KV_Q8(64)
ATTEND_PAGED_KV_Q8(80)
ATTEND_PAGED_KV_Q8(96)
ATTEND_PAGED_KV_Q8(128)
ATTEND_PAGED_KV_Q8(256)
ATTEND_PAGED_KV_Q8(512)

// Same weights and accumulation order as attention_merge with one head and fixed stripes
// (`blockDim.x / headDim`). A row owns room for maxSlices per head, packed at its actual
// slice count within it; `chunk` is the reading kernel's, so that the slices are counted
// as it counted them.
extern "C" __global__ void merge_paged_kv_q8(float* partial, float* out, const PagedRowPlace* slots,
        int heads, int headDim, unsigned window, unsigned maxSlices, unsigned chunk, const float* sinks) {
    __shared__ float red[1024];
    const unsigned row = blockIdx.x / heads, h = blockIdx.x % heads;
    const unsigned slices = q8_slices(q8_visible(slots[row], window), chunk, maxSlices);
    if (slices == 1) return; // The read kernel wrote this head directly.
    float* m = partial + ((size_t)row * heads * maxSlices + (size_t)h * slices) * (headDim + 2);
    const float* sm = m + slices;
    const float* sums = sm + slices;
    const unsigned tid = threadIdx.x;
    const unsigned stripes = blockDim.x / (unsigned)headDim;
    if (tid < WARP) {
        float mx = -0x1.fffffep127f;
        bool any = false;
        for (unsigned p = tid; p < slices; p += WARP)
            if (sm[p] > 0.0f) { mx = any ? fmaxf(mx, m[p]) : m[p]; any = true; }
        #pragma unroll
        for (int o = WARP / 2; o > 0; o >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, mx, o);
            const int oa = __shfl_xor_sync(0xffffffffu, any ? 1 : 0, o);
            if (oa) { mx = any ? fmaxf(mx, om) : om; any = true; }
        }
        float den = 0.0f;
        for (unsigned p = tid; p < slices; p += WARP)
            den += (sm[p] > 0.0f ? (m[p] == mx ? 1.0f : expf(m[p] - mx)) : 0.0f) * sm[p];
        #pragma unroll
        for (int o = WARP / 2; o > 0; o >>= 1) den += __shfl_xor_sync(0xffffffffu, den, o);
        __syncwarp();
        for (unsigned p = tid; p < slices; p += WARP)
            m[p] = sink_div(sm[p] > 0.0f ? (m[p] == mx ? 1.0f : expf(m[p] - mx)) : 0.0f, den, mx, sinks, h);
    }
    __syncthreads();
    if (stripes == 1) {
        float num = 0.0f;
        for (unsigned p = 0; p < slices; ++p) num += m[p] * sums[(size_t)p * headDim + tid];
        out[(size_t)blockIdx.x * headDim + tid] = num;
    } else {
        const unsigned d = tid % (unsigned)headDim, s = tid / (unsigned)headDim;
        float num = 0.0f;
        for (unsigned p = s; p < slices; p += stripes) num += m[p] * sums[(size_t)p * headDim + d];
        red[tid] = num;
        __syncthreads();
        if (s == 0) {
            float total = 0.0f;
            for (unsigned k = 0; k < stripes; ++k) total += red[d + k * (unsigned)headDim];
            out[(size_t)blockIdx.x * headDim + d] = total;
        }
    }
}
