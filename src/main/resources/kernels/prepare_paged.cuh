extern "C" __global__ void prepare_queries_paged_rows(float* q, const float* gain, const double* invFreq, int heads, int headDim,
                                                      const PagedRowPlace* rows, int lead, float eps, int packed) {
    __shared__ float partial[8];
    float* v = q + (size_t)blockIdx.x * headDim;
    const int pos = (int)rows[blockIdx.x / heads].pos;
    if (packed) {
        __shared__ float prepared[512];
        q8_query(v, prepared, gain, invFreq, headDim, 0, pos, lead, nullptr, nullptr, eps, partial);
    } else head_vector(v, v, gain, invFreq, headDim, 0, pos, lead, nullptr, nullptr, eps, partial);
}

struct WritablePagePlace { u8* const* pages; long long pos; };
static_assert(sizeof(WritablePagePlace) == sizeof(PagedRowPlace));

// One block normalizes and rotates a head. Append reservation has already copied any
// shared destination page. The position for RoPE is absolute even at the first row of a page.
template <bool Q8>
__device__ __forceinline__ void store_paged_head(const float* k, const float* v, const WritablePagePlace* rows, size_t kOffset,
        size_t vOffset, const float* gainK, const float* gainV, const double* invFreq, int kvHeads, int headDim, int lead, float eps) {
    __shared__ float partial[8];
    const WritablePagePlace row = rows[blockIdx.x / kvHeads];
    const unsigned pos = (unsigned)row.pos;
    const bool key = blockIdx.y == 0;
    u8* plane = row.pages[pos / KV_PAGE_ROWS] + (key ? kOffset : vOffset);
    const size_t head = (pos % KV_PAGE_ROWS) * (size_t)kvHeads + blockIdx.x % kvHeads;
    const float* in = (key ? k : v) + (size_t)blockIdx.x * headDim;
    const float* gain = key ? gainK : gainV;
    const double* turn = key ? invFreq : nullptr;
    if constexpr (Q8) {
        __shared__ float prepared[512];
        u8* dst = plane + head * (headDim / WARP) * 34;
        q8_store(in, dst, key, prepared, gain, turn, headDim, 0, pos, lead, nullptr, nullptr, eps, partial);
    } else {
        head_vector(in, reinterpret_cast<__half*>(plane) + head * headDim, gain, turn, headDim, 0, pos, lead,
                    nullptr, nullptr, eps, partial);
    }
}

#define STORE_PAGED_ROWS(NAME, Q8) \
    extern "C" __global__ void NAME(const float* k, const float* v, const WritablePagePlace* rows, size_t kOffset, size_t vOffset, \
            const float* gainK, const float* gainV, const double* invFreq, int kvHeads, int headDim, int lead, float eps) { \
        store_paged_head<Q8>(k, v, rows, kOffset, vOffset, gainK, gainV, invFreq, kvHeads, headDim, lead, eps); \
    }

STORE_PAGED_ROWS(store_kv_paged_rows, false)
STORE_PAGED_ROWS(store_kv_paged_rows_q8, true)
