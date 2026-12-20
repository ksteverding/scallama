// A page's rows for one layer and plane are contiguous. Copy whole words where both
// addresses permit it, including across row boundaries in packed Q8. Only the end
// of the selected span can have a partial word.
template<typename Word>
__device__ __forceinline__ void copy_kv_page(const u8* src, u8* dst, size_t bytes) {
    const size_t lane = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t words = bytes / sizeof(Word);
    for (size_t i = lane; i < words; i += (size_t)gridDim.x * blockDim.x)
        reinterpret_cast<Word*>(dst)[i] = reinterpret_cast<const Word*>(src)[i];
    if (lane < bytes % sizeof(Word)) {
        const size_t i = words * sizeof(Word) + lane;
        dst[i] = src[i];
    }
}

extern "C" __global__ void gather_kv_pages(const u8* const* pages, u8* dst,
        unsigned pageRows, unsigned firstInPage, unsigned rows, size_t rowBytes, size_t planeOffset) {
    const size_t end = (size_t)firstInPage + rows;
    for (unsigned p = blockIdx.y; (size_t)p * pageRows < end; p += gridDim.y) {
        const size_t base = (size_t)p * pageRows;
        const unsigned skip = p == 0 ? firstInPage : 0;
        const size_t stop = base + pageRows < end ? base + pageRows : end;
        const size_t bytes = (stop - base - skip) * rowBytes;
        const u8* src = pages[p] + planeOffset + skip * rowBytes;
        u8* out = dst + (base + skip - firstInPage) * rowBytes;
        const size_t alignment = (size_t)src | (size_t)out;
        if ((alignment & 15) == 0)     copy_kv_page<uint4>(src, out, bytes);
        else if ((alignment & 7) == 0) copy_kv_page<uint2>(src, out, bytes);
        else if ((alignment & 3) == 0) copy_kv_page<unsigned>(src, out, bytes);
        else if ((alignment & 1) == 0) copy_kv_page<unsigned short>(src, out, bytes);
        else                           copy_kv_page<u8>(src, out, bytes);
    }
}

#include "head_vector.cuh"
#include "paged_rows.cuh"
#include "kv_q8_pack.cuh"
#include "prepare_paged.cuh"
