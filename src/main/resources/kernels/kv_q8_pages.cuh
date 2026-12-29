// A sequence's 8-bit rows through its page table, and how a paged read splits its positions;
// shared by the paged reads of kv_q8_paged.cu and kv_q8_heads.cu. After paged_rows.cuh and
// kv_q8_online.cuh.

// The block caches page addresses in shared memory (`hand`), starting at page `held`.
// Visible row j corresponds to position first + j in the sequence.
struct Q8NearPages {
    const u8* const* hand;
    size_t kOffset, vOffset;
    unsigned first, held;

    __device__ __forceinline__ Q8Planes row(unsigned j, size_t stride) const {
        const unsigned pos = first + j;
        const u8* row = hand[pos / KV_PAGE_ROWS - held] + (pos % KV_PAGE_ROWS) * stride;
        return {row + kOffset, row + vOffset};
    }
};

struct Q8Pages {
    const u8* const* pages;
    size_t kOffset, vOffset;
    unsigned first;

    __device__ __forceinline__ Q8Planes row(unsigned j, size_t stride) const {
        const unsigned pos = first + j;
        const u8* row = pages[pos / KV_PAGE_ROWS] + (pos % KV_PAGE_ROWS) * stride;
        return {row + kOffset, row + vOffset};
    }

    // kv_q8_heads.cu reads rows in chunks. Looking up each page on demand makes
    // each chunk wait for the address before loading data. For this bandwidth-bound
    // kernel that adds about 40% to the runtime (191.9 vs 136.8 microseconds per
    // layer at 16,384 positions on an RTX A4000, research/experiments/engines/kv_q8_pages.cu).
    // Cache AT_HAND page addresses in shared memory (`hand`). Starting at the block's
    // first page, refresh the cache every STEP pages. Include the next two pages too,
    // since a chunk starting in the last page of a group can reach both.
    static constexpr unsigned AT_HAND = 32, STEP = AT_HAND - 2;

    // All threads call near for each chunk of n positions in order, starting at `from`.
    // The chunk at j0 spans at most three pages (n <= 2 * KV_PAGE_ROWS). The first
    // chunk of each group fills `hand` and synchronizes the block. Limit lookups to
    // the last page of the `count` visible positions because the table ends there.
    __device__ __forceinline__ Q8NearPages near(unsigned j0, unsigned from, unsigned n, unsigned count, const u8** hand) const {
        const unsigned page0 = (first + from) / KV_PAGE_ROWS, last = (first + count - 1) / KV_PAGE_ROWS;
        const unsigned page = (first + j0) / KV_PAGE_ROWS, run = (page - page0) / STEP, held = page0 + run * STEP;
        if (j0 == from || run != ((first + j0 - n) / KV_PAGE_ROWS - page0) / STEP) {
            for (unsigned i = threadIdx.x; i < AT_HAND; i += blockDim.x) hand[i] = pages[min(held + i, last)];
            __syncthreads();
        }
        return {hand, kOffset, vOffset, first, held};
    }
};

// Size the launch for the longest sequence. Split each query's visible keys as in
// a single Q8 call, even if the window starts mid-page. Use all launch slices if
// there are enough chunks of size `chunk`. Otherwise use the largest power of two
// no greater than the chunk count (`Kernels.q8Slices`). The launch shape then
// changes only occasionally as tokens arrive, so launches can be queued in advance.
__device__ __forceinline__ unsigned q8_visible(const PagedRowPlace& place, unsigned window) {
    return min((unsigned)place.pos + 1, window);
}

__device__ __forceinline__ unsigned q8_slices(unsigned count, unsigned chunk, unsigned maxSlices) {
    const unsigned chunks = 1u + (count - 1) / chunk;
    return chunks >= maxSlices ? maxSlices : 1u << (31 - __clz((int)chunks));
}
