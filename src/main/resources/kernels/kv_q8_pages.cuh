// A sequence's 8-bit rows through its page table, and how a paged read splits its positions;
// shared by the paged reads of kv_q8_paged.cu and kv_q8_heads.cu. After paged_rows.cuh and
// kv_q8_online.cuh.

// The rows of the pages whose addresses a block has at hand in its shared memory, `hand`,
// from page `held` of the sequence on. Position j of the sequence's visible rows is
// position first + j of the sequence.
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

    // For a reader that takes a chunk of rows at a time (kv_q8_heads.cu). There a row's
    // address read from the table when the row is asked for has the loads of a chunk's rows
    // wait for the load of an address, chunk after chunk, and a reader that is bound by what
    // it reads takes a third longer for it (research/experiments/engines/kv_q8_pages.cu:
    // 191.9 against 136.8 microseconds a layer at 16,384 positions, RTX A4000). So a block
    // keeps AT_HAND addresses in its shared memory, `hand`, and takes the next ones every
    // STEP pages: the pages from the block's first one on are cut into runs of STEP, and
    // `hand` holds a run and the two pages behind it, which a chunk that begins in the run
    // can reach.
    static constexpr unsigned AT_HAND = 32, STEP = AT_HAND - 2;

    // Where the n positions from j0 on are (n at most 2 * KV_PAGE_ROWS: in three pages at the
    // most), for a block that reads the positions from `from` on, n at a time and in their
    // order, every thread of it calling this for each chunk: the call that begins a run of
    // pages fills `hand`, and has a barrier in it. `count` is the sequence's visible
    // positions: no page behind the last of them is asked for, as the table ends with it.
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

// The launch fits the longest slot. Each query partitions its own visible keys exactly
// as a single Q8 call would, including when its window begins in the middle of a page:
// into the launch's slices where it has as many chunks of the reading kernel's `chunk`
// positions, and on the way there into the largest power of two that it has chunks
// (`Kernels.q8Slices`: a sequence that grows token by token then changes the shape of its
// launch a few times and not at every chunk, and a launch that keeps its shape is one the
// device can be given ahead).
__device__ __forceinline__ unsigned q8_visible(const PagedRowPlace& place, unsigned window) {
    return min((unsigned)place.pos + 1, window);
}

__device__ __forceinline__ unsigned q8_slices(unsigned count, unsigned chunk, unsigned maxSlices) {
    const unsigned chunks = 1u + (count - 1) / chunk;
    return chunks >= maxSlices ? maxSlices : 1u << (31 - __clz((int)chunks));
}
