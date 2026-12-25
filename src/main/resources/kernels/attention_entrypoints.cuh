// WORDS of shared memory: two chunks of keys and values, or two pieces of a chunk.
//
// The second entry point is for rows that each belong to a sequence of its own (`RowPlace`):
// a group of blocks has one row, which it finds at its sequence's position in that
// sequence's cache; `layer` is where the layer begins in every cache.
//
// With PAGED_ROWS defined the file is the module of the same kernels over pages, which is
// compiled when a paged cache is first read: `pages` is a sequence's table, `kOffset` and
// `vOffset` where the layer's keys and values begin in every page, and the rows of several
// sequences find their table and position in a `PagedRowPlace`.
// ATTEND_ONE makes the first entry point only, for a kernel that no batch of several sequences uses.
#ifndef PAGED_ROWS
#define ATTEND_ONE(KERNEL, D, WORDS)                                                                    \
    extern "C" __global__ void KERNEL##_d##D(const float* q, const __half* keys, const __half* values, float* out, int n, \
                                             int pos0, int heads, int kvHeads, int width, float scale, int window, int end, \
                                             int share, int slices, float* partial, int* counters, const float* sinks, \
                                             unsigned first, unsigned capacity) {                  \
        __shared__ uint4 kv[(WORDS) / 4];                                                         \
        KERNEL<D, LinearRows>(q, LinearRows{keys, values, width, {first, capacity}}, out, n, pos0, heads, kvHeads, scale, window, end, share, slices, \
                              partial, counters, false, kv, sinks);                                      \
    }
#define ATTEND(KERNEL, D, WORDS)                                                                  \
    ATTEND_ONE(KERNEL, D, WORDS)                                                                  \
    extern "C" __global__ void KERNEL##_rows_d##D(const float* q, const RowPlace* rows, size_t layer, float* out, int heads, \
                                                  int kvHeads, int width, float scale, int window, int share, int slices, \
                                                  float* partial, int* counters, const float* sinks) {                \
        __shared__ uint4 kv[(WORDS) / 4];                                                         \
        const int row = blockIdx.x / slices;                                                      \
        const RowPlace place = rows[row];                                                         \
        const LinearRows cached{reinterpret_cast<const __half*>(reinterpret_cast<const char*>(place.k) + layer), \
                                reinterpret_cast<const __half*>(reinterpret_cast<const char*>(place.v) + layer), width, {0, 0}}; \
        KERNEL<D, LinearRows>(q, cached, out, row + 1, (int)place.pos - row, heads, kvHeads, scale, window, 0, share, slices, \
                              partial, counters, true, kv, sinks);                                       \
    }
#else
#define ATTEND_ONE(KERNEL, D, WORDS)                                                                    \
    extern "C" __global__ void KERNEL##_paged_d##D(const float* q, const u8* const* pages, size_t kOffset, size_t vOffset, \
                                                   float* out, int n, int pos0, int heads, int kvHeads, int width, float scale, \
                                                   int window, int end, int share, int slices, float* partial, int* counters, const float* sinks) { \
        __shared__ uint4 kv[(WORDS) / 4];                                                         \
        KERNEL<D, PagedRows>(q, PagedRows{pages, kOffset, vOffset, width}, out, n, pos0, heads, kvHeads, scale, window, end, share, \
                             slices, partial, counters, false, kv, sinks);                               \
    }
#define ATTEND(KERNEL, D, WORDS)                                                                  \
    ATTEND_ONE(KERNEL, D, WORDS)                                                                  \
    extern "C" __global__ void KERNEL##_paged_rows_d##D(const float* q, const PagedRowPlace* slots, size_t kOffset, size_t vOffset, \
                                                        float* out, int heads, int kvHeads, int width, float scale, int window, \
                                                        int share, int slices, float* partial, int* counters, const float* sinks) { \
        __shared__ uint4 kv[(WORDS) / 4];                                                         \
        const int row = blockIdx.x / slices;                                                      \
        const PagedRowPlace slot = slots[row];                                                    \
        KERNEL<D, PagedRows>(q, PagedRows{slot.pages, kOffset, vOffset, width}, out, row + 1, (int)slot.pos - row, heads, kvHeads, \
                             scale, window, 0, share, slices, partial, counters, true, kv, sinks);       \
    }
#endif
#define ATTEND_BATCH(D) ATTEND(attend_batch, D, 2 * 2 * CHUNK * BatchLayout<D>::words)
#define ATTEND_BATCH_WIDE(D) ATTEND_ONE(attend_batch_wide, D, 2 * CHUNK * BatchLayout<D>::words)
#define ATTEND_WIDE(D) ATTEND(attend_wide, D, 2 * CHUNK * ((D < 256 ? D : 256) / 2 + 4))
#ifdef ENCODER_BATCH
// All heads and all sentences with the same query tile count in one grid.
// The packed base and both mask edges belong to the sentence for this block.
#define ENCODER(D)                                                                                 \
    extern "C" __global__ void encoder_attention_d##D(const float* q, const float* k, const float* v, \
            float* out, const int* bounds, const int* order, int rows, int heads, float scale, int blocks) { \
        __shared__ uint4 kv[CHUNK * BatchLayout<D>::words];                                       \
        const int text = bounds ? order[blockIdx.x / blocks] : 0;                                  \
        const int n = bounds ? bounds[text + 1] - bounds[text] : rows;                             \
        const int stride = heads * D;                                                              \
        const size_t at = bounds ? (size_t)bounds[text] * stride : 0;                              \
        attend_batch<D>(q + at, EncoderRows{k + at, v + at, stride}, out + at, n, 0, heads, heads, \
            scale, n, n, 1, 1, nullptr, nullptr, false, kv, nullptr, blockIdx.x % blocks);         \
    }
ENCODER(32)
ENCODER(64)
ENCODER(72)
ENCODER(80)
ENCODER(96)
ENCODER(128)
#else
ATTEND_BATCH(64)
ATTEND_BATCH(72)
ATTEND_BATCH(80)
ATTEND_BATCH(96)
ATTEND_BATCH(128)
ATTEND_BATCH_WIDE(256)
ATTEND_WIDE(256)
ATTEND_WIDE(512)
#endif
