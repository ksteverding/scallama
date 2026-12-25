// Attention of a batch of rows on the tensor cores, in one kernel.
//
//   out[n][heads x D]: row t of head h is the sum over the positions j it sees of p_j V_j,
//   with p the softmax over those positions of scale * Q_t . K_j (soft-capped where the
//   model has a cap: CAPPED in common.cu)
//
// Row t of a span beginning at pos0 sees positions lo(t) .. len(t) - 1. Its lookback
// determines lo(t) and attention_until in common.cu gives the exclusive right edge.
//
// As two batched products with a softmax between them, the scores of 1,024 rows on 3,072
// positions are a quarter of a gigabyte that is written once and read three times, and that
// is what attention then costs. Here the scores of a chunk of positions never leave the
// registers: a warp multiplies its queries with the chunk's keys, turns the scores into
// weights against the largest score so far (the sums of the chunks before are scaled down
// when a larger one comes), and multiplies the weights with the chunk's values. What comes
// out of the first product in the layout of the instruction's result is, pair by pair of
// tiles, the layout of the first operand of the second.
//
// A block has the rows of 16 TQ query positions for `share` query heads of one key head (all
// of them, where a block can have that many warps), so that keys and values are read once
// for all of them; a warp has 16 positions of one head.
// Its queries stay in registers for the whole kernel, as float16 and already scaled. Keys
// and values go through shared memory, a chunk at a time, in rows that are four words longer
// than a multiple of the banks, as in tensor.cu. Shared memory has room for two chunks: the
// next one is sent for (`cp.async`, from compute capability 8.0 on) before the block works
// on the one that has arrived, which took a quarter off the kernel's time.
//
//   grid = (ceil(n / (16 TQ)), heads / share), block = 32 * share * TQ threads
//
// Heads of 256 and 512 have a kernel of their own, further down.

#define CHUNK 32
constexpr float NONE = -3.402823466e+38f;

// D (16 x 8, float32) += A (16 x 16, float16, by rows) * B (16 x 8, float16, by columns), for
// one warp. Lane l with g = l / 4, t = l % 4 holds
//   a[0]: A[g][2t, 2t+1]      a[1]: A[g+8][2t, 2t+1]      a[2], a[3]: the same of columns 8 ..
//   b[0]: B[2t, 2t+1][g]      b[1]: B[2t+8, 2t+9][g]
//   d[0]: D[g][2t]   d[1]: D[g][2t+1]   d[2]: D[g+8][2t]   d[3]: D[g+8][2t+1]
__device__ __forceinline__ void mma_f16(float* d, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Four matrices of 8 rows by 8 float16 from shared memory, lane i saying where row i % 8 of
// matrix i / 8 is. Register k of lane l gets, of matrix k, the pair [g][2t, 2t+1] ...
__device__ __forceinline__ void load_rows(unsigned* r, const unsigned* row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "l"(row));
}
__device__ __forceinline__ void load_rows_x2(unsigned* r, const unsigned* row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "l"(row));
}
// ... or the pair [2t, 2t+1][g]: the matrix turned over.
__device__ __forceinline__ void load_columns(unsigned* r, const unsigned* row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "l"(row));
}

__device__ __forceinline__ unsigned halves(float a, float b) {
    return (unsigned)__half_as_ushort(__float2half(a)) | ((unsigned)__half_as_ushort(__float2half(b)) << 16);
}
__device__ __forceinline__ unsigned saturated_halves(float a, float b) {
    return (unsigned)__half_as_ushort(saturated(a)) | ((unsigned)__half_as_ushort(saturated(b)) << 16);
}

// The largest of `v` among the four lanes that hold sums of one row, and their sum.
__device__ __forceinline__ float row_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float row_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// Where a batch has few rows the blocks are few, and each would walk all the positions its
// rows see while most of the device stood still. So the positions are cut into `slices`,
// and a row's tiles have a block for each: grid.x = groups of rows * slices. A slice is
// whole chunks. The positions the block goes through are those of its slice between where
// its first row begins to see and where its last one stops. Padding the final chunk
// and stepping past it can take a position beyond INT_MAX.
#define SLICE_OF_POSITIONS                                                                       \
    const unsigned lowest = max(0, pos0 + first + 1 - window), highest = attention_until(pos0 + last + 1, window, end); \
    const unsigned stretch = ((highest - lowest + slices - 1) / slices + CHUNK - 1) / CHUNK * CHUNK; \
    const unsigned from = lowest + slice * stretch, until = min(highest, from + stretch);

// The blocks of the slices write what they summed to `partial`, (D + 2) floats for a row of
// a head and a slice: the sums, the largest score they were weighed against, the sum of the
// weights. The block that finishes last puts them together: every block counts itself in
// when its sums are written (and visible: the fence), and the one that counts last goes on.
// It leaves the counter at zero for the next launch. No second kernel, as the kernel for a
// few rows has (`attention_merge`): on a short context a launch is what attention costs.
#define LAST_OF_SLICES                                                                           \
    __threadfence();                                                                             \
    __syncthreads();                                                                             \
    int* last_one = reinterpret_cast<int*>(kv);                                                  \
    int* counter = counters + group * gridDim.y + blockIdx.y;                                    \
    if (tid == 0) {                                                                              \
        int prev;                                                                                \
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(prev) : "l"(counter) : "memory"); \
        *last_one = prev + 1 == slices;                                                          \
    }                                                                                            \
    __syncthreads();                                                                             \
    if (!*last_one) return;                                                                      \
    if (tid == 0) *counter = 0;

// In a narrow tile a lane holds two adjacent components of a row. In a wide
// tile those components are eight apart, in alternating accumulator registers.
template <int D, bool Wide>
__device__ __forceinline__ void finish_attention_row(float o[][4], int i, int component, float most, float total,
        const float* partial, int slices, size_t rowHead, float* out, const float* sinks, int head) {
    constexpr int tile = Wide ? 16 : 8, gap = Wide ? 8 : 1;
    const int a = Wide ? i : 2 * i, b = a + (Wide ? 2 : 1);
    if (slices > 1) {
        const float* of = partial + rowHead * slices * (D + 2);
        most = NONE;
        for (int p = 0; p < slices; p++) most = fmaxf(most, __ldcg(of + p * (D + 2) + D));
        total = 0.0f;
        for (int dt = 0; dt < D / tile; dt++) o[dt][a] = o[dt][b] = 0.0f;
        for (int p = 0; p < slices; p++) {
            const float* slice = of + p * (D + 2);
            const float sm = __ldcg(slice + D);
            const float st = __ldcg(slice + D + 1);
            const float w = st > 0.0f ? (sm == most ? 1.0f : expf(sm - most)) : 0.0f;
            total += w * st;
            for (int dt = 0; dt < D / tile; dt++) {
                o[dt][a] += w * __ldcg(slice + tile * dt + component);
                o[dt][b] += w * __ldcg(slice + tile * dt + component + gap);
            }
        }
    }
    const float inv = total > 0.0f ? sink_div(1.0f, total, most, sinks, head) : 0.0f;
    float* to = out + rowHead * D + component;
    for (int dt = 0; dt < D / tile; dt++) {
        to[tile * dt] = o[dt][a] * inv;
        to[tile * dt + gap] = o[dt][b] * inv;
    }
}

// Where a cached row is: the kernels below are written once for both layouts of a cache, and
// differ in nothing but the address a row's 16 bytes are fetched from. `LinearRows` is a
// cache in one piece. `PagedRows` is a sequence's table of pages of KV_PAGE_ROWS positions
// (`CudaKvPages`): the table's entry is read once for each 16 bytes, from the first-level
// cache, and a chunk of positions lies in at most two pages. Read by page, the same loads
// take the same time (research/paged-attention.md), and since the sums keep their order the
// result is the same to the bit.
struct LinearRows {
    const __half* keys;
    const __half* values;
    int width;
    CacheView view;
    __device__ __forceinline__ const __half* key(int j) const { return keys + (size_t)view.slot(j) * width; }
    __device__ __forceinline__ const __half* value(int j) const { return values + (size_t)view.slot(j) * width; }
};
#include "paged_rows.cuh"
struct PagedRows {
    const u8* const* pages;
    size_t kOffset, vOffset; // of the layer's keys and values in every page
    int width;
    __device__ __forceinline__ const __half* at(int j, size_t plane) const {
        const u8* page = reinterpret_cast<const u8*>(__ldg(reinterpret_cast<const unsigned long long*>(pages) + (unsigned)j / KV_PAGE_ROWS));
        return reinterpret_cast<const __half*>(page + plane) + (size_t)((unsigned)j % KV_PAGE_ROWS) * width;
    }
    __device__ __forceinline__ const __half* key(int j) const { return at(j, kOffset); }
    __device__ __forceinline__ const __half* value(int j) const { return at(j, vOffset); }
};

// Eight KV components occupy sixteen bytes in the shared tile. Decoder caches
// already hold halves. The encoder takes float projections straight from GEMM.
__device__ __forceinline__ void fetch_eight(uint4* dst, const __half* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src));
}
#ifdef ENCODER_BATCH
struct EncoderRows {
    const float* keys;
    const float* values;
    int width;
    __device__ __forceinline__ const float* key(int j) const { return keys + (size_t)j * width; }
    __device__ __forceinline__ const float* value(int j) const { return values + (size_t)j * width; }
};
__device__ __forceinline__ void fetch_eight(uint4* dst, const float* src) {
    const float4 a = *reinterpret_cast<const float4*>(src), b = *reinterpret_cast<const float4*>(src + 4);
    *dst = make_uint4(saturated_halves(a.x, a.y), saturated_halves(a.z, a.w), saturated_halves(b.x, b.y), saturated_halves(b.z, b.w));
}
#endif

// Round up to complete 16-component tensor products, then add
// four words so adjacent rows start on different banks.
template <int D> struct BatchLayout {
    static_assert(D % 8 == 0, "a load reads eight adjacent components");
    static constexpr int tiles = (D + 15) / 16;
    static constexpr int words = tiles * 8 + 4;
};

// `kv` holds two stages, each with CHUNK rows of keys and CHUNK rows of values.
template <int D, typename Rows>
__device__ __forceinline__ void attend_batch(const float* __restrict__ q, const Rows cached, float* __restrict__ out, int n, int pos0,
                                             int heads, int kvHeads, float scale, int window, int end, int share, int slices,
                                             float* __restrict__ partial, int* __restrict__ counters, bool alone, uint4* __restrict__ kv, const float* sinks, int sentenceGroup = -1) {
    // A head of 72 ends halfway through a tile. Pad Q, K and V with
    // zeros on chip. The cache, partial sums and output keep stride D.
    constexpr int DS = BatchLayout<D>::tiles, DT = 2 * DS, PIECES = DT, RW = BatchLayout<D>::words;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int tq = (blockDim.x / 32) / share;
    const int head = blockIdx.y * share + warp % share, kvHead = head / (heads / kvHeads);
    const int group = sentenceGroup < 0 ? blockIdx.x / slices : sentenceGroup;
    const int slice = blockIdx.x % slices, rows = alone ? 1 : tq * 16;
    const int first = group * rows, last = min(n, first + rows) - 1; // the block's rows
    const int row[2] = {first + (warp / share) * 16 + g, first + (warp / share) * 16 + g + 8};
    unsigned len[2] = {}, lo[2] = {};
    for (int i = 0; i < 2; i++)
        if (row[i] < n) {
            const int here = pos0 + row[i] + 1;
            len[i] = attention_until(here, window, end);
            lo[i] = max(0, here - window);
        }
    SLICE_OF_POSITIONS

    unsigned qa[DS][4];
    for (int s = 0; s < DS; s++)
        for (int i = 0; i < 4; i++) {
            const int r = row[i & 1], c = 16 * s + 8 * (i >> 1) + 2 * t;
            const float2 v = r < n && c < D ? *reinterpret_cast<const float2*>(q + ((size_t)r * heads + head) * D + c) : make_float2(0.0f, 0.0f);
            qa[s][i] = saturated_halves(v.x * scale, v.y * scale);
        }

    float o[DT][4];
    for (int dt = 0; dt < DT; dt++)
        for (int i = 0; i < 4; i++) o[dt][i] = 0.0f;
    float most[2] = {NONE, NONE}, sum[2] = {0.0f, 0.0f};
    const unsigned* kvw = reinterpret_cast<const unsigned*>(kv);
    const uint4 nothing = make_uint4(0, 0, 0, 0);
    constexpr int STAGE = 2 * CHUNK * (RW / 4);
    int stage = 0;
    // Each thread fills 16 shared bytes. Decoder cache entries copy asynchronously.
    // Encoder projections narrow from float in registers. Unused positions read as zero.
    #define FETCH(J0, STAGE_)                                                                    \
        {                                                                                        \
            for (int p = tid; p < 2 * CHUNK * PIECES; p += blockDim.x) {                         \
                const int r = p / PIECES, piece = p % PIECES;                                    \
                const unsigned j = (J0) + (r & (CHUNK - 1));                                     \
                uint4* dst = kv + (STAGE_) * STAGE + r * (RW / 4) + piece;                       \
                if (j < until && piece < D / 8) {                                                 \
                    const auto* src = (r < CHUNK ? cached.key(j) : cached.value(j)) + kvHead * D + 8 * piece; \
                    fetch_eight(dst, src);                                                         \
                } else *dst = nothing;                                                           \
            }                                                                                    \
            asm volatile("cp.async.commit_group;");                                              \
        }
    if (from < until) FETCH(from, 0)

    for (unsigned j0 = from; j0 < until; j0 += CHUNK) {
        // The chunk's keys and values are on their way since the chunk before; the next
        // chunk's are sent for now, into the other half of shared memory.
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        kvw = reinterpret_cast<const unsigned*>(kv + stage * STAGE);
        stage ^= 1;
        if (j0 + CHUNK < until) FETCH(j0 + CHUNK, stage)

        // Scores: the warp's 16 rows by the chunk's keys, eight keys a tile.
        float s[CHUNK / 8][4];
        for (int kt = 0; kt < CHUNK / 8; kt++)
            for (int i = 0; i < 4; i++) s[kt][i] = 0.0f;
        for (int ds = 0; ds + 1 < DS; ds += 2)
            for (int kt = 0; kt < CHUNK / 8; kt++) {
                unsigned b[4];
                load_rows(b, kvw + (8 * kt + (lane & 7)) * RW + 8 * ds + 4 * (lane >> 3));
                mma_f16(s[kt], qa[ds], b);
                mma_f16(s[kt], qa[ds + 1], b + 2);
            }
        if constexpr (DS % 2 == 1) {
            constexpr int ds = DS - 1;
            for (int kt = 0; kt < CHUNK / 8; kt++) {
                unsigned b[2];
                load_rows_x2(b, kvw + (8 * kt + (lane & 7)) * RW + 8 * ds + 4 * ((lane >> 3) & 1));
                mma_f16(s[kt], qa[ds], b);
            }
        }

        // Weights against the largest score so far; what was summed before is scaled to it.
        float larger[2] = {most[0], most[1]};
        bool seen[CHUNK / 8][4];
        for (int kt = 0; kt < CHUNK / 8; kt++)
            for (int i = 0; i < 4; i++) {
                const unsigned j = j0 + 8 * kt + 2 * t + (i & 1);
                seen[kt][i] = j >= lo[i >> 1] && j < len[i >> 1];
                s[kt][i] = CAPPED(s[kt][i]);
                if (seen[kt][i]) larger[i >> 1] = fmaxf(larger[i >> 1], s[kt][i]);
            }
        float down[2];
        for (int i = 0; i < 2; i++) {
            larger[i] = row_max(larger[i]);
            down[i] = most[i] == larger[i] ? 1.0f : expf(most[i] - larger[i]);
            most[i] = larger[i];
            sum[i] *= down[i];
        }
        for (int dt = 0; dt < DT; dt++)
            for (int i = 0; i < 4; i++) o[dt][i] *= down[i >> 1];
        unsigned pa[CHUNK / 16][4];
        for (int kt = 0; kt < CHUNK / 8; kt++) {
            float p[4];
            for (int i = 0; i < 4; i++) {
                p[i] = seen[kt][i] ? expf(s[kt][i] - most[i >> 1]) : 0.0f;
                sum[i >> 1] += p[i];
            }
            pa[kt / 2][2 * (kt & 1)] = halves(p[0], p[1]);
            pa[kt / 2][2 * (kt & 1) + 1] = halves(p[2], p[3]);
        }

        // The weights times the chunk's values, 16 positions a step and 8 components a tile.
        for (int ks = 0; ks < CHUNK / 16; ks++)
            for (int dt = 0; dt < DT; dt += 2) {
                unsigned b[4];
                load_columns(b, kvw + (CHUNK + 16 * ks + (lane & 7) + 8 * ((lane >> 3) & 1)) * RW + 4 * (dt + (lane >> 4)));
                mma_f16(o[dt], pa[ks], b);
                mma_f16(o[dt + 1], pa[ks], b + 2);
            }
    }

    float total[2] = {row_sum(sum[0]), row_sum(sum[1])};
    if (slices > 1) {
        // The slice's sums as they are, with its largest score and the sum of its weights.
        for (int i = 0; i < 2; i++)
            if (row[i] < n) {
                float* to = partial + (((size_t)row[i] * heads + head) * slices + slice) * (D + 2);
                for (int dt = 0; dt < D / 8; dt++) *reinterpret_cast<float2*>(to + 8 * dt + 2 * t) = make_float2(o[dt][2 * i], o[dt][2 * i + 1]);
                if (t == 0) *reinterpret_cast<float2*>(to + D) = make_float2(most[i], total[i]);
            }
        LAST_OF_SLICES
    }
    #pragma unroll
    for (int i = 0; i < 2; i++)
        if (row[i] < n)
            finish_attention_row<D, false>(o, i, 2 * t, most[i], total[i], partial, slices,
                                           (size_t)row[i] * heads + head, out, sinks, head);
}

// ---- Wide heads ----
//
// The sums of 16 rows of a head of 256 are more than the registers of a thread hold beside
// its queries. So here a warp has 8 positions of one head, and the instruction is turned
// over: keys and values are its first operand (16 positions by 16 components, from shared
// memory), queries and weights its second (8 rows, in registers), and the weights that come
// out of the first product are turned over in the registers (`movmatrix`) to go into the
// second. That is a load from shared memory for every instruction where the kernel above
// has one for two (on heads of 128 it is a seventh slower than that one), and half the
// registers for a component of a head: 166 for a head of 256, all 255 for one of 512.
//
// Keys and values arrive a piece at a time, the keys of a chunk and then its values, of up
// to 256 components each: shared memory has room for two pieces, and the next is sent for
// before the block works on the one that has arrived.
//
//   grid = (ceil(n / (8 TQ)), heads / share), block = 32 * share * TQ threads

__device__ __forceinline__ unsigned turned_over(unsigned m) {
    unsigned r;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(m));
    return r;
}

// The largest of `v` among the eight lanes that hold sums of one row here, and their sum.
__device__ __forceinline__ float column_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
}
__device__ __forceinline__ float column_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    return v + __shfl_xor_sync(0xffffffffu, v, 16);
}

template <int D, typename Rows>
__device__ __forceinline__ void attend_wide(const float* __restrict__ q, const Rows cached, float* __restrict__ out, int n, int pos0,
                                            int heads, int kvHeads, float scale, int window, int end, int share, int slices,
                                            float* __restrict__ partial, int* __restrict__ counters, bool alone, uint4* __restrict__ kv, const float* sinks) {
    constexpr int PW = D < 256 ? D : 256, PARTS = D / PW; // components of a piece; pieces of a chunk's keys
    constexpr int RW = PW / 2 + 4, DS = D / 16, PS = PW / 16, KT = CHUNK / 16;
    constexpr int STAGE = CHUNK * (RW / 4);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int tq = (blockDim.x / 32) / share;
    const int head = blockIdx.y * share + warp % share, kvHead = head / (heads / kvHeads);
    const int group = blockIdx.x / slices, slice = blockIdx.x % slices, rows = alone ? 1 : tq * 8;
    const int first = group * rows, last = min(n, first + rows) - 1; // the block's rows
    const int row0 = first + (warp / share) * 8;
    const int row[2] = {row0 + 2 * t, row0 + 2 * t + 1};                     // the rows this lane has sums of
    unsigned len[2] = {}, lo[2] = {};
    for (int i = 0; i < 2; i++)
        if (row[i] < n) {
            const int here = pos0 + row[i] + 1;
            len[i] = attention_until(here, window, end);
            lo[i] = max(0, here - window);
        }
    SLICE_OF_POSITIONS

    // The queries as a second operand: lane (g, t) has of row g the components 2t, 2t + 1 of
    // every eight.
    unsigned qb[DS][2];
    #pragma unroll
    for (int s = 0; s < DS; s++)
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            const int r = row0 + g;
            const float2 v = r < n ? *reinterpret_cast<const float2*>(q + ((size_t)r * heads + head) * D + 16 * s + 8 * i + 2 * t) : make_float2(0.0f, 0.0f);
            qb[s][i] = saturated_halves(v.x * scale, v.y * scale);
        }

    float o[DS][4];
    #pragma unroll
    for (int dt = 0; dt < DS; dt++)
        #pragma unroll
        for (int i = 0; i < 4; i++) o[dt][i] = 0.0f;
    float most[2] = {NONE, NONE}, sum[2] = {0.0f, 0.0f};
    const uint4 nothing = make_uint4(0, 0, 0, 0);
    int stage = 0;
    // Piece PIECE of the chunk at J0: its keys' parts first, then its values'.
    #define FETCH_PIECE(J0, PIECE, STAGE_)                                                       \
        {                                                                                        \
            /* (Named here: within the loop `piece` is the loop's own.) */                       \
            const bool ofKeys = (PIECE) < PARTS;                                                 \
            const int within = kvHead * D + ((PIECE) % PARTS) * PW;                              \
            for (int p = tid; p < CHUNK * (PW / 8); p += blockDim.x) {                           \
                const int r = p / (PW / 8), piece = p % (PW / 8);                                \
                const unsigned j = (J0) + r;                                                     \
                uint4* dst = kv + (STAGE_) * STAGE + r * (RW / 4) + piece;                       \
                if (j < until) {                                                                 \
                    const __half* src = (ofKeys ? cached.key(j) : cached.value(j)) + within + 8 * piece; \
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src)); \
                } else *dst = nothing;                                                           \
            }                                                                                    \
            asm volatile("cp.async.commit_group;");                                              \
        }
    if (from < until) FETCH_PIECE(from, 0, 0)

    for (unsigned j0 = from; j0 < until; j0 += CHUNK) {
        float s[KT][4];
        #pragma unroll
        for (int kt = 0; kt < KT; kt++)
            #pragma unroll
            for (int i = 0; i < 4; i++) s[kt][i] = 0.0f;
        unsigned pb[KT][2];
        #pragma unroll
        for (int piece = 0; piece < 2 * PARTS; piece++) {
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            const unsigned* now = reinterpret_cast<const unsigned*>(kv + stage * STAGE);
            stage ^= 1;
            if (piece + 1 < 2 * PARTS) FETCH_PIECE(j0, piece + 1, stage)
            else if (j0 + CHUNK < until) FETCH_PIECE(j0 + CHUNK, 0, stage)

            if (piece < PARTS) {
                // Scores: the chunk's keys, 16 a tile, by the warp's 8 rows.
                #pragma unroll
                for (int ps = 0; ps < PS; ps++)
                    #pragma unroll
                    for (int kt = 0; kt < KT; kt++) {
                        unsigned a[4];
                        load_rows(a, now + (16 * kt + (lane & 7) + 8 * ((lane >> 3) & 1)) * RW + 8 * ps + 4 * (lane >> 4));
                        mma_f16(s[kt], a, qb[piece * PS + ps]);
                    }
                if (piece == PARTS - 1) {
                    // Weights against the largest score so far, as in the kernel above.
                    float larger[2] = {most[0], most[1]};
                    bool seen[KT][4];
                    #pragma unroll
                    for (int kt = 0; kt < KT; kt++)
                        #pragma unroll
                        for (int i = 0; i < 4; i++) {
                            const unsigned j = j0 + 16 * kt + g + 8 * (i >> 1);
                            seen[kt][i] = j >= lo[i & 1] && j < len[i & 1];
                            s[kt][i] = CAPPED(s[kt][i]);
                            if (seen[kt][i]) larger[i & 1] = fmaxf(larger[i & 1], s[kt][i]);
                        }
                    float down[2];
                    #pragma unroll
                    for (int i = 0; i < 2; i++) {
                        larger[i] = column_max(larger[i]);
                        down[i] = most[i] == larger[i] ? 1.0f : expf(most[i] - larger[i]);
                        most[i] = larger[i];
                        sum[i] *= down[i];
                    }
                    #pragma unroll
                    for (int dt = 0; dt < DS; dt++)
                        #pragma unroll
                        for (int i = 0; i < 4; i++) o[dt][i] *= down[i & 1];
                    #pragma unroll
                    for (int kt = 0; kt < KT; kt++) {
                        float p[4];
                        #pragma unroll
                        for (int i = 0; i < 4; i++) {
                            p[i] = seen[kt][i] ? expf(s[kt][i] - most[i & 1]) : 0.0f;
                            sum[i & 1] += p[i];
                        }
                        pb[kt][0] = turned_over(halves(p[0], p[1]));
                        pb[kt][1] = turned_over(halves(p[2], p[3]));
                    }
                }
            } else {
                // The chunk's values, turned over, by the weights.
                #pragma unroll
                for (int ps = 0; ps < PS; ps++)
                    #pragma unroll
                    for (int kt = 0; kt < KT; kt++) {
                        unsigned a[4];
                        load_columns(a, now + (16 * kt + (lane & 7) + 8 * (lane >> 4)) * RW + 8 * ps + 4 * ((lane >> 3) & 1));
                        mma_f16(o[(piece - PARTS) * PS + ps], a, pb[kt]);
                    }
            }
        }
    }

    float total[2] = {column_sum(sum[0]), column_sum(sum[1])};
    if (slices > 1) {
        #pragma unroll
        for (int i = 0; i < 2; i++)
            if (row[i] < n) {
                float* to = partial + (((size_t)row[i] * heads + head) * slices + slice) * (D + 2);
                #pragma unroll
                for (int dt = 0; dt < DS; dt++) {
                    to[16 * dt + g] = o[dt][i];
                    to[16 * dt + 8 + g] = o[dt][2 + i];
                }
                if (g == 0) *reinterpret_cast<float2*>(to + D) = make_float2(most[i], total[i]);
            }
        LAST_OF_SLICES
    }
    #pragma unroll
    for (int i = 0; i < 2; i++)
        if (row[i] < n)
            finish_attention_row<D, true>(o, i, g, most[i], total[i], partial, slices,
                                          (size_t)row[i] * heads + head, out, sinks, head);
}

// Sixteen query rows per warp for heads of 256: same layout as `attend_batch`, with one
// chunk of keys and one of values in shared memory (33,792 bytes, fitting static limits) so
// V loads overlap with Q*K and the next K overlaps with P*V. Halves shared-memory traffic
// and doubles Q reuse over `attend_wide` on prompts, at the same 255-register ceiling.
__device__ __forceinline__ float batch_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ unsigned batch_halves2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&h);
}

template <int D, typename Rows>
__device__ __forceinline__ void attend_batch_wide(const float* __restrict__ q, const Rows cached, float* __restrict__ out, int n, int pos0,
                                                  int heads, int kvHeads, float scale, int window, int end, int share, int slices,
                                                  float* __restrict__ partial, int* __restrict__ counters, bool alone, uint4* __restrict__ kv, const float* sinks) {
    static_assert(D == 256, "attend_batch_wide serves heads of 256");
    constexpr int DS = D / 16, DT = D / 8, KT = CHUNK / 8, KV_U4 = D / 8 + 1, KV_W = 4 * KV_U4;
    constexpr float LOG2E = 1.4426950408889634f, LN2 = 0.6931471805599453f;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int tq = (blockDim.x / 32) / share;
    const int head = blockIdx.y * share + warp % share, kvHead = head / (heads / kvHeads);
    const int group = blockIdx.x / slices, slice = blockIdx.x % slices, rows = alone ? 1 : tq * 16;
    const int first = group * rows, last = min(n, first + rows) - 1;
    const int row[2] = {first + (warp / share) * 16 + g, first + (warp / share) * 16 + g + 8};
    unsigned len[2] = {}, lo[2] = {};
    for (int i = 0; i < 2; i++)
        if (row[i] < n) {
            const int here = pos0 + row[i] + 1;
            len[i] = attention_until(here, window, end);
            lo[i] = max(0, here - window);
        }
    SLICE_OF_POSITIONS
    const unsigned maxLo = (pos0 + last + 1 > window) ? (unsigned)(pos0 + last + 1 - window) : 0u;
    const unsigned minLen = (unsigned)attention_until(pos0 + first + 1, window, end);

    unsigned qa[DS][4];
#ifdef SOFT_CAP
    const float qscale = scale;
#else
    const float qscale = scale * LOG2E;
#endif
    #pragma unroll
    for (int s = 0; s < DS; s++)
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const int r = row[i & 1], c = 16 * s + 8 * (i >> 1) + 2 * t;
            const float2 v = r < n ? *reinterpret_cast<const float2*>(q + ((size_t)r * heads + head) * D + c) : make_float2(0.0f, 0.0f);
            qa[s][i] = saturated_halves(v.x * qscale, v.y * qscale);
        }

    float o[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; dt++) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float most[2] = {NONE, NONE}, sum[2] = {0.0f, 0.0f};
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    uint4* ksmem = kv;
    uint4* vsmem = kv + CHUNK * KV_U4;
    const unsigned* kwords = reinterpret_cast<const unsigned*>(ksmem);
    const unsigned* vwords = reinterpret_cast<const unsigned*>(vsmem);

    auto fetch = [&](bool ofKeys, uint4* smem, unsigned j0) {
        for (int p = tid; p < CHUNK * (D / 8); p += blockDim.x) {
            const int r = p / (D / 8), pc = p % (D / 8);
            const unsigned j = j0 + (unsigned)r;
            uint4* dst = smem + r * KV_U4 + pc;
            if (j < until) {
                const __half* src = (ofKeys ? cached.key(j) : cached.value(j)) + kvHead * D + 8 * pc;
                fetch_eight(dst, src);
            } else *dst = zero4;
        }
        asm volatile("cp.async.commit_group;");
    };

    if (from < until) fetch(true, ksmem, from);
    for (unsigned j0 = from; j0 < until; j0 += CHUNK) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        fetch(false, vsmem, j0);

        float s[KT][4];
        #pragma unroll
        for (int kt = 0; kt < KT; kt++) s[kt][0] = s[kt][1] = s[kt][2] = s[kt][3] = 0.0f;
        #pragma unroll
        for (int ds = 0; ds < DS; ds += 2)
            #pragma unroll
            for (int kt = 0; kt < KT; kt++) {
                unsigned b[4];
                load_rows(b, kwords + (8 * kt + (lane & 7)) * KV_W + 8 * ds + 4 * (lane >> 3));
                mma_f16(s[kt], qa[ds], b);
                mma_f16(s[kt], qa[ds + 1], b + 2);
            }
#ifdef SOFT_CAP
        #pragma unroll
        for (int kt = 0; kt < KT; kt++)
            #pragma unroll
            for (int i = 0; i < 4; i++) s[kt][i] = CAPPED(s[kt][i]) * LOG2E;
#endif

        const bool interior = (j0 >= maxLo) && (j0 + CHUNK <= minLen);
        float larger[2] = {most[0], most[1]};
        if (interior) {
            #pragma unroll
            for (int kt = 0; kt < KT; kt++)
                #pragma unroll
                for (int i = 0; i < 4; i++) larger[i >> 1] = fmaxf(larger[i >> 1], s[kt][i]);
        } else {
            #pragma unroll
            for (int kt = 0; kt < KT; kt++)
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    const unsigned j = j0 + 8 * kt + 2 * t + (i & 1);
                    if (j >= lo[i >> 1] && j < len[i >> 1]) larger[i >> 1] = fmaxf(larger[i >> 1], s[kt][i]);
                }
        }
        float down[2];
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            larger[i] = row_max(larger[i]);
            down[i] = most[i] == larger[i] ? 1.0f : batch_exp2(most[i] - larger[i]);
            most[i] = larger[i];
            sum[i] *= down[i];
        }
        if (down[0] != 1.0f || down[1] != 1.0f) {
            #pragma unroll
            for (int dt = 0; dt < DT; dt++) {
                o[dt][0] *= down[0]; o[dt][1] *= down[0];
                o[dt][2] *= down[1]; o[dt][3] *= down[1];
            }
        }
        unsigned pa[CHUNK / 16][4];
        #pragma unroll
        for (int kt = 0; kt < KT; kt++) {
            float p[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const unsigned j = j0 + 8 * kt + 2 * t + (i & 1);
                const bool seen = interior || (j >= lo[i >> 1] && j < len[i >> 1]);
                p[i] = seen ? batch_exp2(s[kt][i] - most[i >> 1]) : 0.0f;
                sum[i >> 1] += p[i];
            }
            pa[kt / 2][2 * (kt & 1)]     = batch_halves2(p[0], p[1]);
            pa[kt / 2][2 * (kt & 1) + 1] = batch_halves2(p[2], p[3]);
        }

        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (j0 + CHUNK < until) fetch(true, ksmem, j0 + CHUNK);
        #pragma unroll
        for (int ks = 0; ks < CHUNK / 16; ks++)
            #pragma unroll
            for (int dt = 0; dt < DT; dt += 2) {
                unsigned b[4];
                load_columns(b, vwords + (16 * ks + (lane & 7) + 8 * ((lane >> 3) & 1)) * KV_W + 4 * (dt + (lane >> 4)));
                mma_f16(o[dt], pa[ks], b);
                mma_f16(o[dt + 1], pa[ks], b + 2);
            }
    }

    const float total[2] = {row_sum(sum[0]), row_sum(sum[1])};
    const float mostE[2] = {most[0] == NONE ? NONE : most[0] * LN2, most[1] == NONE ? NONE : most[1] * LN2};
    if (slices > 1) {
        #pragma unroll
        for (int i = 0; i < 2; i++)
            if (row[i] < n) {
                float* to = partial + (((size_t)row[i] * heads + head) * slices + slice) * (D + 2);
                #pragma unroll
                for (int dt = 0; dt < DT; dt++)
                    *reinterpret_cast<float2*>(to + 8 * dt + 2 * t) = make_float2(o[dt][2 * i], o[dt][2 * i + 1]);
                if (t == 0) *reinterpret_cast<float2*>(to + D) = make_float2(mostE[i], total[i]);
            }
        LAST_OF_SLICES
    }
    #pragma unroll
    for (int i = 0; i < 2; i++)
        if (row[i] < n)
            finish_attention_row<D, false>(o, i, 2 * t, mostE[i], total[i], partial, slices,
                                           (size_t)row[i] * heads + head, out, sinks, head);
}

#include "attention_entrypoints.cuh"
