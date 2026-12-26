// The attention of a looped model's layers (`LoopOps.attend`: Inkling 2) on a float16 cache.
// `loop.cu` has the plain kernel, one block a row and head, which is what float32 caches and
// heads of other widths keep; these two are what a prompt and a long conversation run on.
//
// A row at `position` reads the keys of the `window` positions up to its own. A key
// `distance` back scores growth * (q . k / sqrt(D) + bias[distance] . r): r is the head's R
// numbers of `relative`, a key `extent` or more back has no weights by distance, growth is
// 1 + alpha * ln(max(1, (position + 1) / floor)), and the softmax has one more score that
// reads nothing, the head's sink. (`loop.cu` takes the sink off every score and puts a zero
// beside them: the same weights.) A position is kept in row `position` of the cache, or
// `position % capacity` from `capacity` on.
//
// What is the same for all keys of a row is done once: growth goes into the queries and
// into r, the sink into the last division. What is left for a key are its 2 D values, read
// once for the G query heads of its key head, and, within the extent, its R weights.
//
// The file is compiled for a model's heads, -DLOOP_HEAD=D -DLOOP_GROUP=G -DLOOP_NUMBERS=R,
// and with -DLOOP_TILES where the card copies into shared memory while a kernel computes
// (compute capability 8.0 on): `loop_attend_tiles` is only there.

constexpr float LOOP_NONE = -3.402823466e+38f;

// ---- A few rows, and any number of them where there are no tiles ----
//
// One block has the G query heads of one key head, for one row and one slice of the
// positions the row sees: grid = (kvHeads * slices, rows), LOOP_ROW_WARPS warps. Its
// sub-warps of LANES lanes go through the slice's positions in turn, a lane with D / LANES
// values of the key and of the value and R / LANES of the weights, and each keeps a softmax
// of its own as it goes: the largest score so far, the sum of the weights against it, the
// weighted values. Sub-warps, warps and slices are put together in that order, always the
// same way, so a result does not depend on which block ran when.
//
// The slices of a row write to `partial`, G * (D + 2) floats each (a head's sums, its largest
// score, its sum of weights), count themselves in `counters` when what they wrote can be
// seen (the fence), and the block that counts last puts them together and leaves the counter
// at zero: no second launch, which on a short context is what attention costs.

#define LOOP_ROW_WARPS 4
#define LOOP_MOST_SLICES 64

template <int N>
__device__ __forceinline__ void loop_halves(const __half* p, float* to) {
    if constexpr (N % 8 == 0) {
        #pragma unroll
        for (int i = 0; i < N / 8; i++) {
            const uint4 v = reinterpret_cast<const uint4*>(p)[i];
            const unsigned w[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                to[8 * i + 2 * k] = __half2float(__ushort_as_half((unsigned short)(w[k] & 0xffffu)));
                to[8 * i + 2 * k + 1] = __half2float(__ushort_as_half((unsigned short)(w[k] >> 16)));
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < N; i++) to[i] = __half2float(p[i]);
    }
}

// 2^x, to 2^-22 of the result: a weight of a key.
__device__ __forceinline__ float loop_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Floats of shared memory a block of `loop_attend_rows` needs.
#define LOOP_ROW_SHARED(D, G) (1 + LOOP_ROW_WARPS * (G) * (2 + (D)) + (G) * (2 + LOOP_MOST_SLICES))

template <int D, int G, int R>
__device__ __forceinline__ void loop_rows(float* shared, const float* __restrict__ q, const float* __restrict__ relative, const float* sinks,
                                          const __half* __restrict__ keys, const __half* __restrict__ values, const float* __restrict__ bias,
                                          float* __restrict__ out, float* __restrict__ slices0, int* counter, int row, unsigned position, int kvHeads,
                                          int kvHead, int slice, int extent, int window, int capacity, int width, int slices, float floor, float alpha) {
    constexpr int LANES = D >= 256 ? 32 : D >= 96 ? 16 : 8, EL = D / LANES, NR = (R + LANES - 1) / LANES, GD = G * D;
    static_assert(D % LANES == 0, "a lane has whole values of a head");
    constexpr float LOG2E = 1.4426950408889634f;
    const int tid = threadIdx.x, B = blockDim.x, lane = tid & (LANES - 1), sub = tid / LANES, subs = B / LANES;
    const int warp = tid >> 5, W = B >> 5;
    const int heads = kvHeads * G;
    // The positions of the slice: the last may be short, and one past the row's own has none.
    const unsigned visible = min(position + 1, (unsigned)window);
    const unsigned stretch = (visible + slices - 1) / slices;
    const unsigned from = position + 1 - visible + slice * stretch, until = min(position + 1, from + stretch);
    const size_t head0 = (size_t)row * heads + kvHead * G;
    const float growth = 1.0f + alpha * logf(fmaxf(1.0f, (float)(position + 1) / floor));
    const float scale = growth / sqrtf((float)D);

    float qr[G][EL], rel[G][NR], most[G], sum[G], acc[G][EL];
    #pragma unroll
    for (int g = 0; g < G; g++) {
        #pragma unroll
        for (int e = 0; e < EL; e++) {
            qr[g][e] = q[(head0 + g) * D + lane * EL + e] * scale;
            acc[g][e] = 0.0f;
        }
        #pragma unroll
        for (int k = 0; k < NR; k++) rel[g][k] = lane + k * LANES < R ? relative[(head0 + g) * R + lane + k * LANES] * growth : 0.0f;
        most[g] = LOOP_NONE;
        sum[g] = 0.0f;
    }

    const size_t mine = (size_t)kvHead * D + lane * EL;
    const unsigned together = LANES == WARP ? 0xffffffffu : (((1u << LANES) - 1u) << ((tid & 31) & ~(LANES - 1)));
    for (unsigned j = from + sub; j < until; j += subs) {
        const size_t cell = (size_t)(j < (unsigned)capacity ? j : j % (unsigned)capacity) * width + mine;
        float kf[EL], vf[EL], b[NR];
        loop_halves<EL>(keys + cell, kf);
        loop_halves<EL>(values + cell, vf);
        const unsigned distance = position - j;
        #pragma unroll
        for (int k = 0; k < NR; k++) b[k] = distance < (unsigned)extent && lane + k * LANES < R ? bias[(size_t)distance * R + lane + k * LANES] : 0.0f;
        #pragma unroll
        for (int g = 0; g < G; g++) {
            float s = 0.0f;
            #pragma unroll
            for (int e = 0; e < EL; e++) s += qr[g][e] * kf[e];
            #pragma unroll
            for (int k = 0; k < NR; k++) s += rel[g][k] * b[k];
            #pragma unroll
            for (int o = LANES / 2; o > 0; o >>= 1) s += __shfl_xor_sync(together, s, o);
            if (sum[g] == 0.0f) {
                most[g] = s;
                sum[g] = 1.0f;
                #pragma unroll
                for (int e = 0; e < EL; e++) acc[g][e] = vf[e];
            } else if (s > most[g]) {
                // The largest score moves up: what was summed so far is carried to it.
                const float carried = loop_exp2((most[g] - s) * LOG2E);
                most[g] = s;
                sum[g] = sum[g] * carried + 1.0f;
                #pragma unroll
                for (int e = 0; e < EL; e++) acc[g][e] = acc[g][e] * carried + vf[e];
            } else {
                const float w = s == most[g] ? 1.0f : loop_exp2((s - most[g]) * LOG2E);
                sum[g] += w;
                #pragma unroll
                for (int e = 0; e < EL; e++) acc[g][e] = fmaf(w, vf[e], acc[g][e]);
            }
        }
    }

    // The sub-warps of a warp, in registers: every lane ends with its warp's sums.
    if constexpr (LANES < WARP) {
        #pragma unroll
        for (int g = 0; g < G; g++) {
            #pragma unroll
            for (int o = LANES; o < WARP; o <<= 1) {
                const float theirMost = __shfl_xor_sync(0xffffffffu, most[g], o), theirSum = __shfl_xor_sync(0xffffffffu, sum[g], o);
                const float top = sum[g] > 0.0f ? (theirSum > 0.0f ? fmaxf(most[g], theirMost) : most[g]) : (theirSum > 0.0f ? theirMost : LOOP_NONE);
                const float a = sum[g] > 0.0f ? (most[g] == top ? 1.0f : loop_exp2((most[g] - top) * LOG2E)) : 0.0f;
                const float b = theirSum > 0.0f ? (theirMost == top ? 1.0f : loop_exp2((theirMost - top) * LOG2E)) : 0.0f;
                most[g] = top;
                sum[g] = sum[g] * a + theirSum * b;
                #pragma unroll
                for (int e = 0; e < EL; e++) acc[g][e] = acc[g][e] * a + __shfl_xor_sync(0xffffffffu, acc[g][e], o) * b;
            }
        }
    }

    // The warps of the block, in shared memory: a flag, then of every warp and head the
    // largest score, the sum of the weights and the D sums; then room for the slices' shares.
    float* tops = shared + 1;
    float* sums = tops + W * G;
    float* summed = sums + W * G;
    float* shares = shared + 1 + LOOP_ROW_WARPS * G * (2 + D);
    if ((tid & 31) == 0) {
        #pragma unroll
        for (int g = 0; g < G; g++) {
            tops[warp * G + g] = most[g];
            sums[warp * G + g] = sum[g];
        }
    }
    if ((tid & 31) < LANES) {
        #pragma unroll
        for (int g = 0; g < G; g++) {
            #pragma unroll
            for (int e = 0; e < EL; e++) summed[(warp * G + g) * D + lane * EL + e] = acc[g][e];
        }
    }
    __syncthreads();

    const float* sinking = sinks + (size_t)row * heads;
    for (int i = tid; i < GD; i += B) {
        const int g = i / D, d = i % D;
        float top = LOOP_NONE, total = 0.0f, value = 0.0f;
        for (int w = 0; w < W; w++)
            if (sums[w * G + g] > 0.0f) top = fmaxf(top, tops[w * G + g]);
        for (int w = 0; w < W; w++) {
            const float theirs = sums[w * G + g];
            const float share = theirs > 0.0f ? (tops[w * G + g] == top ? 1.0f : expf(tops[w * G + g] - top)) : 0.0f;
            total += share * theirs;
            value += share * summed[(w * G + g) * D + d];
        }
        if (slices == 1) out[(head0 + g) * D + d] = sink_div(value, total, top, sinking, kvHead * G + g);
        else {
            float* to = slices0 + (size_t)(slice * G + g) * (D + 2);
            to[d] = value;
            if (d == 0) {
                to[D] = top;
                to[D + 1] = total;
            }
        }
    }
    if (slices == 1) return;

    __threadfence();
    __syncthreads();
    int* last = reinterpret_cast<int*>(shared);
    if (tid == 0) *last = atomicAdd(counter, 1) + 1 == slices;
    __syncthreads();
    if (!*last) return;
    if (tid == 0) *counter = 0;
    // What a slice counts for: its weights against the largest score of them all.
    float* whole = shares + G * LOOP_MOST_SLICES;
    if (tid < G) {
        const int g = tid;
        float top = LOOP_NONE, total = 0.0f;
        for (int p = 0; p < slices; p++) {
            const float* of = slices0 + (size_t)(p * G + g) * (D + 2);
            if (__ldcg(of + D + 1) > 0.0f) top = fmaxf(top, __ldcg(of + D));
        }
        for (int p = 0; p < slices; p++) {
            const float* of = slices0 + (size_t)(p * G + g) * (D + 2);
            const float theirs = __ldcg(of + D + 1), reached = __ldcg(of + D);
            const float share = theirs > 0.0f ? (reached == top ? 1.0f : expf(reached - top)) : 0.0f;
            shares[g * LOOP_MOST_SLICES + p] = share;
            total += share * theirs;
        }
        whole[2 * g] = top;
        whole[2 * g + 1] = total;
    }
    __syncthreads();
    for (int i = tid; i < GD; i += B) {
        const int g = i / D, d = i % D;
        float value = 0.0f;
        for (int p = 0; p < slices; p++) value += shares[g * LOOP_MOST_SLICES + p] * __ldcg(slices0 + (size_t)(p * G + g) * (D + 2) + d);
        out[(head0 + g) * D + d] = sink_div(value, whole[2 * g + 1], whole[2 * g], sinking, kvHead * G + g);
    }
}

extern "C" __global__ void loop_attend_rows(const float* q, const float* relative, const float* sinks, const __half* keys, const __half* values,
                                            const float* bias, float* out, float* partial, int* counters, int pos0, int kvHeads, int extent,
                                            int window, int capacity, int width, int slices, float floor, float alpha) {
    __shared__ float shared[LOOP_ROW_SHARED(LOOP_HEAD, LOOP_GROUP)];
    const int kvHead = blockIdx.x / slices, slice = blockIdx.x % slices;
    float* slices0 = slices > 1 ? partial + ((size_t)blockIdx.y * kvHeads + kvHead) * slices * (size_t)(LOOP_GROUP * (LOOP_HEAD + 2)) : nullptr;
    int* counter = slices > 1 ? counters + (size_t)blockIdx.y * kvHeads + kvHead : nullptr;
    loop_rows<LOOP_HEAD, LOOP_GROUP, LOOP_NUMBERS>(shared, q, relative, sinks, keys, values, bias, out, slices0, counter, blockIdx.y, pos0 + blockIdx.y,
                                                   kvHeads, kvHead, slice, extent, window, capacity, width, slices, floor, alpha);
}

// The rows of several sequences in one launch, each on the keys and values of its own: what requests that write together
// would else launch once each. A sequence's stretch: where its keys and values of the layer lie, its first row of the pass and
// how many, how far its first row's position is from `pos0` (the same from one token to the next, so the table is written
// once), and the positions its layer keeps.
struct LoopAttendRun {
    const __half* keys;
    const __half* values;
    int row0;
    int n;
    int deltaPos;
    int capacity;
};

#define LOOP_MAX_RUNS 30

__device__ __forceinline__ int loop_run_slices(unsigned long long s0, unsigned long long s1, unsigned long long s2, int r) {
    const unsigned long long word = r < 10 ? s0 : (r < 20 ? s1 : s2);
    const int shift = (r < 10 ? r : (r < 20 ? r - 10 : r - 20)) * 6;
    return (int)((word >> shift) & 63ULL) + 1;
}

// grid = (sum_r runs[r].n * slices_r, kvHeads); `q`, `relative`, `sinks` and `out` are the pass's.
// `kvHeadsCount` packs kvHeads | (count << 16); `slices0..2` pack 6 bits per run (slices - 1, up to LOOP_MAX_RUNS).
extern "C" __global__ void loop_attend_runs(const float* q, const float* relative, const float* sinks, const LoopAttendRun* runs, const float* bias,
                                            float* out, float* partial, int* counters, int pos0, int kvHeadsCount, int extent, int window, int width,
                                            unsigned long long slices0, unsigned long long slices1, unsigned long long slices2, float floor, float alpha) {
    __shared__ float shared[LOOP_ROW_SHARED(LOOP_HEAD, LOOP_GROUP)];
    const int kvHeads = kvHeadsCount & 0xffff, count = kvHeadsCount >> 16;
    int r = 0, work = blockIdx.x, slicedRow = 0, partialBase = 0;
    int slices = loop_run_slices(slices0, slices1, slices2, 0);
    while (r < count - 1) {
        const int rn = runs[r].n;
        const int rw = rn * slices;
        if (work < rw) break;
        work -= rw;
        if (slices > 1) {
            slicedRow += rn;
            partialBase += rw;
        }
        r++;
        slices = loop_run_slices(slices0, slices1, slices2, r);
    }
    const int at = work / slices, slice = work % slices, kvHead = blockIdx.y;
    const LoopAttendRun run = runs[r];
    float* partialAt = slices > 1 ? partial + ((size_t)(partialBase + at * slices) * kvHeads + (size_t)kvHead * slices) * (size_t)(LOOP_GROUP * (LOOP_HEAD + 2)) : nullptr;
    int* counter = slices > 1 ? counters + (size_t)(slicedRow + at) * kvHeads + kvHead : nullptr;
    loop_rows<LOOP_HEAD, LOOP_GROUP, LOOP_NUMBERS>(shared, q, relative, sinks, run.keys, run.values, bias, out, partialAt, counter, run.row0 + at,
                                                   pos0 + run.deltaPos + at, kvHeads, kvHead, slice, extent, window, run.capacity, width, slices, floor, alpha);
}

#ifdef LOOP_TILES
// ---- Many rows, on the tensor cores ----
//
// As `attend_batch` of attention.cu, which has the reasons: a warp has 16 rows of one query
// head, a block the warps of the G query heads of one key head for `tiles` tiles of rows, so
// that keys and values are read once for all of them. They come through shared memory a
// chunk of positions at a time (the next chunk is sent for before the block works on the one
// that has arrived), the warp multiplies its queries, as float16 and scaled, with the chunk's
// keys, turns the scores into weights against the largest score so far, and multiplies the
// weights with the chunk's values; the scores never leave the registers.
//
// What a looped layer has beside that: a row's weights by distance are added to its scores
// where they are, in float32 (a lane has the scores of two rows and eight keys of a chunk,
// and the 2 R numbers of its rows in registers); a chunk that lies `extent` or more behind
// all rows of a warp has none. The sink is the row's own, and so is the growth.
//
//   grid = (ceil(n / (16 tiles)) * slices, kvHeads), block = 32 * G * tiles threads
//
// Where the rows are few the positions are cut into `slices` with blocks of their own, which
// write to `partial`, D + 2 floats for a row, head and slice, and the block that finishes
// last puts them together (`counters`, one for a group of rows and a key head, left at zero).

#define LOOP_CHUNK 32

// D (16 x 8, float32) += A (16 x 16, float16, by rows) * B (16 x 8, float16, by columns), for
// one warp: the lanes' registers as in attention.cu (`mma_f16`).
__device__ __forceinline__ void loop_mma(float* d, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// Four (two) matrices of 8 rows by 8 float16 from shared memory, lane i saying where row
// i % 8 of matrix i / 8 is; and the four turned over.
__device__ __forceinline__ void loop_by_rows(unsigned* r, const unsigned* row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "l"(row));
}
__device__ __forceinline__ void loop_by_rows_x2(unsigned* r, const unsigned* row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "l"(row));
}
__device__ __forceinline__ void loop_by_columns(unsigned* r, const unsigned* row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "l"(row));
}
__device__ __forceinline__ unsigned loop_two_halves(float a, float b) {
    return (unsigned)__half_as_ushort(__float2half(a)) | ((unsigned)__half_as_ushort(__float2half(b)) << 16);
}
__device__ __forceinline__ unsigned loop_two_saturated(float a, float b) {
    return (unsigned)__half_as_ushort(saturated(a)) | ((unsigned)__half_as_ushort(saturated(b)) << 16);
}
// The largest of `v` among the four lanes that hold sums of one row, and their sum.
__device__ __forceinline__ float loop_row_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float loop_row_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// Words of a row of keys or values in shared memory: whole products of 16 values, and four
// more so that adjacent rows start on different banks.
#define LOOP_TILE_WORDS(D) (((D) + 15) / 16 * 8 + 4)
// uint4 of shared memory a block of `loop_attend_tiles` needs: two chunks of keys and values.
#define LOOP_TILE_SHARED(D) (2 * 2 * LOOP_CHUNK * LOOP_TILE_WORDS(D) / 4)

template <int D, int G, int R>
__device__ __forceinline__ void loop_tiles(uint4* __restrict__ kv, const float* __restrict__ q, const float* __restrict__ relative, const float* sinks,
                                           const __half* __restrict__ keys, const __half* __restrict__ values, const float* __restrict__ bias,
                                           float* __restrict__ out, float* __restrict__ partial, int* counters, int n, int pos0, int heads,
                                           int extent, int window, int capacity, int width, int slices, float floor, float alpha) {
    static_assert(D % 8 == 0, "a load reads eight adjacent values");
    static_assert(R % 4 == 0, "a load reads four adjacent weights");
    constexpr int DS = (D + 15) / 16, DT = 2 * DS, PIECES = DT, RW = LOOP_TILE_WORDS(D), STAGE = 2 * LOOP_CHUNK * (RW / 4);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int tiles = (blockDim.x / 32) / G;
    const int kvHead = blockIdx.y, head = kvHead * G + warp % G;
    const int group = blockIdx.x / slices, slice = blockIdx.x % slices, rows = tiles * 16;
    const int first = group * rows, last = min(n, first + rows) - 1; // the block's rows
    const int row[2] = {first + (warp / G) * 16 + g, first + (warp / G) * 16 + g + 8};
    // What a row sees, lo .. len - 1, and its growth; a row beyond the last sees nothing.
    unsigned len[2] = {0, 0}, lo[2] = {0, 0};
    float growth[2] = {0.0f, 0.0f};
    #pragma unroll
    for (int i = 0; i < 2; i++)
        if (row[i] < n) {
            const int here = pos0 + row[i] + 1;
            len[i] = here;
            lo[i] = here > window ? here - window : 0;
            growth[i] = 1.0f + alpha * logf(fmaxf(1.0f, (float)here / floor));
        }
    // The positions the block goes through are those of its slice between where its first
    // row begins to see and where its last one stops; a slice is whole chunks.
    const unsigned lowest = pos0 + first + 1 > window ? pos0 + first + 1 - window : 0, highest = pos0 + last + 1;
    const unsigned stretch = ((highest - lowest + slices - 1) / slices + LOOP_CHUNK - 1) / LOOP_CHUNK * LOOP_CHUNK;
    const unsigned from = lowest + slice * stretch, until = min(highest, from + stretch);

    const float scale = 1.0f / sqrtf((float)D);
    unsigned qa[DS][4];
    #pragma unroll
    for (int s = 0; s < DS; s++) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const int r = row[i & 1], c = 16 * s + 8 * (i >> 1) + 2 * t;
            const float2 v = r < n && c < D ? *reinterpret_cast<const float2*>(q + ((size_t)r * heads + head) * D + c) : make_float2(0.0f, 0.0f);
            const float by = scale * growth[i & 1];
            qa[s][i] = loop_two_saturated(v.x * by, v.y * by);
        }
    }
    float rel[2][R];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int r = 0; r < R; r++) rel[i][r] = row[i] < n ? relative[((size_t)row[i] * heads + head) * R + r] * growth[i] : 0.0f;
    }

    float o[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; dt++) {
        #pragma unroll
        for (int i = 0; i < 4; i++) o[dt][i] = 0.0f;
    }
    float most[2] = {LOOP_NONE, LOOP_NONE}, sum[2] = {0.0f, 0.0f};
    const unsigned* kvw = reinterpret_cast<const unsigned*>(kv);
    const uint4 nothing = make_uint4(0, 0, 0, 0);
    int stage = 0;
    // Each thread sends for 16 bytes at a time; positions past the slice read as zero.
    #define LOOP_FETCH(J0, STAGE_)                                                               \
        {                                                                                        \
            for (int p = tid; p < 2 * LOOP_CHUNK * PIECES; p += blockDim.x) {                    \
                const int r = p / PIECES, piece = p % PIECES;                                    \
                const unsigned j = (J0) + (r & (LOOP_CHUNK - 1));                                \
                uint4* dst = kv + (STAGE_) * STAGE + r * (RW / 4) + piece;                       \
                if (j < until && piece < D / 8) {                                                \
                    const size_t cell = j < (unsigned)capacity ? j : j % (unsigned)capacity;     \
                    const __half* src = (r < LOOP_CHUNK ? keys : values) + cell * width + kvHead * D + 8 * piece; \
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src)); \
                } else *dst = nothing;                                                           \
            }                                                                                    \
            asm volatile("cp.async.commit_group;");                                              \
        }
    if (from < until) LOOP_FETCH(from, 0)

    for (unsigned j0 = from; j0 < until; j0 += LOOP_CHUNK) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        kvw = reinterpret_cast<const unsigned*>(kv + stage * STAGE);
        stage ^= 1;
        if (j0 + LOOP_CHUNK < until) LOOP_FETCH(j0 + LOOP_CHUNK, stage)

        // Scores: the warp's 16 rows by the chunk's keys, eight keys a tile.
        float s[LOOP_CHUNK / 8][4];
        #pragma unroll
        for (int kt = 0; kt < LOOP_CHUNK / 8; kt++) {
            #pragma unroll
            for (int i = 0; i < 4; i++) s[kt][i] = 0.0f;
        }
        #pragma unroll
        for (int ds = 0; ds + 1 < DS; ds += 2) {
            #pragma unroll
            for (int kt = 0; kt < LOOP_CHUNK / 8; kt++) {
                unsigned b[4];
                loop_by_rows(b, kvw + (8 * kt + (lane & 7)) * RW + 8 * ds + 4 * (lane >> 3));
                loop_mma(s[kt], qa[ds], b);
                loop_mma(s[kt], qa[ds + 1], b + 2);
            }
        }
        if constexpr (DS % 2 == 1) {
            constexpr int ds = DS - 1;
            #pragma unroll
            for (int kt = 0; kt < LOOP_CHUNK / 8; kt++) {
                unsigned b[2];
                loop_by_rows_x2(b, kvw + (8 * kt + (lane & 7)) * RW + 8 * ds + 4 * ((lane >> 3) & 1));
                loop_mma(s[kt], qa[ds], b);
            }
        }

        // The weights by distance of what a row sees, and the largest score so far.
        float larger[2] = {most[0], most[1]};
        bool seen[LOOP_CHUNK / 8][4];
        #pragma unroll
        for (int kt = 0; kt < LOOP_CHUNK / 8; kt++) {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const unsigned j = j0 + 8 * kt + 2 * t + (i & 1);
                seen[kt][i] = j >= lo[i >> 1] && j < len[i >> 1];
                if (seen[kt][i]) {
                    const unsigned distance = len[i >> 1] - 1 - j;
                    if (distance < (unsigned)extent) {
                        const float4* b = reinterpret_cast<const float4*>(bias + (size_t)distance * R);
                        float by = 0.0f;
                        #pragma unroll
                        for (int r = 0; r < R / 4; r++) {
                            const float4 v = b[r];
                            by = fmaf(v.x, rel[i >> 1][4 * r], by);
                            by = fmaf(v.y, rel[i >> 1][4 * r + 1], by);
                            by = fmaf(v.z, rel[i >> 1][4 * r + 2], by);
                            by = fmaf(v.w, rel[i >> 1][4 * r + 3], by);
                        }
                        s[kt][i] += by;
                    }
                    larger[i >> 1] = fmaxf(larger[i >> 1], s[kt][i]);
                }
            }
        }
        // Weights against the largest score; what was summed before is scaled to it.
        float down[2];
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            larger[i] = loop_row_max(larger[i]);
            down[i] = most[i] == larger[i] ? 1.0f : expf(most[i] - larger[i]);
            most[i] = larger[i];
            sum[i] *= down[i];
        }
        #pragma unroll
        for (int dt = 0; dt < DT; dt++) {
            #pragma unroll
            for (int i = 0; i < 4; i++) o[dt][i] *= down[i >> 1];
        }
        unsigned pa[LOOP_CHUNK / 16][4];
        #pragma unroll
        for (int kt = 0; kt < LOOP_CHUNK / 8; kt++) {
            float p[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                p[i] = seen[kt][i] ? expf(s[kt][i] - most[i >> 1]) : 0.0f;
                sum[i >> 1] += p[i];
            }
            pa[kt / 2][2 * (kt & 1)] = loop_two_halves(p[0], p[1]);
            pa[kt / 2][2 * (kt & 1) + 1] = loop_two_halves(p[2], p[3]);
        }

        // The weights times the chunk's values, 16 positions a step and 8 values a tile.
        #pragma unroll
        for (int ks = 0; ks < LOOP_CHUNK / 16; ks++) {
            #pragma unroll
            for (int dt = 0; dt < DT; dt += 2) {
                unsigned b[4];
                loop_by_columns(b, kvw + (LOOP_CHUNK + 16 * ks + (lane & 7) + 8 * ((lane >> 3) & 1)) * RW + 4 * (dt + (lane >> 4)));
                loop_mma(o[dt], pa[ks], b);
                loop_mma(o[dt + 1], pa[ks], b + 2);
            }
        }
    }
    #undef LOOP_FETCH

    float total[2] = {loop_row_sum(sum[0]), loop_row_sum(sum[1])};
    if (slices > 1) {
        // The slice's sums as they are, with its largest score and the sum of its weights.
        #pragma unroll
        for (int i = 0; i < 2; i++)
            if (row[i] < n) {
                float* to = partial + (((size_t)row[i] * heads + head) * slices + slice) * (D + 2);
                #pragma unroll
                for (int dt = 0; dt < D / 8; dt++) *reinterpret_cast<float2*>(to + 8 * dt + 2 * t) = make_float2(o[dt][2 * i], o[dt][2 * i + 1]);
                if (t == 0) *reinterpret_cast<float2*>(to + D) = make_float2(most[i], total[i]);
            }
        __threadfence();
        __syncthreads();
        int* last_one = reinterpret_cast<int*>(kv);
        int* counter = counters + (size_t)group * gridDim.y + kvHead;
        if (tid == 0) *last_one = atomicAdd(counter, 1) + 1 == slices;
        __syncthreads();
        if (!*last_one) return;
        if (tid == 0) *counter = 0;
    }
    #pragma unroll
    for (int i = 0; i < 2; i++)
        if (row[i] < n) {
            const size_t vector = (size_t)row[i] * heads + head;
            float top = most[i], all = total[i];
            if (slices > 1) {
                const float* of = partial + vector * slices * (D + 2);
                top = LOOP_NONE;
                for (int p = 0; p < slices; p++)
                    if (__ldcg(of + p * (D + 2) + D + 1) > 0.0f) top = fmaxf(top, __ldcg(of + p * (D + 2) + D));
                all = 0.0f;
                #pragma unroll
                for (int dt = 0; dt < D / 8; dt++) o[dt][2 * i] = o[dt][2 * i + 1] = 0.0f;
                for (int p = 0; p < slices; p++) {
                    const float* theirs = of + p * (D + 2);
                    const float reached = __ldcg(theirs + D), weights = __ldcg(theirs + D + 1);
                    const float share = weights > 0.0f ? (reached == top ? 1.0f : expf(reached - top)) : 0.0f;
                    all += share * weights;
                    #pragma unroll
                    for (int dt = 0; dt < D / 8; dt++) {
                        o[dt][2 * i] += share * __ldcg(theirs + 8 * dt + 2 * t);
                        o[dt][2 * i + 1] += share * __ldcg(theirs + 8 * dt + 2 * t + 1);
                    }
                }
            }
            const float inverse = all > 0.0f ? sink_div(1.0f, all, top, sinks + (size_t)row[i] * heads, head) : 0.0f;
            float* to = out + vector * D + 2 * t;
            #pragma unroll
            for (int dt = 0; dt < D / 8; dt++) {
                to[8 * dt] = o[dt][2 * i] * inverse;
                to[8 * dt + 1] = o[dt][2 * i + 1] * inverse;
            }
        }
}

extern "C" __global__ void loop_attend_tiles(const float* q, const float* relative, const float* sinks, const __half* keys, const __half* values,
                                             const float* bias, float* out, float* partial, int* counters, int n, int pos0, int heads, int extent,
                                             int window, int capacity, int width, int slices, float floor, float alpha) {
    __shared__ uint4 kv[LOOP_TILE_SHARED(LOOP_HEAD)];
    loop_tiles<LOOP_HEAD, LOOP_GROUP, LOOP_NUMBERS>(kv, q, relative, sinks, keys, values, bias, out, partial, counters, n, pos0, heads, extent,
                                                    window, capacity, width, slices, floor, alpha);
}
#endif
