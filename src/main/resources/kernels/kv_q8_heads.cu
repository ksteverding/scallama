// The decode attention over the 8-bit cache for heads of 64, 80, 96, 128, 256 and 512
// (research/kv-q8-attention.md): a block reads a key head's rows once for Q8_HEADS of its
// query heads, where the kernel of kv_q8_online.cuh reads them again for every query head, a
// byte to a lane. The module is compiled for one width of head and one number of query heads
// a block (-DQ8_WIDTH=d -DQ8_HEADS=n, n a divisor of a key head's query heads), whose loops
// are unrolled into registers.
//
// The cache: a position's row of a plane is kvHeads times D / 32 Q8 blocks of 34 bytes (a half
// scale, little-endian, then 32 signed codes); a key head's part of a row is 17 D / 64 words
// of four bytes, and begins on a multiple of 4 bytes from the start of the row (of 8 where D
// is 128 or more). A block of 128 threads has its query heads and one slice of the positions,
// which it takes in chunks of C = 8192 / D (128, 64, 32, 16): 17,408 bytes a chunk of both
// planes, whatever the width. A head of 80 or 96 is read as the three blocks it lies in, 26
// words a row, in chunks of C = 64: 13,312 bytes of both planes (the kernel at the end).
//
//   1. the chunk's key and value rows of the key head into shared memory in words of 8 bytes
//      (and one of 4 a row where D is 64, before or after them by where the row begins),
//      consecutive threads on consecutive words, the next chunk's loads in flight in
//      registers while the block works on this one; over pages, the addresses of the next
//      30 pages are in shared memory before that, so that no load of a row waits for one;
//   2. scores: a thread has two Q8 blocks of a row (17 words: the second block's codes are
//      aligned, the first's are taken out of word pairs with a byte permutation), so D / 64
//      threads have a position; it turns the 64 codes into floats once (2^23 + 128 + code, as
//      bits, less 2^23 + 128: exact) and multiplies them with every query head's row; the
//      scale multiplies a block's sum, not each code; the threads of a position add theirs
//      with shuffles, neighbours first, the same sum in every lane;
//   3. the chunk's softmax, a warp to a query head: one maximum and one sum over C scores;
//   4. values: a thread has four channels, so D / 4 threads have a position and 512 / D
//      positions are worked on at a time, 16 one after the other; the weight times the
//      block's scale once, then four multiply-adds a query head.
//
// A value is scale times code in float, as the CPU reads it, not rounded to float16. Every sum
// is in a fixed order (those of the 512 / D sets of threads in the order of the sets at the
// end): the result depends on the input and on the number of slices, which is a function of
// the visible positions and the device, the same for a sequence read alone and in a batch.
//
//   grid = (query heads / Q8_HEADS [times rows, paged], slices), block = 128 threads
//   out: [heads][D] where slices == 1; else partial in attention_merge's layout (G = 1): for
//        head h, base h * slices * (D + 2): the maxima of the slices, their sums of weights,
//        then the slices' weighted values.

#include "paged_rows.cuh"
#include "kv_q8_online.cuh"
#include "kv_q8_pages.cuh"

#ifndef Q8_HEADS
#define Q8_HEADS 1
#endif
#ifndef Q8_WIDTH
#define Q8_WIDTH 128
#endif

namespace q8heads {
constexpr int D = Q8_WIDTH, THREADS = 128, NQ = Q8_HEADS;
constexpr bool TRIPLE = (D == 80 || D == 96);
constexpr int PARTS = TRIPLE ? 2 : D / 64;                 // step 2: threads a position
constexpr int C = TRIPLE ? 64 : THREADS / PARTS;           // positions a chunk (128, 64, 32, 16)
constexpr int Q_PIECE = TRIPLE ? 52 : (PARTS > 1 ? 68 : 64), Q_STRIDE = PARTS * Q_PIECE;
constexpr int ROW_WORDS = TRIPLE ? 26 : 17 * (D / 32) / 2, PLANE = C * ROW_WORDS;
constexpr int ROW_PAIRS = TRIPLE ? 12 : ROW_WORDS / 2, ODD = TRIPLE ? 0 : ROW_WORDS % 2;
constexpr int LOADS = 2 * C * ROW_PAIRS / THREADS, SINGLES = ODD * 2 * C / THREADS;
constexpr int PER = (C + WARP - 1) / WARP;                 // step 3: scores a lane
constexpr int LANES = TRIPLE ? 32 : D / 4, SETS = THREADS / LANES, EACH = C / SETS;   // step 4
constexpr float NEG = -0x1.fffffep127f;
static_assert(D == 64 || D == 80 || D == 96 || D == 128 || D == 256 || D == 512, "the width of a head");
static_assert(2 * C * ROW_PAIRS % THREADS == 0 && PARTS * C == THREADS && SETS * LANES == THREADS && SETS * EACH == C, "the shape of a chunk");
static_assert(NQ >= 1 && NQ <= 16, "query heads a block");
static_assert(C <= 2 * KV_PAGE_ROWS, "a chunk's rows lie in three pages at the most (Q8Pages::near)");
}

// Four signed codes in a word as floats: 0x4B000000 | (code + 128) is 2^23 + code + 128.
__device__ __forceinline__ void q8_decode4(unsigned c, float* f) {
    const unsigned x = c ^ 0x80808080u;
    f[0] = __uint_as_float(__byte_perm(x, 0x4B000000u, 0x7650)) - 8388736.0f;
    f[1] = __uint_as_float(__byte_perm(x, 0x4B000000u, 0x7651)) - 8388736.0f;
    f[2] = __uint_as_float(__byte_perm(x, 0x4B000000u, 0x7652)) - 8388736.0f;
    f[3] = __uint_as_float(__byte_perm(x, 0x4B000000u, 0x7653)) - 8388736.0f;
}

__device__ __forceinline__ float q8_half(unsigned bits) { return __half2float(__ushort_as_half((unsigned short)(bits & 0xffffu))); }

// Four and eight bytes of a row. Where they begin off a multiple of their size (a layout of
// odd widths before the layer) they are read a byte at a time: the same bytes, the same result.
__device__ __forceinline__ unsigned q8_single(const u8* p) {
    if (((size_t)p & 3) == 0) return *reinterpret_cast<const unsigned*>(p);
    if (((size_t)p & 1) == 0) return load32(p);
    return p[0] | (p[1] << 8) | (p[2] << 16) | ((unsigned)p[3] << 24);
}
__device__ __forceinline__ unsigned short q8_u16(const u8* p) {
    if (((size_t)p & 1) == 0) return *reinterpret_cast<const unsigned short*>(p);
    return (unsigned short)(p[0] | ((unsigned)p[1] << 8));
}
__device__ __forceinline__ uint2 q8_word(const u8* p) {
    if (((size_t)p & 7) == 0) return *reinterpret_cast<const uint2*>(p);
    return make_uint2(q8_single(p), q8_single(p + 4));
}

// Query heads head0 .. head0 + NQ - 1 of one sequence (q and out at its first head), positions
// 0 .. count - 1 of `cache`, slice `slice` of `slices`; partial is the sequence's, as above.
template<class Cache>
__device__ __forceinline__ void attend_q8_heads(const float* __restrict__ q, Cache cache, float* __restrict__ out,
        float* __restrict__ partial, int head0, int heads, int kvHeads, int count, int slices, int slice, float scale, const float* sinks) {
    using namespace q8heads;
    __shared__ __align__(16) unsigned chunks[2 * PLANE + 4];   // keys and values of a chunk, and a pad
    __shared__ __align__(16) float qs[NQ * Q_STRIDE];
    __shared__ float sc[NQ * C];                                // scores, then weights
    __shared__ float most[NQ], total[NQ], keep[NQ];
    __shared__ const u8* hand[Cache::AT_HAND ? Cache::AT_HAND : 1];   // page addresses at hand (Q8Pages::near)

    const int tid = threadIdx.x, warp = tid / WARP, lane = tid % WARP;
    const int kvh = head0 / (heads / kvHeads);
    const unsigned stretch = (((unsigned)count + (unsigned)slices - 1u) / (unsigned)slices + (unsigned)C - 1u) / (unsigned)C * (unsigned)C;
    const unsigned from = (unsigned)min((size_t)count, (size_t)slice * stretch);
    const unsigned until = (unsigned)min((size_t)count, (size_t)from + stretch);
    const size_t stride = (size_t)kvHeads * (D / 32) * 34, head = (size_t)kvh * (D / 32) * 34;

    for (int i = tid; i < NQ * D; i += THREADS) {
        const int r = i / D, d = i % D;
        qs[r * Q_STRIDE + (d / 64) * Q_PIECE + (d % 64)] = q[(size_t)(head0 + r) * D + d];
    }
    if (tid < NQ) { most[tid] = NEG; total[tid] = 0.0f; keep[tid] = 1.0f; }

    // Step 1: a chunk's rows into registers, zeros where the slice has none, then into shared
    // memory. A row of an odd number of words (D = 64) begins on a multiple of 8 bytes or four
    // bytes after one: its words of 8 bytes are those from the first multiple of 8, and the
    // word of 4 that is left is its first or its last; `led` has a bit for each load whose row
    // begins with it.
    uint2 held[LOADS];
    unsigned alone[SINGLES + 1], led = 0u;
    auto fetch = [&](unsigned j0) {
        // Where the chunk's rows are, found before the loads: through a table, the addresses
        // of its pages are at hand in shared memory, so that no load of a row waits for the
        // load of an address (kv_q8_pages.cuh).
        const auto rows = cache.near(j0, from, (unsigned)C, (unsigned)count, hand);
        auto part = [&](unsigned j, int plane) {
            const Q8Planes p = rows.row(j, stride);
            return (plane ? p.v : p.k) + head;
        };
        led = 0u;
        #pragma unroll
        for (int k = 0; k < LOADS; ++k) {
            const int i = tid + k * THREADS, plane = i >= C * ROW_PAIRS, rem = i - plane * C * ROW_PAIRS;
            const int row = rem / ROW_PAIRS, w = rem - row * ROW_PAIRS;
            const unsigned j = j0 + (unsigned)row;
            if (j < until) {
                const u8* p = part(j, plane);
                const unsigned lead = ODD && ((size_t)p & 7) == 4;
                led |= lead << k;
                held[k] = q8_word(p + 4 * lead + 8 * w);
            } else held[k] = make_uint2(0u, 0u);
        }
        #pragma unroll
        for (int k = 0; k < SINGLES; ++k) {
            const int i = tid + k * THREADS, plane = i / C;
            const unsigned j = j0 + (unsigned)(i % C);
            if (j < until) {
                const u8* p = part(j, plane);
                const unsigned lead = ((size_t)p & 7) == 4;
                led |= lead << (LOADS + k);
                alone[k] = q8_single(p + (lead ? 0 : 8 * ROW_PAIRS));
            } else alone[k] = 0u;
        }
    };
    auto place = [&]() {
        #pragma unroll
        for (int k = 0; k < LOADS; ++k) {
            const int i = tid + k * THREADS, plane = i >= C * ROW_PAIRS, rem = i - plane * C * ROW_PAIRS;
            const int row = rem / ROW_PAIRS, w = rem - row * ROW_PAIRS;
            unsigned* to = chunks + plane * PLANE + row * ROW_WORDS + 2 * w;
            if (ODD) {
                to += (led >> k) & 1u;
                to[0] = held[k].x;
                to[1] = held[k].y;
            } else *reinterpret_cast<uint2*>(to) = held[k];
        }
        #pragma unroll
        for (int k = 0; k < SINGLES; ++k) {
            const int i = tid + k * THREADS;
            chunks[i / C * PLANE + i % C * ROW_WORDS + (((led >> (LOADS + k)) & 1u) ? 0 : 2 * ROW_PAIRS)] = alone[k];
        }
    };

    float acc[NQ][4];
    #pragma unroll
    for (int r = 0; r < NQ; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.0f;
    // Step 4's thread: of its set of threads, four channels of block b, the code word at byte
    // 34 b + 2 + 4 i of the row.
    const int set = tid / LANES, vb = tid % LANES / 8, vo = 34 * vb + 2 + 4 * (tid % 8);
    const int vw = vo / 4, vshift = 8 * (vo % 4), vsw = 34 * vb / 4, vsshift = 8 * (34 * vb % 4);

    if (from < until) {
        fetch(from);
        place();
    }
    for (unsigned j0 = from; j0 < until; j0 += (unsigned)C) {
        __syncthreads();
        const bool more = j0 + (unsigned)C < until;
        if (more) fetch(j0 + (unsigned)C);   // into registers, placed after this chunk
        const unsigned* keys = chunks;
        const unsigned* values = chunks + PLANE;
        const float negInf = __int_as_float(0xff800000);
        // Step 2: scores.
        {
            const int pos = tid / PARTS, piece = tid % PARTS;
            const unsigned* row = keys + pos * ROW_WORDS + 17 * piece;
            unsigned w[17];
            #pragma unroll
            for (int i = 0; i < 17; ++i) w[i] = row[i];
            const float sa = q8_half(w[0]), sb = q8_half(w[8] >> 16);
            float fa[32], fb[32];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q8_decode4(__byte_perm(w[i], w[i + 1], 0x5432), fa + 4 * i);
                q8_decode4(w[9 + i], fb + 4 * i);
            }
            const unsigned j = j0 + (unsigned)pos;
            #pragma unroll
            for (int r = 0; r < NQ; ++r) {
                const float* qq = qs + r * Q_STRIDE + piece * Q_PIECE;
                float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 32; i += 4) {
                    const float4 x = *reinterpret_cast<const float4*>(qq + i);
                    const float4 y = *reinterpret_cast<const float4*>(qq + 32 + i);
                    a0 = fmaf(x.x, fa[i], a0); a1 = fmaf(x.y, fa[i + 1], a1);
                    a0 = fmaf(x.z, fa[i + 2], a0); a1 = fmaf(x.w, fa[i + 3], a1);
                    b0 = fmaf(y.x, fb[i], b0); b1 = fmaf(y.y, fb[i + 1], b1);
                    b0 = fmaf(y.z, fb[i + 2], b0); b1 = fmaf(y.w, fb[i + 3], b1);
                }
                float s = sa * (a0 + a1) + sb * (b0 + b1);
                #pragma unroll
                for (int o = 1; o < PARTS; o <<= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                if (piece == 0) sc[r * C + pos] = j < until ? CAPPED(s * scale) : negInf;
            }
        }
        __syncthreads();
        // Step 3: the chunk's softmax, a warp to a query head.
        const unsigned validCount = min((unsigned)C, until - j0);
        const bool hasPrev = j0 > from;
        for (int r = warp; r < NQ; r += THREADS / WARP) {
            float s[PER], top = negInf;
            #pragma unroll
            for (int i = 0; i < PER; ++i) {
                const unsigned idx = (unsigned)(lane + i * WARP);
                s[i] = idx < validCount ? sc[r * C + idx] : negInf;
                top = fmaxf(top, s[i]);
            }
            #pragma unroll
            for (int o = WARP / 2; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
            const float before = most[r], next = hasPrev ? fmaxf(before, top) : top;
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < PER; ++i) {
                const unsigned idx = (unsigned)(lane + i * WARP);
                const float p = idx < validCount ? (s[i] == next ? 1.0f : expf(s[i] - next)) : 0.0f;
                if (idx < (unsigned)C) sc[r * C + idx] = p;
                sum += p;
            }
            #pragma unroll
            for (int o = WARP / 2; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (lane == 0) {
                const float down = hasPrev ? (before == next ? 1.0f : expf(before - next)) : 0.0f;
                total[r] = total[r] * down + sum;
                most[r] = next;
                keep[r] = down;
            }
        }
        __syncthreads();
        // Step 4: values.
        #pragma unroll
        for (int r = 0; r < NQ; ++r) {
            const float down = keep[r];
            acc[r][0] *= down; acc[r][1] *= down; acc[r][2] *= down; acc[r][3] *= down;
        }
        #pragma unroll 4
        for (int p = set * EACH; p < (set + 1) * EACH; ++p) {
            const unsigned* row = values + p * ROW_WORDS;
            const float s = q8_half(row[vsw] >> vsshift);
            float f[4];
            q8_decode4(__funnelshift_r(row[vw], row[vw + 1], vshift), f);
            #pragma unroll
            for (int r = 0; r < NQ; ++r) {
                const float weight = sc[r * C + p] * s;
                acc[r][0] = fmaf(weight, f[0], acc[r][0]); acc[r][1] = fmaf(weight, f[1], acc[r][1]);
                acc[r][2] = fmaf(weight, f[2], acc[r][2]); acc[r][3] = fmaf(weight, f[3], acc[r][3]);
            }
        }
        if (more) {
            __syncthreads();
            place();
        }
    }

    // The sums of the sets of threads, in the order of the sets, for one query head at a time.
    __syncthreads();
    float* red = reinterpret_cast<float*>(chunks);
    const size_t width = (size_t)D + 2;
    #pragma unroll
    for (int r = 0; r < NQ; ++r) {
        *reinterpret_cast<float4*>(red + set * D + 4 * (tid % LANES)) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
        __syncthreads();
        const int h = head0 + r;
        float* base = partial + (size_t)h * slices * width;
        if (slices > 1 && tid == 0) {
            base[slice] = most[r];
            base[slices + slice] = total[r];
        }
        for (int d = tid; d < D; d += THREADS) {
            float v = red[d];
            #pragma unroll
            for (int o = 1; o < SETS; ++o) v += red[o * D + d];
            if (slices == 1) out[(size_t)h * D + d] = sink_div(v, total[r], most[r], sinks, h);
            else base[2 * slices + (size_t)slice * D + d] = v;
        }
        __syncthreads();
    }
}

// Triple-block key-head attention for D = 80 and D = 96: each head spans three 34-byte Q8 blocks
// (102 bytes), shifted onto 8-byte boundaries for coalesced 8-byte loads and stored in 26 words per
// row. For D = 80, an odd key head begins at lane 16 of its first block; qs is zero-padded across
// the 96 channels of the three blocks so scoring is identical for both widths.
template<class Cache>
__device__ __forceinline__ void attend_q8_triple(const float* __restrict__ q, Cache cache, float* __restrict__ out,
        float* __restrict__ partial, int head0, int heads, int kvHeads, int count, int slices, int slice, float scale, const float* sinks) {
    using namespace q8heads;
    __shared__ __align__(16) unsigned chunks[2 * PLANE + 4];
    __shared__ __align__(16) float qs[NQ * Q_STRIDE];
    __shared__ float sc[NQ * C];
    __shared__ float most[NQ], total[NQ], keep[NQ];
    __shared__ const u8* hand[Cache::AT_HAND ? Cache::AT_HAND : 1];

    const int tid = threadIdx.x, warp = tid / WARP, lane = tid % WARP;
    const int kvh = head0 / (heads / kvHeads);
    const unsigned stretch = (((unsigned)count + (unsigned)slices - 1u) / (unsigned)slices + (unsigned)C - 1u) / (unsigned)C * (unsigned)C;
    const unsigned from = (unsigned)min((size_t)count, (size_t)slice * stretch);
    const unsigned until = (unsigned)min((size_t)count, (size_t)from + stretch);

    const size_t rowBlocks = ((size_t)kvHeads * D + WARP - 1) / WARP;
    const size_t stride = rowBlocks * 34;
    const size_t headCol = (size_t)kvh * D;
    const size_t head = (headCol / WARP) * 34;
    const int laneOff = (D == 80) ? (int)(headCol % WARP) : 0;

    for (int i = tid; i < NQ * 96; i += THREADS) {
        const int r = i / 96, e = i % 96;
        const float val = (e >= laneOff && e < laneOff + D) ? q[(size_t)(head0 + r) * D + (e - laneOff)] : 0.0f;
        qs[r * Q_STRIDE + (e / 48) * Q_PIECE + (e % 48)] = val;
    }
    if (tid < NQ) { most[tid] = NEG; total[tid] = 0.0f; keep[tid] = 1.0f; }

    uint2 held[LOADS];
    unsigned short tail16[3];
    unsigned led = 0u;
    auto fetch = [&](unsigned j0) {
        const auto rows = cache.near(j0, from, (unsigned)C, (unsigned)count, hand);
        auto part = [&](unsigned j, int plane) {
            const Q8Planes p = rows.row(j, stride);
            return (plane ? p.v : p.k) + head;
        };
        led = 0u;
        #pragma unroll
        for (int k = 0; k < LOADS; ++k) {
            const int i = tid + k * THREADS, plane = i >= C * ROW_PAIRS, rem = i - plane * C * ROW_PAIRS;
            const int row = rem / ROW_PAIRS, w = rem - row * ROW_PAIRS;
            const unsigned j = j0 + (unsigned)row;
            if (j < until) {
                const u8* p = part(j, plane);
                const unsigned lb = (((size_t)p & 1) == 0) ? ((8u - ((unsigned)(size_t)p & 7u)) & 7u) : 0u;
                led |= (lb >> 1) << (2 * k);
                held[k] = q8_word(p + lb + 8 * w);
            } else held[k] = make_uint2(0u, 0u);
        }
        const int tPlane = tid / C, tRow = tid % C;
        const unsigned tj = j0 + (unsigned)tRow;
        if (tj < until) {
            const u8* p = part(tj, tPlane);
            const unsigned lb = (((size_t)p & 1) == 0) ? ((8u - ((unsigned)(size_t)p & 7u)) & 7u) : 0u;
            const unsigned lh = lb >> 1;
            led |= lh << (2 * LOADS);
            #pragma unroll
            for (unsigned m = 0; m < 3; ++m) {
                const unsigned pos16 = m < lh ? m : (48u + m);
                tail16[m] = q8_u16(p + 2 * pos16);
            }
        } else tail16[0] = tail16[1] = tail16[2] = 0u;
    };
    auto place = [&]() {
        #pragma unroll
        for (int k = 0; k < LOADS; ++k) {
            const int i = tid + k * THREADS, plane = i >= C * ROW_PAIRS, rem = i - plane * C * ROW_PAIRS;
            const int row = rem / ROW_PAIRS, w = rem - row * ROW_PAIRS;
            const unsigned lh = (led >> (2 * k)) & 3u;
            unsigned short* to16 = reinterpret_cast<unsigned short*>(chunks + plane * PLANE + row * ROW_WORDS) + lh + 4 * w;
            to16[0] = (unsigned short)(held[k].x & 0xffffu);
            to16[1] = (unsigned short)(held[k].x >> 16);
            to16[2] = (unsigned short)(held[k].y & 0xffffu);
            to16[3] = (unsigned short)(held[k].y >> 16);
        }
        const int tPlane = tid / C, tRow = tid % C;
        const unsigned lh = (led >> (2 * LOADS)) & 3u;
        unsigned short* to16 = reinterpret_cast<unsigned short*>(chunks + tPlane * PLANE + tRow * ROW_WORDS);
        #pragma unroll
        for (unsigned m = 0; m < 3; ++m) {
            const unsigned pos16 = m < lh ? m : (48u + m);
            to16[pos16] = tail16[m];
        }
        to16[51] = 0u;
    };

    float acc[NQ][4];
    #pragma unroll
    for (int r = 0; r < NQ; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.0f;

    const int set = tid / LANES, vl = tid % LANES;
    const bool vActive = vl < D / 4;
    const int ch = vActive ? (laneOff + 4 * vl) : 0;
    const int vb = ch / 32, vo = 34 * vb + 2 + (ch % 32);
    const int vw = vo / 4, vshift = 8 * (vo % 4), vsw = 34 * vb / 4, vsshift = 8 * (34 * vb % 4);
    const float negInf = __int_as_float(0xff800000);

    if (from < until) { fetch(from); place(); }
    for (unsigned j0 = from; j0 < until; j0 += (unsigned)C) {
        __syncthreads();
        const bool more = j0 + (unsigned)C < until;
        if (more) fetch(j0 + (unsigned)C);
        const unsigned* keys = chunks;
        const unsigned* values = chunks + PLANE;
        {
            const int pos = tid / PARTS, piece = tid % PARTS;
            const unsigned* row = keys + pos * ROW_WORDS;
            float s0, s1;
            float f[48];
            if (piece == 0) {
                unsigned w[13];
                #pragma unroll
                for (int i = 0; i < 13; ++i) w[i] = row[i];
                s0 = q8_half(w[0]);
                s1 = q8_half(w[8] >> 16);
                #pragma unroll
                for (int i = 0; i < 8; ++i) q8_decode4(__byte_perm(w[i], w[i + 1], 0x5432), f + 4 * i);
                #pragma unroll
                for (int i = 0; i < 4; ++i) q8_decode4(w[9 + i], f + 32 + 4 * i);
            } else {
                s0 = q8_half(row[8] >> 16);
                unsigned w[13];
                #pragma unroll
                for (int i = 0; i < 13; ++i) w[i] = row[13 + i];
                s1 = q8_half(w[4]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) q8_decode4(w[i], f + 4 * i);
                #pragma unroll
                for (int i = 0; i < 8; ++i) q8_decode4(__byte_perm(w[4 + i], w[5 + i], 0x5432), f + 16 + 4 * i);
            }
            const unsigned j = j0 + (unsigned)pos;
            #pragma unroll
            for (int r = 0; r < NQ; ++r) {
                const float* qq = qs + r * Q_STRIDE + piece * Q_PIECE;
                float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
                if (piece == 0) {
                    #pragma unroll
                    for (int i = 0; i < 32; i += 4) {
                        const float4 x = *reinterpret_cast<const float4*>(qq + i);
                        a0 = fmaf(x.x, f[i], a0); a1 = fmaf(x.y, f[i + 1], a1);
                        a0 = fmaf(x.z, f[i + 2], a0); a1 = fmaf(x.w, f[i + 3], a1);
                    }
                    #pragma unroll
                    for (int i = 0; i < 16; i += 4) {
                        const float4 y = *reinterpret_cast<const float4*>(qq + 32 + i);
                        b0 = fmaf(y.x, f[32 + i], b0); b1 = fmaf(y.y, f[32 + i + 1], b1);
                        b0 = fmaf(y.z, f[32 + i + 2], b0); b1 = fmaf(y.w, f[32 + i + 3], b1);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 16; i += 4) {
                        const float4 x = *reinterpret_cast<const float4*>(qq + i);
                        a0 = fmaf(x.x, f[i], a0); a1 = fmaf(x.y, f[i + 1], a1);
                        a0 = fmaf(x.z, f[i + 2], a0); a1 = fmaf(x.w, f[i + 3], a1);
                    }
                    #pragma unroll
                    for (int i = 0; i < 32; i += 4) {
                        const float4 y = *reinterpret_cast<const float4*>(qq + 16 + i);
                        b0 = fmaf(y.x, f[16 + i], b0); b1 = fmaf(y.y, f[16 + i + 1], b1);
                        b0 = fmaf(y.z, f[16 + i + 2], b0); b1 = fmaf(y.w, f[16 + i + 3], b1);
                    }
                }
                float s = s0 * (a0 + a1) + s1 * (b0 + b1);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                if (piece == 0) sc[r * C + pos] = j < until ? CAPPED(s * scale) : negInf;
            }
        }
        __syncthreads();
        const unsigned validCount = min((unsigned)C, until - j0);
        const bool hasPrev = j0 > from;
        for (int r = warp; r < NQ; r += THREADS / WARP) {
            float s[PER], top = negInf;
            #pragma unroll
            for (int i = 0; i < PER; ++i) {
                const unsigned idx = (unsigned)(lane + i * WARP);
                s[i] = idx < validCount ? sc[r * C + idx] : negInf;
                top = fmaxf(top, s[i]);
            }
            #pragma unroll
            for (int o = WARP / 2; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
            const float before = most[r], next = hasPrev ? fmaxf(before, top) : top;
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < PER; ++i) {
                const unsigned idx = (unsigned)(lane + i * WARP);
                const float p = idx < validCount ? (s[i] == next ? 1.0f : expf(s[i] - next)) : 0.0f;
                if (idx < (unsigned)C) sc[r * C + idx] = p;
                sum += p;
            }
            #pragma unroll
            for (int o = WARP / 2; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (lane == 0) {
                const float down = hasPrev ? (before == next ? 1.0f : expf(before - next)) : 0.0f;
                total[r] = total[r] * down + sum;
                most[r] = next;
                keep[r] = down;
            }
        }
        __syncthreads();
        if (vActive) {
            #pragma unroll
            for (int r = 0; r < NQ; ++r) {
                const float down = keep[r];
                acc[r][0] *= down; acc[r][1] *= down; acc[r][2] *= down; acc[r][3] *= down;
            }
            #pragma unroll 4
            for (int p = set * EACH; p < (set + 1) * EACH; ++p) {
                const unsigned* row = values + p * ROW_WORDS;
                const float s = q8_half(row[vsw] >> vsshift);
                float f[4];
                q8_decode4(__funnelshift_r(row[vw], row[vw + 1], vshift), f);
                #pragma unroll
                for (int r = 0; r < NQ; ++r) {
                    const float weight = sc[r * C + p] * s;
                    acc[r][0] = fmaf(weight, f[0], acc[r][0]); acc[r][1] = fmaf(weight, f[1], acc[r][1]);
                    acc[r][2] = fmaf(weight, f[2], acc[r][2]); acc[r][3] = fmaf(weight, f[3], acc[r][3]);
                }
            }
        }
        if (more) { __syncthreads(); place(); }
    }

    __syncthreads();
    float* red = reinterpret_cast<float*>(chunks);
    const size_t width = (size_t)D + 2;
    #pragma unroll
    for (int r = 0; r < NQ; ++r) {
        if (vActive) *reinterpret_cast<float4*>(red + set * D + 4 * vl) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
        __syncthreads();
        const int h = head0 + r;
        float* base = partial + (size_t)h * slices * width;
        if (slices > 1 && tid == 0) {
            base[slice] = most[r];
            base[slices + slice] = total[r];
        }
        for (int d = tid; d < D; d += THREADS) {
            float v = red[d];
            #pragma unroll
            for (int o = 1; o < SETS; ++o) v += red[o * D + d];
            if (slices == 1) out[(size_t)h * D + d] = sink_div(v, total[r], most[r], sinks, h);
            else base[2 * slices + (size_t)slice * D + d] = v;
        }
        __syncthreads();
    }
}

// The ring of one sequence; the arguments as attend_kv_q8_d128's.
extern "C" __global__ void __launch_bounds__(128) attend_kv_q8_heads(const float* q, const u8* keys, const u8* values,
        float* out, float* partial, int heads, int kvHeads, unsigned firstSlot, unsigned capacity, int count, float scale, const float* sinks) {
    if constexpr (q8heads::TRIPLE)
        attend_q8_triple(q, Q8Ring{{keys, values}, firstSlot, capacity}, out, partial, blockIdx.x * Q8_HEADS,
                         heads, kvHeads, count, gridDim.y, blockIdx.y, scale, sinks);
    else
        attend_q8_heads(q, Q8Ring{{keys, values}, firstSlot, capacity}, out, partial, blockIdx.x * Q8_HEADS,
                        heads, kvHeads, count, gridDim.y, blockIdx.y, scale, sinks);
}

// A row of separate sequences each, through their page tables; the arguments as
// attend_paged_kv_q8's, each row's positions split by this kernel's chunk, which
// merge_paged_kv_q8 is told when it joins the slices.
//
// The slices of a launch are counted for the blocks a multiprocessor holds of the entry above
// (Kernels.q8Read), and a compiler gives the two entries different numbers of registers for
// some targets (sm_75, 2 query heads on a key head of 256: 164 above, 214 here, which is two
// blocks a multiprocessor against three). Where this entry would hold fewer, the module is
// compiled once more with -DQ8_PAGED_BLOCKS=n, the blocks the other holds: the least this
// one has to (168 registers then, nothing spilled).
#ifdef Q8_PAGED_BLOCKS
#define Q8_PAGED_BOUNDS __launch_bounds__(128, Q8_PAGED_BLOCKS)
#else
#define Q8_PAGED_BOUNDS __launch_bounds__(128)
#endif
extern "C" __global__ void Q8_PAGED_BOUNDS attend_paged_kv_q8_heads(const float* q, float* out, const PagedRowPlace* slots,
        float* partial, int heads, int kvHeads, unsigned window, size_t kOffset, size_t vOffset, float scale, const float* sinks) {
    const int parts = heads / Q8_HEADS;
    const unsigned row = blockIdx.x / parts;
    const int head0 = blockIdx.x % parts * Q8_HEADS;
    const PagedRowPlace place = slots[row];
    const unsigned count = q8_visible(place, window), slices = q8_slices(count, q8heads::C, gridDim.y);
    if (blockIdx.y >= slices) return;
    const size_t firstHead = (size_t)row * heads;
    const unsigned first = (unsigned)place.pos + 1 - count;
    if (slices > 1) partial += firstHead * gridDim.y * (q8heads::D + 2);
    if constexpr (q8heads::TRIPLE)
        attend_q8_triple(q + firstHead * q8heads::D, Q8Pages{place.pages, kOffset, vOffset, first}, out + firstHead * q8heads::D,
                         partial, head0, heads, kvHeads, (int)count, (int)slices, (int)blockIdx.y, scale, sinks);
    else
        attend_q8_heads(q + firstHead * q8heads::D, Q8Pages{place.pages, kOffset, vOffset, first}, out + firstHead * q8heads::D,
                        partial, head0, heads, kvHeads, (int)count, (int)slices, (int)blockIdx.y, scale, sinks);
}
