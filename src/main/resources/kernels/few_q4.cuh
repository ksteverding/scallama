// C (16 x 8, int32) += A (16 x K, int8, by rows) * B (K x 8, int8, by columns), for one warp.
// Lane l with g = l / 4, t = l % 4 holds, of the first 16 columns,
//   a[0]: A[g][4t .. 4t+3]      a[1]: A[g+8][4t .. 4t+3]       b[0]: B[4t .. 4t+3][g]
//   c[0]: C[g][2t]   c[1]: C[g][2t+1]   c[2]: C[g+8][2t]   c[3]: C[g+8][2t+1]
// and for K = 32 the same of columns 16 .. 31 in a[2], a[3] and b[1].
__device__ __forceinline__ void mma_k32(int* c, const int* a, const int* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// ---------------------------------------------------------------------------------------------
// A few input rows: up to 8, 16 or 32, with a warp to 16 weight rows.
//
// The row-wise kernels of kernels.cu multiply every weight once for each input row, and from
// five or six rows on that is what a product costs: eight requests decoded together took 2.6
// times as long a step as one. Here one `mma` multiplies 16 weight rows by 8 input rows, so a
// product costs little more than reading the weights whatever the number of rows, and it is
// bound by how they are read. Nothing is copied to shared memory and no block waits for
// another: every lane loads what it multiplies.
//
// A tile is 16 weight rows. Lane l of a warp, with g = l / 4 and t = l % 4, holds what the
// instruction wants of it (see `mma_k32`): of weight rows g and g + 8 and of input row g a
// share of the columns, and the sums of its two weight rows with inputs 2t and 2t + 1. So
// every lane writes four results and nothing has to be added up across a warp. `shared` warps
// split the steps of a tile round-robin and reduce through shared memory. A single warp
// processing a wide row would wait for each load in turn.
//
//   grid = ceil(tiles / (8 / shared)), block = 256 threads, tiles = ceil(rows / 16)
//
// More than eight input rows are NT tiles of eight (`*_many`, NT = 2 or 4): the operands of
// the weights are made once and used for every tile of inputs, so the weights are read once
// for sixteen or thirty-two rows as well, and what grows is the arithmetic. That pays where
// the matrices are small: there a batch of sixteen rows through cuBLAS is mostly the call.
//
// A launch of the integer kernels takes up to three matrices of one format and width, as
// the row-wise kernels do and with the same arguments but for the number of input rows
// (`FEW_ENTRY`); `block` is a block's number among those of its matrix. The results are
// those of the row-wise kernels, summed in another order.
// ---------------------------------------------------------------------------------------------

#define FEW_WARPS 8

#define FEW_PROLOGUE(NT)                                                                     \
    __shared__ float parts[FEW_WARPS * 4 * (NT) * WARP];                                     \
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3; \
    const int r0 = (block * (blockDim.x / WARP / shared) + warp / shared) * 16;              \
    const bool live = r0 < rows;                                                             \
    const int rA = min(r0 + g, rows - 1), rB = min(r0 + g + 8, rows - 1);                    \
    float acc[NT][4];                                                                        \
    for (int k = 0; k < (NT); k++)                                                           \
        for (int i = 0; i < 4; i++) acc[k][i] = 0.0f;

// The warps of a tile add up, lane by lane, and every lane writes its four sums of each
// tile of inputs.
#define FEW_EPILOGUE(NT)                                                                     \
    if (shared > 1) {                                                                        \
        for (int k = 0; k < (NT); k++)                                                       \
            for (int i = 0; i < 4; i++) parts[((warp * (NT) + k) * 4 + i) * WARP + lane] = acc[k][i]; \
        __syncthreads();                                                                     \
        if (warp % shared != 0) return;                                                      \
        for (int k = 0; k < (NT); k++)                                                       \
            for (int i = 0; i < 4; i++) {                                                    \
                float v = 0.0f;                                                              \
                for (int o = 0; o < shared; o++) v += parts[(((warp + o) * (NT) + k) * 4 + i) * WARP + lane]; \
                acc[k][i] = v;                                                               \
            }                                                                                \
    }                                                                                        \
    if (!live) return;                                                                       \
    for (int k = 0; k < (NT); k++)                                                           \
        for (int i = 0; i < 4; i++) {                                                        \
            const int r = r0 + g + 8 * (i / 2), in = 8 * k + 2 * t + (i % 2);                \
            if (r < rows && in < n) {                                                        \
                float* out = y + (size_t)in * rows + r;                                      \
                *out = adding ? *out + acc[k][i] : acc[k][i];                                \
            }                                                                                \
        }

// The scale and the minimum of sub-block j of a Q4_K block whose first 16 bytes are `h`.
__device__ __forceinline__ void q4_k_scales(const uint4& h, int j, float& sc, float& m) {
    const int low = 8 * (j & 3);
    if (j < 4) {
        sc = (float)((h.y >> low) & 63u);
        m = (float)((h.z >> low) & 63u);
    } else {
        sc = (float)(((h.w >> low) & 0xFu) | (((h.y >> (low + 6)) & 3u) << 4));
        m = (float)(((h.w >> (low + 4)) & 0xFu) | (((h.z >> (low + 6)) & 3u) << 4));
    }
}

__device__ __forceinline__ uint4 q4_input(const short* x, bool has) {
    return has ? *reinterpret_cast<const uint4*>(x) : make_uint4(0, 0, 0, 0);
}

// A signed 16-bit code equals 256 times its signed high byte plus
// its unsigned low byte. Both products use the same weight fragment.
// Even 32 * 15 * 32767 fits exactly in float after recombination.
__device__ __forceinline__ void q4_mma(int* c, const int* a, uint4 x) {
    const int hi[2] = {(int)__byte_perm(x.x, x.y, 0x7531), (int)__byte_perm(x.z, x.w, 0x7531)};
    const int lo[2] = {(int)__byte_perm(x.x, x.y, 0x6420), (int)__byte_perm(x.z, x.w, 0x6420)};
    int h[4] = {};
    mma_k32(h, a, hi);
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo[0]), "r"(lo[1]));
    for (int i = 0; i < 4; i++) c[i] += 256 * h[i];
}

// Aligned 32-bit word load from an arbitrarily aligned weight address; WeightUpload pads
// every weight tensor by 16 bytes so reading the following word stays inside the allocation.
__device__ __forceinline__ unsigned load32_any_wide(const u8* p) {
    const size_t at = (size_t)p;
    const unsigned sh = (unsigned)(at & 3u) * 8u;
    const unsigned* a = reinterpret_cast<const unsigned*>(at & ~(size_t)3);
    const unsigned u0 = a[0];
    return sh ? __funnelshift_r(u0, a[1], sh) : u0;
}

// Q4_0 with 16-bit inputs. Four packed bytes give four weights from each
// half of the block. All blocks have the same alignment modulo two; hoist that
// check outside the loop so the common 2-byte-aligned case avoids byte-load
// predication on every scale and weight word.
template<int NT>
__device__ __forceinline__ void few_q4_0_wide(const u8* w, const short* xq, const float* xd, const float*,
                                              float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    FEW_PROLOGUE(NT)
    const int nb = cols / 32;
    const bool odd = (size_t)w & 1;
    auto run = [&](auto odd_tag) {
        constexpr bool ODD = decltype(odd_tag)::value;
        for (int ib = warp % shared; live && ib < nb; ib += shared) {
            const u8* A = w + ((size_t)rA * nb + ib) * 18;
            const u8* B = w + ((size_t)rB * nb + ib) * 18;
            const float dA = ODD ? __half2float(__ushort_as_half((unsigned short)(A[0] | (A[1] << 8))))
                                 : __half2float(*reinterpret_cast<const __half*>(A));
            const float dB = ODD ? __half2float(__ushort_as_half((unsigned short)(B[0] | (B[1] << 8))))
                                 : __half2float(*reinterpret_cast<const __half*>(B));
            const unsigned u = load32_any_wide(A + 2 + 4 * t), v = load32_any_wide(B + 2 + 4 * t);
            const int a[4] = {(int)q4_0_word_packed(u, 0), (int)q4_0_word_packed(v, 0),
                              (int)q4_0_word_packed(u, 4), (int)q4_0_word_packed(v, 4)};
            #pragma unroll
            for (int k = 0; k < NT; ++k) {
                const int in = min(8 * k + g, n - 1), i = min(8 * k + 2 * t, n - 1), j = min(8 * k + 2 * t + 1, n - 1);
                const int2* x = reinterpret_cast<const int2*>(xq + (size_t)in * cols + ib * 32) + t;
                int c[4] = {};
                q4_mma(c, a, make_uint4(x[0].x, x[0].y, x[4].x, x[4].y));
                const float d0 = xd[(size_t)i * nb + ib], d1 = xd[(size_t)j * nb + ib];
                acc[k][0] = fmaf(dA * (float)c[0], d0, acc[k][0]);
                acc[k][1] = fmaf(dA * (float)c[1], d1, acc[k][1]);
                acc[k][2] = fmaf(dB * (float)c[2], d0, acc[k][2]);
                acc[k][3] = fmaf(dB * (float)c[3], d1, acc[k][3]);
            }
        }
    };
    struct OddF { enum { value = 0 }; };
    struct OddT { enum { value = 1 }; };
    if (!odd) run(OddF{}); else run(OddT{});
    FEW_EPILOGUE(NT)
}

// Q4_K and Q5_K with 8-bit inputs. Load each eight codes as one word and split it here.
// Even an inlined helper changed the load order of the grouped two-tile product on sm_86.
// The 16-bit Q4_K entries have their own load order in few_q4_wide.cuh.
//
// Of each 32 bytes (two sub-blocks, one in the low and one in the high nibbles)
// a lane has the bytes 8t .. 8t+7 of its two rows: the columns of a sub-block in an order of its
// own, which is the same for the weights and the inputs. The warps of a tile take its blocks
// of 256 columns in turn.
template <bool Q5 = false>
__device__ __forceinline__ void few_q4_k(const u8* w, const s8* xq, const float* xd, const float* xs, float* y, int rows, int cols,
                                         int n, bool adding, int shared, int block) {
    FEW_PROLOGUE(1)
    const bool has = g < n;
    typedef unsigned long long u64;
    constexpr int BLK = Q5 ? 176 : 144, QOFF = Q5 ? 48 : 16;
    const int nb = cols / 256, groups = cols / 32;
    const u8* rowA = w + (size_t)rA * nb * BLK;
    const u8* rowB = w + (size_t)rB * nb * BLK;
    const s8* x = xq + (size_t)(has ? g : 0) * cols + 8 * t;
    const float* d0 = xd + (size_t)min(2 * t, n - 1) * groups;
    const float* d1 = xd + (size_t)min(2 * t + 1, n - 1) * groups;
    const float* s0 = xs + (size_t)min(2 * t, n - 1) * groups;
    const float* s1 = xs + (size_t)min(2 * t + 1, n - 1) * groups;
    const unsigned M = 0x0F0F0F0Fu, H = 0x01010101u;
    for (int ib = warp % shared; live && ib < nb; ib += shared) {
        const u8* bA = rowA + (size_t)ib * BLK;
        const u8* bB = rowB + (size_t)ib * BLK;
        const uint4 hA = *reinterpret_cast<const uint4*>(bA);
        const uint4 hB = *reinterpret_cast<const uint4*>(bB);
        [[maybe_unused]] const u64 qhA = Q5 ? *reinterpret_cast<const u64*>(bA + 16 + 8 * t) : 0ull;
        [[maybe_unused]] const u64 qhB = Q5 ? *reinterpret_cast<const u64*>(bB + 16 + 8 * t) : 0ull;
        [[maybe_unused]] const unsigned qhal = (unsigned)qhA, qhah = (unsigned)(qhA >> 32), qhbl = (unsigned)qhB, qhbh = (unsigned)(qhB >> 32);
        const float dA = __half2float(__ushort_as_half((unsigned short)(hA.x & 0xFFFF))), mA = __half2float(__ushort_as_half((unsigned short)(hA.x >> 16)));
        const float dB = __half2float(__ushort_as_half((unsigned short)(hB.x & 0xFFFF))), mB = __half2float(__ushort_as_half((unsigned short)(hB.x >> 16)));
        const float4 xd0a = *reinterpret_cast<const float4*>(d0 + 8 * ib), xd0b = *reinterpret_cast<const float4*>(d0 + 8 * ib + 4);
        const float4 xd1a = *reinterpret_cast<const float4*>(d1 + 8 * ib), xd1b = *reinterpret_cast<const float4*>(d1 + 8 * ib + 4);
        const float4 xs0a = *reinterpret_cast<const float4*>(s0 + 8 * ib), xs0b = *reinterpret_cast<const float4*>(s0 + 8 * ib + 4);
        const float4 xs1a = *reinterpret_cast<const float4*>(s1 + 8 * ib), xs1b = *reinterpret_cast<const float4*>(s1 + 8 * ib + 4);
        const float e0[8] = {xd0a.x, xd0a.y, xd0a.z, xd0a.w, xd0b.x, xd0b.y, xd0b.z, xd0b.w};
        const float e1[8] = {xd1a.x, xd1a.y, xd1a.z, xd1a.w, xd1b.x, xd1b.y, xd1b.z, xd1b.w};
        const float u0[8] = {xs0a.x, xs0a.y, xs0a.z, xs0a.w, xs0b.x, xs0b.y, xs0b.z, xs0b.w};
        const float u1[8] = {xs1a.x, xs1a.y, xs1a.z, xs1a.w, xs1b.x, xs1b.y, xs1b.z, xs1b.w};
        for (int p = 0; p < 4; p++) {
            const u64 qa = *reinterpret_cast<const u64*>(bA + QOFF + 32 * p + 8 * t);
            const u64 qb = *reinterpret_cast<const u64*>(bB + QOFF + 32 * p + 8 * t);
            const u64 xa = has ? *reinterpret_cast<const u64*>(x + 256 * ib + 64 * p) : 0ull;
            const u64 xb = has ? *reinterpret_cast<const u64*>(x + 256 * ib + 64 * p + 32) : 0ull;
            const unsigned al = (unsigned)qa, ah = (unsigned)(qa >> 32), bl = (unsigned)qb, bh = (unsigned)(qb >> 32);
            for (int half = 0; half < 2; half++) {
                const int j = 2 * p + half, sh = 4 * half;
                float scA, mnA, scB, mnB;
                q4_k_scales(hA, j, scA, mnA);
                q4_k_scales(hB, j, scB, mnB);
                const int a[4] = {
                    (int)(((al >> sh) & M) | (Q5 ? (((qhal >> j) & H) << 4) : 0u)),
                    (int)(((bl >> sh) & M) | (Q5 ? (((qhbl >> j) & H) << 4) : 0u)),
                    (int)(((ah >> sh) & M) | (Q5 ? (((qhah >> j) & H) << 4) : 0u)),
                    (int)(((bh >> sh) & M) | (Q5 ? (((qhbh >> j) & H) << 4) : 0u))
                };
                const u64 xv = half ? xb : xa;
                const int b[2] = {(int)(unsigned)xv, (int)(unsigned)(xv >> 32)};
                int c[4] = {0, 0, 0, 0};
                mma_k32(c, a, b);
                const float fA = dA * scA, oA = mA * mnA, fB = dB * scB, oB = mB * mnB;
                acc[0][0] += fA * (float)c[0] * e0[j] - oA * u0[j];
                acc[0][1] += fA * (float)c[1] * e1[j] - oA * u1[j];
                acc[0][2] += fB * (float)c[2] * e0[j] - oB * u0[j];
                acc[0][3] += fB * (float)c[3] * e1[j] - oB * u1[j];
            }
        }
    }
    FEW_EPILOGUE(1)
}

// The same for NT tiles of eight input rows. The scales of the inputs are loaded for a pair
// of sub-blocks at a time: held for a whole block and every tile, they would be the
// registers of a thread.
template <int NT, bool Q5 = false>
__device__ __forceinline__ void few_q4_k_many(const u8* w, const s8* xq, const float* xd, const float* xs, float* y, int rows, int cols,
                                              int n, bool adding, int shared, int block) {
    FEW_PROLOGUE(NT)
    typedef unsigned long long u64;
    constexpr int BLK = Q5 ? 176 : 144, QOFF = Q5 ? 48 : 16;
    const int nb = cols / 256, groups = cols / 32;
    const u8* rowA = w + (size_t)rA * nb * BLK;
    const u8* rowB = w + (size_t)rB * nb * BLK;
    const unsigned M = 0x0F0F0F0Fu, H = 0x01010101u;
    for (int ib = warp % shared; live && ib < nb; ib += shared) {
        const u8* bA = rowA + (size_t)ib * BLK;
        const u8* bB = rowB + (size_t)ib * BLK;
        const uint4 hA = *reinterpret_cast<const uint4*>(bA);
        const uint4 hB = *reinterpret_cast<const uint4*>(bB);
        [[maybe_unused]] const u64 qhA = Q5 ? *reinterpret_cast<const u64*>(bA + 16 + 8 * t) : 0ull;
        [[maybe_unused]] const u64 qhB = Q5 ? *reinterpret_cast<const u64*>(bB + 16 + 8 * t) : 0ull;
        [[maybe_unused]] const unsigned qhal = (unsigned)qhA, qhah = (unsigned)(qhA >> 32), qhbl = (unsigned)qhB, qhbh = (unsigned)(qhB >> 32);
        const float dA = __half2float(__ushort_as_half((unsigned short)(hA.x & 0xFFFF))), mA = __half2float(__ushort_as_half((unsigned short)(hA.x >> 16)));
        const float dB = __half2float(__ushort_as_half((unsigned short)(hB.x & 0xFFFF))), mB = __half2float(__ushort_as_half((unsigned short)(hB.x >> 16)));
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            const u64 qa = *reinterpret_cast<const u64*>(bA + QOFF + 32 * p + 8 * t);
            const u64 qb = *reinterpret_cast<const u64*>(bB + QOFF + 32 * p + 8 * t);
            const unsigned al = (unsigned)qa, ah = (unsigned)(qa >> 32), bl = (unsigned)qb, bh = (unsigned)(qb >> 32);
            const int sh0 = 2 * p, sh1 = 2 * p + 1;
            const int a0[4] = {
                (int)((al & M) | (Q5 ? (((qhal >> sh0) & H) << 4) : 0u)),
                (int)((bl & M) | (Q5 ? (((qhbl >> sh0) & H) << 4) : 0u)),
                (int)((ah & M) | (Q5 ? (((qhah >> sh0) & H) << 4) : 0u)),
                (int)((bh & M) | (Q5 ? (((qhbh >> sh0) & H) << 4) : 0u))
            };
            const int a1[4] = {
                (int)(((al >> 4) & M) | (Q5 ? (((qhal >> sh1) & H) << 4) : 0u)),
                (int)(((bl >> 4) & M) | (Q5 ? (((qhbl >> sh1) & H) << 4) : 0u)),
                (int)(((ah >> 4) & M) | (Q5 ? (((qhah >> sh1) & H) << 4) : 0u)),
                (int)(((bh >> 4) & M) | (Q5 ? (((qhbh >> sh1) & H) << 4) : 0u))
            };
            const int G = 8 * ib + 2 * p;
            float scA0, mnA0, scB0, mnB0, scA1, mnA1, scB1, mnB1;
            q4_k_scales(hA, 2 * p, scA0, mnA0);
            q4_k_scales(hB, 2 * p, scB0, mnB0);
            q4_k_scales(hA, 2 * p + 1, scA1, mnA1);
            q4_k_scales(hB, 2 * p + 1, scB1, mnB1);
            const float fA0 = dA * scA0, oA0 = mA * mnA0, fB0 = dB * scB0, oB0 = mB * mnB0;
            const float fA1 = dA * scA1, oA1 = mA * mnA1, fB1 = dB * scB1, oB1 = mB * mnB1;
            #pragma unroll
            for (int k = 0; k < NT; k++) {
                if (8 * k >= n) break; // a tile of inputs that the batch does not have
                const int in = 8 * k + g, i0 = min(8 * k + 2 * t, n - 1), i1 = min(8 * k + 2 * t + 1, n - 1);
                const bool has = in < n;
                const s8* x = xq + (size_t)(has ? in : 0) * cols + 8 * t + 32 * G;
                const u64 xa = has ? *reinterpret_cast<const u64*>(x) : 0ull;
                const u64 xb = has ? *reinterpret_cast<const u64*>(x + 32) : 0ull;
                const float2 e0 = *reinterpret_cast<const float2*>(xd + (size_t)i0 * groups + G), e1 = *reinterpret_cast<const float2*>(xd + (size_t)i1 * groups + G);
                const float2 u0 = *reinterpret_cast<const float2*>(xs + (size_t)i0 * groups + G), u1 = *reinterpret_cast<const float2*>(xs + (size_t)i1 * groups + G);
                const int b0[2] = {(int)(unsigned)xa, (int)(unsigned)(xa >> 32)};
                const int b1[2] = {(int)(unsigned)xb, (int)(unsigned)(xb >> 32)};
                int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
                mma_k32(c0, a0, b0);
                mma_k32(c1, a1, b1);
                acc[k][0] = fmaf(fA1 * (float)c1[0], e0.y, fmaf(-oA1, u0.y, fmaf(fA0 * (float)c0[0], e0.x, fmaf(-oA0, u0.x, acc[k][0]))));
                acc[k][1] = fmaf(fA1 * (float)c1[1], e1.y, fmaf(-oA1, u1.y, fmaf(fA0 * (float)c0[1], e1.x, fmaf(-oA0, u1.x, acc[k][1]))));
                acc[k][2] = fmaf(fB1 * (float)c1[2], e0.y, fmaf(-oB1, u0.y, fmaf(fB0 * (float)c0[2], e0.x, fmaf(-oB0, u0.x, acc[k][2]))));
                acc[k][3] = fmaf(fB1 * (float)c1[3], e1.y, fmaf(-oB1, u1.y, fmaf(fB0 * (float)c0[3], e1.x, fmaf(-oB0, u1.x, acc[k][3]))));
            }
        }
    }
    FEW_EPILOGUE(NT)
}

// One entry point for a format and a number of input rows: up to three matrices, the first
// `blocks0` blocks of the grid the first matrix's, the next `blocks1` the second's, the rest
// the third's. Each block row covers TILE inputs. Zero means the launch has just one block
// row and n is already the input count. Keep in step with RowProducts.launch.
// BOUNDS is empty or a `__launch_bounds__` for the entry (FEW_TWO_BLOCKS).
#define FEW_ENTRY_AS(NAME, BODY, CODE, TILE) FEW_ENTRY_BOUNDED(NAME, BODY, CODE, TILE, )
#define FEW_ENTRY_BOUNDED(NAME, BODY, CODE, TILE, BOUNDS)                                                \
    extern "C" __global__ void BOUNDS NAME(                                                              \
            const u8* w0, const u8* w1, const u8* w2, float* y0, float* y1, float* y2,                   \
            int rows0, int rows1, int rows2, int blocks0, int blocks1,                                   \
            const CODE* xq, const float* xd, const float* xs, int cols, int n, int adding, int shared) { \
        const int b = blockIdx.x;                                                                        \
        const bool second = b >= blocks0, third = b >= blocks0 + blocks1;                                \
        const int height = third ? rows2 : second ? rows1 : rows0;                                        \
        const int first = (TILE) * blockIdx.y;                                                            \
        const int inputs = (TILE) ? min(TILE, n - first) : n;                                           \
        const size_t base = (size_t)first * cols;                                                         \
        float* out = (third ? y2 : second ? y1 : y0) + (size_t)first * height;                            \
        BODY(third ? w2 : second ? w1 : w0, xq + base, xd + base / WARP, xs + base / WARP, out,           \
             height, cols, inputs, adding != 0, shared,                                                   \
             b - (third ? blocks0 + blocks1 : second ? blocks0 : 0));                                     \
    }
