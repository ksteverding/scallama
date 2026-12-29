// The products of a batch with the experts its rows chose, on the tensor cores in float16: a block of
// 256 threads multiplies 128 weight rows of one expert by a tile of up to 32, 64 or 128 of its input
// rows. The weights are decoded in shared memory, 64 columns at a time, while the inputs of the next
// 64 are sent for. That is what q4_half_tiles does with a dense matrix. The integer tiles of
// few_q4.cuh spend most of their time on the two scales of every 32 columns, which are in the weights here.

namespace experts {
__device__ __forceinline__ void load4(unsigned* r, const __half* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void load2(unsigned* r, const __half* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ __half2 pair(unsigned bits) { return *reinterpret_cast<const __half2*>(&bits); }
__device__ __forceinline__ __half2 both(float v) { return __float2half2_rn(v); }

// Two codes in the low bytes of the halves of `bits`, above the exponent of 1024, so that taking
// `zero` = 1024 + the code that stands for nothing away gives them as halves exactly.
__device__ __forceinline__ unsigned two(unsigned bits, float zero, __half2 d, __half2 m) {
    const __half2 h = __hfma2(__hsub2(pair(bits), both(zero)), d, m);
    return *reinterpret_cast<const unsigned*>(&h);
}
// Eight codes in the bytes of `a` and `b`, times `d` and with `m` added.
__device__ __forceinline__ uint4 eight(unsigned a, unsigned b, float zero, __half2 d, __half2 m) {
    return make_uint4(two(__byte_perm(a, 0x64646464, 0x4140), zero, d, m), two(__byte_perm(a, 0x64646464, 0x4342), zero, d, m),
                      two(__byte_perm(b, 0x64646464, 0x4140), zero, d, m), two(__byte_perm(b, 0x64646464, 0x4342), zero, d, m));
}

// A format's weights, 64 columns a step. Of a row's a thread has sixteen of the first 32 and sixteen of
// the second (`part` says which): `read` loads what they are made of, `eights(h, k)` makes eight, and
// `value` one weight of a row, for a sum that is redone.

// The header of a block of Q4_K or Q5_K: two halves and, for eight groups of 32, a scale and a
// minimum of six bits each.
struct ScalesAndMinimums {
    uint4 header;
    float scale[2], least[2];
    __device__ __forceinline__ void ready(int step) {
        const int g = step & 3, shift = (g & 1) * 16;
        const unsigned a = header.y >> shift, b = header.z >> shift, c = header.w >> shift;
        const unsigned s = g < 2 ? a : (c & 0x0f0f) | ((a >> 2) & 0x3030), m = g < 2 ? b : ((c >> 4) & 0x0f0f) | ((b >> 2) & 0x3030);
        const float d = __half2float(__ushort_as_half((unsigned short)header.x)), dmin = __half2float(__ushort_as_half((unsigned short)(header.x >> 16)));
        scale[0] = d * (float)(s & 63); scale[1] = d * (float)((s >> 8) & 63);
        least[0] = -dmin * (float)(m & 63); least[1] = -dmin * (float)((m >> 8) & 63);
    }
};

// Q4_K: the two groups of 32 of a step are the low and the high bits of the same 32 bytes.
struct Q4K : ScalesAndMinimums {
    static constexpr int BYTES = 144;
    __device__ __forceinline__ static float value(const u8* row, int i) { return table_value(row, i, 12); }
    uint4 packed;
    __device__ __forceinline__ void read(const u8* row, int step, int part) {
        const uint4* block = reinterpret_cast<const uint4*>(row + (size_t)(step / 4) * BYTES);
        if ((step & 3) == 0) header = block[0];
        packed = block[1 + (step & 3) * 2 + part];
    }
    __device__ __forceinline__ uint4 eights(int h, int k) const {
        const unsigned a = k ? packed.z : packed.x, b = k ? packed.w : packed.y;
        return eight((a >> (4 * h)) & 0x0f0f0f0fu, (b >> (4 * h)) & 0x0f0f0f0fu, 1024.0f, both(scale[h]), both(least[h]));
    }
};

// Q5_K: the same with a fifth bit, that of the eight groups in the eight bits of 32 bytes.
struct Q5K : ScalesAndMinimums {
    static constexpr int BYTES = 176;
    __device__ __forceinline__ static float value(const u8* row, int i) { return table_value(row, i, 13); }
    uint4 packed, fifth;
    int group;
    __device__ __forceinline__ void read(const u8* row, int step, int part) {
        const uint4* block = reinterpret_cast<const uint4*>(row + (size_t)(step / 4) * BYTES);
        if ((step & 3) == 0) { header = block[0]; fifth = block[1 + part]; }
        packed = block[3 + (step & 3) * 2 + part];
    }
    __device__ __forceinline__ void ready(int step) {
        ScalesAndMinimums::ready(step);
        group = 2 * (step & 3);
    }
    __device__ __forceinline__ uint4 eights(int h, int k) const {
        const unsigned a = k ? packed.z : packed.x, b = k ? packed.w : packed.y, c = k ? fifth.z : fifth.x, d = k ? fifth.w : fifth.y;
        return eight(((a >> (4 * h)) & 0x0f0f0f0fu) | (((c >> (group + h)) & 0x01010101u) << 4),
                     ((b >> (4 * h)) & 0x0f0f0f0fu) | (((d >> (group + h)) & 0x01010101u) << 4), 1024.0f, both(scale[h]), both(least[h]));
    }
};

// IQ4_XS: sixteen bytes a group of 32, whose first sixteen weights are the low bits; a code stands
// for a level from -127 to 113.
struct IQ4XS {
    static constexpr int BYTES = 136;
    __device__ __forceinline__ static float value(const u8* row, int i) { return table_value(row, i, 23); }
    uint2 head, codes[2][2];
    float scale[2];
    int high;
    __device__ __forceinline__ void read(const u8* row, int step, int part) {
        const uint2* block = reinterpret_cast<const uint2*>(row + (size_t)(step / 4) * BYTES);
        if ((step & 3) == 0) head = block[0];
#pragma unroll
        for (int i = 0; i < 4; i++) codes[i / 2][i % 2] = block[1 + 4 * (step & 3) + i];
        high = part;
    }
    __device__ __forceinline__ void ready(int step) {
        scale[0] = xs_scale(head, 2 * (step & 3));
        scale[1] = xs_scale(head, 2 * (step & 3) + 1);
    }
    __device__ __forceinline__ uint4 eights(int h, int k) const {
        const uint2 a = uneven_levels(codes[h][k].x), b = uneven_levels(codes[h][k].y);
        return eight((high ? a.y : a.x) ^ 0x80808080u, (high ? b.y : b.x) ^ 0x80808080u, 1152.0f, both(scale[h]), both(0.0f));
    }
};

// Q6_K: two steps are half a block. The four runs of 32 of a half have their low bits in 64 bytes and
// their high bits in 32, two in each byte for every run; a scale is for sixteen columns.
struct Q6K {
    static constexpr int BYTES = 210;
    __device__ __forceinline__ static float value(const u8* row, int i) { return table_value(row, i, 14); }
    unsigned low[2][4], high[4];
    int run;
    float d, scale[2];
    unsigned scales;
    // Read 16 consecutive bytes starting at an even address.
    __device__ __forceinline__ static void sixteen(unsigned* to, const u8* p) {
        const unsigned* at = reinterpret_cast<const unsigned*>((size_t)p & ~(size_t)3);
        const unsigned shift = ((size_t)p & 2) * 8;
        unsigned before = at[0];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const unsigned next = shift ? at[i + 1] : before;
            to[i] = shift ? __funnelshift_r(before, next, shift) : before;
            if (i < 3) before = shift ? next : at[i + 1];
        }
    }
    __device__ __forceinline__ void read(const u8* row, int step, int part) {
        if (step & 1) return;
        const int n = (step / 2) & 1;
        const u8* b = row + (size_t)(step / 4) * BYTES;
        sixteen(low[0], b + 64 * n + 16 * part);
        sixteen(low[1], b + 64 * n + 32 + 16 * part);
        sixteen(high, b + 128 + 32 * n + 16 * part);
        const u8* sc = b + 192 + 8 * n + part;
        scales = (unsigned)sc[0] | (unsigned)sc[2] << 8 | (unsigned)sc[4] << 16 | (unsigned)sc[6] << 24;
        d = half_at(b + 208);
    }
    __device__ __forceinline__ void ready(int step) {
        run = 2 * (step & 1);
        scale[0] = d * (float)(s8)(scales >> (8 * run));
        scale[1] = d * (float)(s8)(scales >> (8 * run + 8));
    }
    __device__ __forceinline__ uint4 eights(int h, int k) const {
        const int at = 2 * (run + h);
        unsigned v[2];
#pragma unroll
        for (int i = 0; i < 2; i++)
            v[i] = ((low[h][2 * k + i] >> (2 * run)) & 0x0f0f0f0fu) | (((high[2 * k + i] >> at) & 0x03030303u) << 4);
        return eight(v[0], v[1], 1056.0f, both(scale[h]), both(0.0f));
    }
};

#ifdef CODEBOOK
// The codebook formats (iq.cuh): a step is two groups of 32, and what a thread has of each is a half with
// one scale. The codes are read a step ahead, the points looked up when the step is worked on.
template <int FMT> struct Codebook {
    static constexpr int BYTES = IqTraits<FMT>::bytes;
    __device__ __forceinline__ static float value(const u8* row, int i) { return iq_value<FMT>(row, i); }
    IqCodes codes[2];
    float scale[2];
    int half;
    __device__ __forceinline__ void read(const u8* row, int step, int part) {
        const u8* block = row + (size_t)(step / 4) * BYTES;
        half = part;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            codes[h] = iq_codes<FMT>(block, 2 * (step & 3) + h);
            const float2 of = iq_scales<FMT>(block, codes[h]);
            scale[h] = part ? of.y : of.x;
        }
    }
    __device__ __forceinline__ void ready(int) {}
    __device__ __forceinline__ uint4 eights(int h, int k) const {
        const unsigned a = iq_four_weights<FMT>(codes[h], 4 * half + 2 * k), b = iq_four_weights<FMT>(codes[h], 4 * half + 2 * k + 1);
        return eight(a ^ 0x80808080u, b ^ 0x80808080u, 1152.0f, both(scale[h]), both(0.0f));
    }
};
#endif

// A sum over 64 columns can leave the range of halves where the whole is finite: that output is
// computed again from the stored weights.
template <typename Weights>
__device__ __noinline__ float again(const u8* row, const __half* x, int cols) {
    float sum = 0.0f;
    for (int i = 0; i < cols; i++) sum = fmaf(Weights::value(row, i), __half2float(x[i]), sum);
    return sum;
}

// MT: the tiles of 16 inputs that a block takes, 2, 4 or 8. Its eight warps share them and the weight
// rows, eight to an instruction: a warp has a tile of inputs and 32 or 64 weight rows, or two and 64.
template <typename Weights, int MT>
__device__ __forceinline__ void product(const u8* __restrict__ w, const __half* __restrict__ x, float* __restrict__ out, int rows, int cols, int n, int block) {
    constexpr int N = 16 * MT, MW = MT == 8 ? 2 : 1, NW = MT == 2 ? 4 : 8, ACROSS = 16 / NW;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, row = tid / 2, part = tid % 2;
    const int m = warp / ACROSS * 16 * MW, r = warp % ACROSS * 8 * NW, r0 = block * 128, steps = cols / 64;
    const bool busy = m < n;
    const u8* of = w + (size_t)(r0 + row) * (cols / 256) * Weights::BYTES;
    __shared__ __align__(16) __half inputs[2][N][64], weights[128][64];
    float sum[MW][NW][4];
#pragma unroll
    for (int i = 0; i < MW; i++)
#pragma unroll
        for (int j = 0; j < NW; j++)
#pragma unroll
            for (int h = 0; h < 4; h++) sum[i][j][h] = 0.0f;
    Weights weight;

    // The next inputs and weights are read while the block works on these. A vector of eight halves
    // is put at its number XOR its row's low bits, so that the lanes of a load read different banks.
    auto fetch = [&](int step) {
        for (int i = tid; i < N * 8; i += 256) {
            const int in = i / 8;
            __half* to = &inputs[step & 1][in][((i % 8) ^ (in % 8)) * 8];
            const __half* from = x + (size_t)(in < n ? in : 0) * cols + step * 64 + (i % 8) * 8;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"((unsigned)__cvta_generic_to_shared(to)), "l"(from), "r"(in < n ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;");
        weight.read(of, step, part);
    };
    fetch(0);
#pragma unroll 1
    for (int step = 0; step < steps; step++) {
        weight.ready(step);
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int k = 0; k < 2; k++)
                reinterpret_cast<uint4*>(weights[row])[(h * 4 + part * 2 + k) ^ (row % 8)] = weight.eights(h, k);
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (step + 1 < steps) fetch(step + 1);
        if (busy) {
            unsigned partial[MW][NW][2];
#pragma unroll
            for (int i = 0; i < MW; i++)
#pragma unroll
                for (int j = 0; j < NW; j++) partial[i][j][0] = partial[i][j][1] = 0;
#pragma unroll
            for (int k = 0; k < 64; k += 16) {
                unsigned left[MW][4], right[NW][2];
#pragma unroll
                for (int i = 0; i < MW; i++)
                    load4(left[i], &inputs[step & 1][m + i * 16 + lane % 16][(k + lane / 16 * 8) ^ (lane % 8 * 8)]);
#pragma unroll
                for (int j = 0; j < NW; j++)
                    load2(right[j], &weights[r + j * 8 + lane % 8][(k + lane / 8 % 2 * 8) ^ (lane % 8 * 8)]);
#pragma unroll
                for (int i = 0; i < MW; i++)
#pragma unroll
                    for (int j = 0; j < NW; j++)
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                                     : "+r"(partial[i][j][0]), "+r"(partial[i][j][1])
                                     : "r"(left[i][0]), "r"(left[i][1]), "r"(left[i][2]), "r"(left[i][3]), "r"(right[j][0]), "r"(right[j][1]));
            }
#pragma unroll
            for (int i = 0; i < MW; i++)
#pragma unroll
                for (int j = 0; j < NW; j++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const float2 v = __half22float2(pair(partial[i][j][h]));
                        sum[i][j][2 * h] += v.x;
                        sum[i][j][2 * h + 1] += v.y;
                    }
        }
        __syncthreads();
    }
    // Outputs to compute again are marked first: a call among these registers would spill them all.
    unsigned failed[MW];
#pragma unroll
    for (int i = 0; i < MW; i++) {
        failed[i] = 0;
#pragma unroll
        for (int j = 0; j < NW; j++)
#pragma unroll
            for (int h = 0; h < 4; h++) {
                const int in = m + i * 16 + (h / 2) * 8 + lane / 4;
                if (in >= n) continue;
                out[(size_t)in * rows + r0 + r + j * 8 + 2 * (lane % 4) + h % 2] = sum[i][j][h];
                if (!isfinite(sum[i][j][h])) failed[i] |= 1u << (4 * j + h);
            }
    }
#pragma unroll
    for (int i = 0; i < MW; i++)
        for (unsigned bits = failed[i]; bits; bits &= bits - 1) {
            const int at = __ffs(bits) - 1, in = m + i * 16 + (at / 2 % 2) * 8 + lane / 4, col = r0 + r + at / 4 * 8 + 2 * (lane % 4) + at % 2;
            out[(size_t)in * rows + col] = again<Weights>(w + (size_t)col * (cols / 256) * Weights::BYTES, x + (size_t)in * cols, cols);
        }
}
} // namespace experts

// grid = (blocks of 128 weight rows, of one matrix or of two, groups), block = 256 threads. A launch
// takes the groups that begin in [lo, hi) and have from `least` rows to as many as its tile.
#define EXPERTS_ENTRY(NAME, WEIGHTS, MT)                                                                      \
    extern "C" __global__ void NAME(const ExpertGroup* __restrict__ groups, size_t offset0, size_t offset1,   \
            const __half* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1, int rows, int cols, \
            int blocks0, int least, int lo, int hi) {                                                         \
        const ExpertGroup g = groups[blockIdx.y];                                                             \
        if (g.count < least || g.count > 16 * MT || g.first < lo || g.first >= hi) return;                    \
        const bool second = blockIdx.x >= blocks0;                                                            \
        experts::product<experts::WEIGHTS, MT>(g.base + (second ? offset1 : offset0), x + (size_t)g.first * cols, \
            (second ? y1 : y0) + (size_t)g.first * rows, rows, cols, g.count, blockIdx.x - (second ? blocks0 : 0)); \
    }
