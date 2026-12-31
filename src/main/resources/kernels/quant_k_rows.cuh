// Fixed-FP32 products. A lane processes the same blocks and terms for each dot product
// at every tile size. The second input reuses the decoded weights in registers;
// adjacent output rows reuse the activations and (for Q4_K) their sums.

// The scalar product rounds the second multiply, then fuses the first into it.
// Spell out that choice: the compiler may contract the other multiply in a tile.
__device__ __forceinline__ float pair_sum(float a, float x, float b, float y) {
    return __fmaf_rn(a, x, __fmul_rn(b, y));
}

__device__ __forceinline__ float nibble_dot(unsigned v, float4 x) {
    const float p = pair_sum((float)(v & 15), x.x, (float)((v >> 8) & 15), x.y);
    const float q = __fmaf_rn((float)((v >> 16) & 15), x.z, p);
    return __fmaf_rn((float)((v >> 24) & 15), x.w, q);
}

template<int Inputs, int Outputs>
__device__ __forceinline__ void q4_k_rows(const u8* w, const float* x, int cols, float (&sum)[Inputs][Outputs]) {
    // Eight lanes cover a 256-weight block. Each lane handles sixteen quant bytes,
    // with the high nibbles paired with inputs 32 positions beyond the low nibbles.
    const int lane = threadIdx.x % WARP, c = lane % 8, g = c / 2;
    const int nb = cols / 256, offset = 64 * g + 16 * (c % 2);
    for (int ib = lane / 8; ib < nb; ib += 4) {
        uint4 quants[Outputs];
        float d[Outputs], dmin[Outputs], s1[Outputs], m1[Outputs], s2[Outputs], m2[Outputs];
        #pragma unroll
        for (int o = 0; o < Outputs; o++) {
            const u8* b = w + ((size_t)o * nb + ib) * 144;
            quants[o] = *reinterpret_cast<const uint4*>(b + 16 + 16 * c);
            d[o] = h2f(b);
            dmin[o] = h2f(b + 2);
            scale_min_k4(b + 4, 2 * g, s1[o], m1[o]);
            scale_min_k4(b + 4, 2 * g + 1, s2[o], m2[o]);
        }
        float qa[Inputs][Outputs] = {}, qb[Inputs][Outputs] = {}, suma[Inputs] = {}, sumb[Inputs] = {};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int t = 0; t < Inputs; t++) {
                const float* p = x + (size_t)t * cols + 256 * ib + offset + 4 * j;
                const float4 xa = *reinterpret_cast<const float4*>(p);
                const float4 xb = *reinterpret_cast<const float4*>(p + 32);
                suma[t] += xa.x + xa.y + xa.z + xa.w;
                sumb[t] += xb.x + xb.y + xb.z + xb.w;
                #pragma unroll
                for (int o = 0; o < Outputs; o++) {
                    const uint4 q = quants[o];
                    const unsigned words[4] = {q.x, q.y, q.z, q.w};
                    const unsigned v = words[j];
                    qa[t][o] += nibble_dot(v, xa);
                    qb[t][o] += nibble_dot(v >> 4, xb);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < Inputs; t++) {
            #pragma unroll
            for (int o = 0; o < Outputs; o++) {
                const float weighted = pair_sum(s1[o], qa[t][o], s2[o], qb[t][o]);
                const float minimum = pair_sum(m1[o], suma[t], m2[o], sumb[t]);
                sum[t][o] += __fmaf_rn(d[o], weighted, -__fmul_rn(dmin[o], minimum));
            }
        }
    }
}

template<int Inputs, int Outputs>
__device__ __forceinline__ void q6_k_rows(const u8* w, const float* x, int cols, float (&sum)[Inputs][Outputs]) {
    // Sixteen lanes cover a block. Within one 128-weight half, a lane takes four
    // consecutive positions in each of the four 32-position groups.
    const int lane = threadIdx.x % WARP, half = (lane / 8) % 2, k = lane % 8;
    const int nb = cols / 256;
    for (int ib = lane / 16; ib < nb; ib += 2) {
        unsigned qa[Outputs], qb[Outputs], qh[Outputs];
        float d[Outputs], scale[Outputs][4];
        #pragma unroll
        for (int o = 0; o < Outputs; o++) {
            const u8* b = w + ((size_t)o * nb + ib) * 210;
            const s8* sc = reinterpret_cast<const s8*>(b + 192 + 8 * half) + k / 4;
            d[o] = h2f(b + 208);
            #pragma unroll
            for (int g = 0; g < 4; g++) scale[o][g] = sc[2 * g];
            qa[o] = load32(b + 64 * half + 4 * k);
            qb[o] = load32(b + 64 * half + 4 * k + 32);
            qh[o] = load32(b + 128 + 32 * half + 4 * k);
        }
        float acc[Inputs][Outputs][4] = {};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int t = 0; t < Inputs; t++) {
                const float* p = x + (size_t)t * cols + 256 * ib + 128 * half + 4 * k + j;
                #pragma unroll
                for (int o = 0; o < Outputs; o++) {
                    const unsigned a = (qa[o] >> (8 * j)) & 255, c = (qb[o] >> (8 * j)) & 255, h = (qh[o] >> (8 * j)) & 255;
                    acc[t][o][0] = __fmaf_rn((float)((int)((a & 15) | ((h & 3) << 4)) - 32), p[0], acc[t][o][0]);
                    acc[t][o][1] = __fmaf_rn((float)((int)((c & 15) | (((h >> 2) & 3) << 4)) - 32), p[32], acc[t][o][1]);
                    acc[t][o][2] = __fmaf_rn((float)((int)((a >> 4) | (((h >> 4) & 3) << 4)) - 32), p[64], acc[t][o][2]);
                    acc[t][o][3] = __fmaf_rn((float)((int)((c >> 4) | (((h >> 6) & 3) << 4)) - 32), p[96], acc[t][o][3]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < Inputs; t++) {
            #pragma unroll
            for (int o = 0; o < Outputs; o++) {
                const float p = pair_sum(scale[o][0], acc[t][o][0], scale[o][1], acc[t][o][1]);
                const float q = __fmaf_rn(scale[o][2], acc[t][o][2], p);
                const float weighted = __fmaf_rn(scale[o][3], acc[t][o][3], q);
                sum[t][o] = __fmaf_rn(d[o], weighted, sum[t][o]);
            }
        }
    }
}

// Q2_K and Q3_K. As in Q6_K, sixteen lanes cover a block. A lane takes four consecutive
// positions in each of the four 32-position groups whose codes share a word.
template<int Bits, int Inputs, int Outputs>
__device__ __forceinline__ void low_k_rows_fp32(const u8* w, const float* x, int cols, float (&sum)[Inputs][Outputs]) {
    const int lane = threadIdx.x % WARP, half = (lane / 8) % 2, k = lane % 8;
    const int nb = cols / 256;
    for (int ib = lane / 16; ib < nb; ib += 2) {
        unsigned codes[Outputs][4];
        float scale[Outputs][4], minimum[Outputs][4];
        #pragma unroll
        for (int o = 0; o < Outputs; o++) {
            const u8* b = w + ((size_t)o * nb + ib) * low_k_bytes<Bits>();
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                low_k_scale<Bits>(b, 8 * half + 2 * g + k / 4, scale[o][g], minimum[o][g]);
                codes[o][g] = low_k_word<Bits>(b, 4 * half + g, 4 * k);
            }
        }
        #pragma unroll
        for (int t = 0; t < Inputs; t++) {
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                const float4 v = *reinterpret_cast<const float4*>(x + (size_t)t * cols + 256 * ib + 128 * half + 32 * g + 4 * k);
                const float all = v.x + v.y + v.z + v.w;
                #pragma unroll
                for (int o = 0; o < Outputs; o++) {
                    const unsigned q = codes[o][g];
                    const float p = pair_sum((float)(s8)q, v.x, (float)(s8)(q >> 8), v.y);
                    const float r = __fmaf_rn((float)(s8)(q >> 24), v.w, __fmaf_rn((float)(s8)(q >> 16), v.z, p));
                    sum[t][o] = __fmaf_rn(scale[o][g], r, sum[t][o]);
                    if constexpr (Bits == 2) sum[t][o] = __fmaf_rn(-minimum[o][g], all, sum[t][o]);
                }
            }
        }
    }
}

#ifdef CODEBOOK
template<int FMT, int Inputs, int Outputs>
__device__ __forceinline__ void iq_rows_fp32(const u8* w, int r, const float* x, int cols, float (&sum)[Inputs][Outputs]) {
    const int lane = threadIdx.x % WARP, groups = cols / 32;
    for (int o = 0; o < Outputs; ++o) {
        const size_t first = (size_t)(r + o) * groups;
        for (int g = lane; g < groups; g += WARP) {
            const u8* b = iq_block<FMT>(w, first + g);
            const IqCodes c = iq_codes<FMT>(b, g & 7);
            const float2 d = iq_scales<FMT>(b, c);
            const uint4 lo = iq_half_group<FMT>(c, 0), hi = iq_half_group<FMT>(c, 1);
            const unsigned words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            for (int t = 0; t < Inputs; ++t) {
                const float* xt = x + (size_t)t * cols + 32 * g;
                float a0 = 0.0f, a1 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        a0 = __fmaf_rn((float)(s8)(words[k] >> (8 * j)), xt[4 * k + j], a0);
                        a1 = __fmaf_rn((float)(s8)(words[4 + k] >> (8 * j)), xt[16 + 4 * k + j], a1);
                    }
                }
                if constexpr (IqTraits<FMT>::halves == 2) sum[t][o] += pair_sum(d.x, a0, d.y, a1);
                else sum[t][o] = __fmaf_rn(d.x, a0 + a1, sum[t][o]);
            }
        }
    }
}
#endif

template<int NIB, int Inputs, int Outputs>
__device__ __forceinline__ void nib_rows(const u8* w, int r, const float* x, int cols, float (&sum)[Inputs][Outputs]) {
    const int lane = threadIdx.x % WARP, nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
        for (int o = 0; o < Outputs; ++o) {
            const float v = nib_value<NIB>(w, (size_t)(r + o) * nb + b, lane);
            for (int t = 0; t < Inputs; ++t)
                sum[t][o] = __fmaf_rn(v, x[(size_t)t * cols + 32 * b + lane], sum[t][o]);
        }
    }
}

// `Bits` is 4 or 6 for Q4_K and Q6_K, and the GGML type of any other format.
// The caller supplies at least one full tile. A short final tile reads the last
// complete tile and writes only its own suffix, including when both axes are short.
template<int Bits, int Inputs, int Outputs, bool Grouped = false>
__device__ __forceinline__ void matmul_k_rows(const u8* w, const float* x, float* y, int rows, int cols, int count) {
    const int firstOut = (blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP) * Outputs;
    if (firstOut >= rows) return;
    const int firstIn = Grouped ? 0 : blockIdx.y * Inputs;
    const int r = Outputs == 1 ? firstOut : min(firstOut, rows - Outputs);
    const int b = Inputs == 1 ? firstIn : min(firstIn, count - Inputs);
    constexpr int low = Bits == 10 ? 2 : Bits == 11 ? 3 : 0; // Q2_K, Q3_K
    constexpr int block = Bits == 4 ? 144 : Bits == 6 ? 210 : low ? low_k_bytes<low>() : 0;
    w += (size_t)r * (cols / 256) * block; // the others find row r themselves
    x += (size_t)b * cols;
    float sum[Inputs][Outputs] = {};
#ifdef CODEBOOK
    if constexpr (HAS_BOOK(Bits)) {
        iq_rows_fp32<Bits, Inputs, Outputs>(w, r, x, cols, sum);
    } else
#endif
    if constexpr (Bits == 4) q4_k_rows(w, x, cols, sum);
    else if constexpr (Bits == 6) q6_k_rows(w, x, cols, sum);
    else if constexpr (low != 0) low_k_rows_fp32<low>(w, x, cols, sum);
    else nib_rows<Bits>(w, r, x, cols, sum);
    #pragma unroll
    for (int t = 0; t < Inputs; t++) {
        #pragma unroll
        for (int o = 0; o < Outputs; o++) {
            const float v = warp_sum(sum[t][o]);
            if (threadIdx.x % WARP == 0 && b + t >= firstIn && r + o >= firstOut)
                y[(size_t)(b + t) * rows + r + o] = v;
        }
    }
}
