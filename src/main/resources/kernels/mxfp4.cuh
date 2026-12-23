// GGML MXFP4. A 17-byte block can start at any byte address. Its first
// sixteen weights use the low nibble, its last sixteen the high nibble.
__device__ __forceinline__ float mx_half_scale(unsigned e) {
    // Scale of the doubled E2M1 levels. The two smallest scales are subnormal.
    return __uint_as_float(e == 255 ? 0x7fc00000u : e < 2 ? 0x200000u << e : (e - 1) << 23);
}
__device__ __forceinline__ int mx_magnitude(unsigned code) {
    return (0xc8643210u >> (4 * (code & 7))) & 15;
}
__device__ __forceinline__ float mx_value(const u8* b, int i) {
    const unsigned c = b[1 + (i & 15)] >> ((i >> 4) * 4);
    const float v = mx_half_scale(b[0]) * (float)mx_magnitude(c);
    return (c & 8) ? -v : v;
}
// Four signed doubled levels in the byte lanes of a DP4A / MMA operand, from four packed bytes.
// Positive and negative doubled E2M1 magnitudes fit in two 4-byte registers each, so PRMT
// decodes all four nibbles without branches or loops on every CUDA architecture.
__device__ __forceinline__ unsigned mx_word_packed(unsigned packed, int shift) {
    const unsigned v = (packed >> shift) & 0x0f0f0f0fu;
    const unsigned m = v & 0x07070707u;
    const unsigned s1 = m | (m >> 4);
    const unsigned sel = __byte_perm(s1, 0u, 0x4420u);
    const unsigned pos = __byte_perm(0x03020100u, 0x0c080604u, sel);
    const unsigned neg = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, sel);
    const unsigned mask = ((v >> 3) & 0x01010101u) * 0xffu;
    return (pos & ~mask) | (neg & mask);
}
__device__ __forceinline__ unsigned load32_bytes(const u8* p) {
    return (unsigned)p[0] | ((unsigned)p[1] << 8) | ((unsigned)p[2] << 16) | ((unsigned)p[3] << 24);
}
__device__ __forceinline__ unsigned mx_word(const u8* p, int shift) {
    return mx_word_packed(load32_bytes(p), shift);
}
__device__ __forceinline__ uint4 mx_half_block(const u8* b, int half) {
    return make_uint4(mx_word(b+1, 4*half), mx_word(b+5, 4*half),
                      mx_word(b+9, 4*half), mx_word(b+13, 4*half));
}

// Whether an MXFP4 weight scale times an input scale lies at the FP32 range limits, where
// rounding the product first can lose a finite contribution, even of a zero dot.
__device__ __forceinline__ bool mx_scales_at_limits(float combined, float d) {
    return isinf(combined) || (d != 0.0f && fabsf(combined) <= 0x1p-126f);
}

// Eight weights of a format whose four-bit codes pick one of sixteen signed bytes, from one
// word of codes: those of the low nibbles in x, of the high ones in y. `__byte_perm` looks up
// four at a time: the three low bits of a code pick a byte of either half of the table (codes 0
// to 7 in low0 and low1, 8 to 15 in high0 and high1), and the fourth which half. (A selector's
// own fourth bit would replicate the sign of the byte, so it is masked off.) The way llama.cpp
// turns four-bit codes into bytes (`get_int_from_table_16` in its ggml-cuda/vecdotq.cuh, MIT
// License).
__device__ __forceinline__ uint2 table_levels(unsigned codes, unsigned low0, unsigned low1, unsigned high0, unsigned high1) {
    const unsigned halves = 0x32103210u | ((codes & 0x88888888u) >> 1);
    unsigned four[2];
    for (int i = 0; i < 2; i++) {
        const unsigned picks = (codes >> (16 * i)) & 0x7777u;
        four[i] = __byte_perm(__byte_perm(low0, low1, picks), __byte_perm(high0, high1, picks), halves >> (16 * i));
    }
    return make_uint2(__byte_perm(four[0], four[1], 0x6420), __byte_perm(four[0], four[1], 0x7531));
}
// The doubled E2M1 levels of MXFP4 and NVFP4, as `mx_word` makes them one by one.
__device__ __forceinline__ uint2 mx_levels(unsigned codes) {
    return table_levels(codes, 0x03020100u, 0x0c080604u, 0xfdfeff00u, 0xf4f8fafcu);
}
// The levels of IQ4_NL and IQ4_XS: -127 -104 -83 -65 -49 -35 -22 -10 1 13 25 38 53 69 89 113.
__device__ __forceinline__ uint2 uneven_levels(unsigned codes) {
    return table_levels(codes, 0xbfad9881u, 0xf6eaddcfu, 0x26190d01u, 0x71594535u);
}

// GGML Q4_0 and IQ4_NL have MXFP4's shape: a scale and 32 weights of four bits, the first
// sixteen in the low nibbles. Their 18-byte block can follow an odd-sized MXFP4 matrix. A weight
// of Q4_0 is its half scale d times (q - 8), of IQ4_NL d times level q of the table above.
// IQ4_XS has the same levels and order of codes in blocks of eight such groups. The kernels of
// the one are the kernels of the others; NIB names the format by its GGML type, 39 for MXFP4,
// 2 for Q4_0, 20 for IQ4_NL and 23 for IQ4_XS, and is a constant where it is used.
// The codebook formats (iq.cuh) go by their GGML types too: 16 IQ2_XXS, 17 IQ2_XS, 18 IQ3_XXS,
// 21 IQ3_S, 22 IQ2_S and 29 IQ1_M. NVFP4, IQ2_XS, IQ2_S and IQ1_M have a scale for each half of 32 weights.
#define HAS_BOOK(NIB) ((NIB) == 16 || (NIB) == 17 || (NIB) == 18 || (NIB) == 21 || (NIB) == 22 || (NIB) == 29)
#define SCALE_HALVES(NIB) ((NIB) == 40 || (NIB) == 17 || (NIB) == 22 || (NIB) == 29 ? 2 : 1)
template <int NIB> __device__ __forceinline__ int nib_size() { return NIB == 39 ? 17 : 18; }
template <int NIB> __device__ __forceinline__ int nib_head() { return NIB == 39 ? 1 : 2; }
template <int NIB> __device__ __forceinline__ float nib_scale(const u8* b) {
    if (NIB == 39) return mx_half_scale(*b);
    if ((size_t)b & 1) return __half2float(__ushort_as_half((unsigned short)(b[0] | (b[1] << 8))));
    return __half2float(*reinterpret_cast<const __half*>(b));
}
// Four levels of Q4_0 as signed bytes for a DP4A / MMA operand: q - 8 of each nibble.
// Adding 0x78 maps 0..15 to 0x78..0x87 without byte carries; flipping bit 7 yields -8..+7.
__device__ __forceinline__ unsigned q4_0_word_packed(unsigned packed, int shift) {
    const unsigned v = (packed >> shift) & 0x0f0f0f0fu;
    return (v + 0x78787878u) ^ 0x80808080u;
}
__device__ __forceinline__ unsigned q4_0_word(const u8* p, int shift) {
    return q4_0_word_packed(load32_bytes(p), shift);
}
template <int NIB> __device__ __forceinline__ unsigned nib_word_packed(unsigned packed, int shift) {
    static_assert(NIB == 39 || NIB == 2, "the other formats look up eight levels at a time (table_levels)");
    return NIB == 39 ? mx_word_packed(packed, shift) : q4_0_word_packed(packed, shift);
}
template <int NIB> __device__ __forceinline__ unsigned nib_word(const u8* p, int shift) {
    return NIB == 39 ? mx_word(p, shift) : q4_0_word(p, shift);
}
// Sixteen weights of a block as signed bytes: the low (half 0) or the high nibbles of its codes.
template <int NIB> __device__ __forceinline__ uint4 nib_sixteen(const unsigned (&pk)[4], int half) {
    if constexpr (NIB == 20) {
        const uint2 a = uneven_levels(pk[0]), b = uneven_levels(pk[1]), c = uneven_levels(pk[2]), d = uneven_levels(pk[3]);
        return half ? make_uint4(a.y, b.y, c.y, d.y) : make_uint4(a.x, b.x, c.x, d.x);
    } else
        return make_uint4(nib_word_packed<NIB>(pk[0], 4 * half), nib_word_packed<NIB>(pk[1], 4 * half),
                          nib_word_packed<NIB>(pk[2], 4 * half), nib_word_packed<NIB>(pk[3], 4 * half));
}

// block_iq4_xs (136 bytes, 256 weights): half d; two high bits of eight scales in 16 bits, the
// four low bits of each in 32; u8 qs[128]. A scale of six bits stands for -32 to 31. The scale
// of group g from the first eight bytes of a block.
__device__ __forceinline__ float xs_scale(uint2 head, int g) {
    const int six = (int)(((head.y >> (4 * g)) & 15u) | (((head.x >> (16 + 2 * g)) & 3u) << 4));
    return __half2float(__ushort_as_half((unsigned short)head.x)) * (float)(six - 32);
}
// The sixteen bytes of codes, and the scale, of group i of 32 weights of a matrix at w.
template <int NIB> __device__ __forceinline__ const u8* nib_codes(const u8* w, size_t i) {
    return NIB == 23 ? w + i / 8 * 136 + 8 + 16 * (i % 8) : w + i * nib_size<NIB>() + nib_head<NIB>();
}
template <int NIB> __device__ __forceinline__ float nib_group_scale(const u8* w, size_t i) {
    return NIB == 23 ? xs_scale(*reinterpret_cast<const uint2*>(w + i / 8 * 136), (int)(i % 8)) : nib_scale<NIB>(w + i * nib_size<NIB>());
}

// block_nvfp4 (36 bytes, 64 weights): u8 d[4], a scale for every sixteen weights; u8 qs[32],
// MXFP4's codes, of each sixteen weights the first eight in the low nibbles. On the device a
// matrix begins with four bytes more: the factor of all its values (`WeightUpload`).
__device__ __forceinline__ const u8* nvfp4_block(const u8* w, size_t i) { return w + 4 + i / 2 * 36; }
// A scale (four exponent and three fraction bits; its top bit has no meaning, and the one
// encoding that is not a number counts as zero) of the doubled levels.
__device__ __forceinline__ float nvfp4_scale(unsigned e) {
    e &= 127u;
    if (e == 127u) return 0.0f;
    return e < 8u ? (float)e * 0x1p-10f : __uint_as_float((e << 20) + (119u << 23));
}
__device__ __forceinline__ float nvfp4_factor(const u8* w) { return *reinterpret_cast<const float*>(w); }
// The two scales of group i of 32 weights, with the matrix's factor in them.
__device__ __forceinline__ float2 nvfp4_scales(const u8* w, size_t i, float factor) {
    const unsigned both = *reinterpret_cast<const unsigned*>(nvfp4_block(w, i)) >> (16 * (i % 2));
    return make_float2(factor * nvfp4_scale(both), factor * nvfp4_scale(both >> 8));
}
// The weights of group i as signed bytes: its first and its second sixteen.
__device__ __forceinline__ uint4 nvfp4_levels(const unsigned* codes) {
    const uint2 a = mx_levels(codes[0]), b = mx_levels(codes[1]);
    return make_uint4(a.x, b.x, a.y, b.y);
}
__device__ __forceinline__ const unsigned* nvfp4_codes(const u8* w, size_t i) {
    return reinterpret_cast<const unsigned*>(nvfp4_block(w, i) + 4 + 16 * (i % 2));
}

// Weights 4t .. 4t+3 of the first and of the second sixteen of group i, for the tiles of a few
// rows: the low nibbles of eight bytes of codes, then the high ones.
__device__ __forceinline__ void nvfp4_fragments(const u8* w, size_t i, int t, int& first, int& second) {
    const unsigned* codes = nvfp4_codes(w, i) + t % 2;
    const uint2 a = mx_levels(codes[0]), b = mx_levels(codes[2]);
    first = (int)(t < 2 ? a.x : a.y);
    second = (int)(t < 2 ? b.x : b.y);
}

// The four sums of a lane where each half of 32 columns has weight scales of its own (NVFP4):
// `first` and `second` are those of the lane's upper row, `lower*` of the row eight below it;
// c and e hold the integer sums of the two halves.
__device__ __forceinline__ void split_terms(float (&acc)[4], float first, float second, float lowerFirst, float lowerSecond,
                                            float x0, float x1, const int* c, const int* e) {
    acc[0] = fmaf(x0, fmaf(first, (float)c[0], second * (float)e[0]), acc[0]);
    acc[1] = fmaf(x1, fmaf(first, (float)c[1], second * (float)e[1]), acc[1]);
    acc[2] = fmaf(x0, fmaf(lowerFirst, (float)c[2], lowerSecond * (float)e[2]), acc[2]);
    acc[3] = fmaf(x1, fmaf(lowerFirst, (float)c[3], lowerSecond * (float)e[3]), acc[3]);
}

// Loads one whole 32-weight block of MXFP4 (17 bytes), Q4_0 or IQ4_NL (18 bytes): its scale and
// four packed quant words. When `aligned2` holds (always for MXFP4, and for the others at an even
// address) and `safe` guarantees the surrounding 4-byte-aligned words lie inside the row, five
// aligned 32-bit loads and clamped funnel shifts extract the scale and all 16 quant bytes without
// branches.
template <int NIB> __device__ __forceinline__ void nib_load_block(const u8* b, bool aligned2, bool safe,
                                                                  float& scale, unsigned (&pk)[4]) {
    const size_t addr = (size_t)b;
    const unsigned rem = (unsigned)(addr & 3);
    if (aligned2 && safe) {
        const unsigned* a = reinterpret_cast<const unsigned*>(addr & ~(size_t)3);
        const unsigned u0 = a[0], u1 = a[1], u2 = a[2], u3 = a[3], u4 = a[4];
        if constexpr (NIB == 39) scale = mx_half_scale((u0 >> (rem * 8)) & 0xffu);
        else scale = __half2float(__ushort_as_half((unsigned short)(u0 >> (rem * 8))));
        const unsigned sh = (rem + nib_head<NIB>()) * 8;
        pk[0] = __funnelshift_rc(u0, u1, sh);
        pk[1] = __funnelshift_rc(u1, u2, sh);
        pk[2] = __funnelshift_rc(u2, u3, sh);
        pk[3] = __funnelshift_rc(u3, u4, sh);
    } else {
        scale = nib_scale<NIB>(b);
        const u8* p = b + nib_head<NIB>();
        pk[0] = load32_bytes(p);
        pk[1] = load32_bytes(p + 4);
        pk[2] = load32_bytes(p + 8);
        pk[3] = load32_bytes(p + 12);
    }
}
template <int NIB> __device__ __forceinline__ uint4 nib_half_block(const u8* b, int half) {
    const u8* p = b + nib_head<NIB>();
    return make_uint4(nib_word<NIB>(p, 4 * half), nib_word<NIB>(p + 4, 4 * half),
                      nib_word<NIB>(p + 8, 4 * half), nib_word<NIB>(p + 12, 4 * half));
}
// Weight j of group i of 32 of a matrix at w; NIB 40 is NVFP4.
template <int NIB> __device__ __forceinline__ float nib_value(const u8* w, size_t i, int j) {
    if constexpr (NIB == 39) return mx_value(w + i * 17, j);
    if constexpr (NIB == 40) {
        const u8* codes = reinterpret_cast<const u8*>(nvfp4_codes(w, i));
        const unsigned c = codes[8 * (j >> 4) + (j & 7)] >> (4 * ((j >> 3) & 1));
        const float2 d = nvfp4_scales(w, i, nvfp4_factor(w));
        const float v = (j < 16 ? d.x : d.y) * (float)mx_magnitude(c);
        return (c & 8) ? -v : v;
    }
    const unsigned q = (nib_codes<NIB>(w, i)[j & 15] >> ((j >> 4) * 4)) & 15;
    return nib_group_scale<NIB>(w, i) * (NIB == 2 ? (float)((int)q - 8) : (float)(s8)uneven_levels(q).x);
}
