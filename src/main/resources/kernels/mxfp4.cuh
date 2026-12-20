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

// GGML Q4_0 has MXFP4's shape: a scale and 32 weights of four bits, the first sixteen in the
// low nibbles. Its 18-byte block can follow an odd-sized MXFP4 matrix. Each weight is its half
// scale d times (q - 8). The kernels of the one are the kernels of the other; NIB names
// the format by its GGML type, 39 for MXFP4 and 2 for Q4_0, and is a constant where it is used.
// Whether an MXFP4 weight scale times an input scale lies at the FP32 range limits, where
// rounding the product first can lose a finite contribution, even of a zero dot.
__device__ __forceinline__ bool mx_scales_at_limits(float combined, float d) {
    return isinf(combined) || (d != 0.0f && fabsf(combined) <= 0x1p-126f);
}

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
    return NIB == 39 ? mx_word_packed(packed, shift) : q4_0_word_packed(packed, shift);
}
template <int NIB> __device__ __forceinline__ unsigned nib_word(const u8* p, int shift) {
    return NIB == 39 ? mx_word(p, shift) : q4_0_word(p, shift);
}
// Loads one whole 32-weight MXFP4 (17-byte) or Q4_0 (18-byte) block: its scale and four packed
// quant words. When `aligned2` holds (always for MXFP4, and for 2-byte-aligned Q4_0) and `safe`
// guarantees the surrounding 4-byte-aligned words lie inside the row, five aligned 32-bit loads
// and clamped funnel shifts extract the scale and all 16 quant bytes without branches.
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
template <int NIB> __device__ __forceinline__ float nib_value(const u8* b, int i) {
    if (NIB == 39) return mx_value(b, i);
    const int q = (b[2 + (i & 15)] >> ((i >> 4) * 4)) & 15;
    return nib_scale<NIB>(b) * (float)(q - 8);
}
