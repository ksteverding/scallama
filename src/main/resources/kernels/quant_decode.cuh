// Shared weight decoders of the quantized formats: the operations and their order are those of
// `gguf.Dequant`, each rounded on its own, so that the down matrices that expert_down.cu writes are
// those of the processor to the bit. The products keep their own (low_k.cuh, kernels.cu), which may
// fuse and load whole words: with these Q3_K wrote 28 to 36% slower on an RTX A4000.

// A half at any byte address, as `f16_value` in kernels.cu reads one.
__device__ __forceinline__ float q_half(const u8* p) {
    return ((size_t)p & 1) ? __half2float(__ushort_as_half((unsigned short)(p[0] | (p[1] << 8)))) : h2f(p);
}

__device__ __forceinline__ unsigned q_load32(const u8* p) {
    return ((size_t)p & 1) ? load32_bytes(p) : load32(p);
}

// Q2_K and Q3_K store four 32-weight groups in the same 32 bytes.
// Each group uses two different scales, one for each run of 16 weights.
template <int Bits>
__device__ __forceinline__ void low_k_scale(const u8* b, int run, float& d, float& minimum) {
    if constexpr (Bits == 2) {
        d = __fmul_rn(q_half(b + 80), (float)(b[run] & 15));
        minimum = __fmul_rn(q_half(b + 82), (float)(b[run] >> 4));
    } else {
        const int lo = (b[96 + run % 8] >> (4 * (run / 8))) & 15;
        const int hi = (b[104 + run % 4] >> (2 * (run / 4))) & 3;
        d = __fmul_rn(q_half(b + 108), (float)(lo + 16 * hi - 32));
        minimum = 0.0f;
    }
}

// The levels of four consecutive weights as signed bytes. A Q3_K block
// occupies 110 bytes, so even a word inside it may start at 2 mod 4.
template <int Bits>
__device__ __forceinline__ unsigned low_k_word(const u8* b, int group, int offset) {
    const u8* p = b + (Bits == 2 ? 16 : 32) + 32 * (group / 4) + offset;
    const unsigned lo = (q_load32(p) >> (2 * (group % 4))) & 0x03030303u;
    if constexpr (Bits == 2) return lo;
    // A clear high bit represents a negative value. Set bits 2..7 in its byte.
    const unsigned neg = (~q_load32(b + offset) >> group) & 0x01010101u;
    return lo | (neg * 252u);
}

template <int Bits>
__device__ __forceinline__ uint4 low_k_values(const u8* b, int run) {
    const int base = (run % 2) * 16;
    return make_uint4(low_k_word<Bits>(b, run / 2, base), low_k_word<Bits>(b, run / 2, base + 4),
                      low_k_word<Bits>(b, run / 2, base + 8), low_k_word<Bits>(b, run / 2, base + 12));
}

template <int Bits>
__device__ __forceinline__ float4 low_k_four(const u8* w, size_t word) {
    const u8* b = w + word / 64 * (Bits == 2 ? 84 : 110);
    const int i = (int)(word % 64);
    float d, minimum;
    low_k_scale<Bits>(b, i / 4, d, minimum);
    const unsigned q = low_k_word<Bits>(b, i / 8, 4 * (i % 8));
    return make_float4(
        __fsub_rn(__fmul_rn(d, (float)(s8)(q >> 0)), minimum),
        __fsub_rn(__fmul_rn(d, (float)(s8)(q >> 8)), minimum),
        __fsub_rn(__fmul_rn(d, (float)(s8)(q >> 16)), minimum),
        __fsub_rn(__fmul_rn(d, (float)(s8)(q >> 24)), minimum));
}

// Q4_K and Q5_K: one lane of 32 lanes covers 4 bytes of the 128-byte quant area of a block.
// v[0..3] are the low nibbles' weights, v[4..7] the high nibbles'.
__device__ __forceinline__ void q4_k_lane(const u8* b, int lane, float (&v)[8]) {
    const int g = lane >> 3;
    const float d = q_half(b), dmin = q_half(b + 2);
    float s1, m1, s2, m2;
    scale_min_k4(b + 4, 2 * g, s1, m1);
    scale_min_k4(b + 4, 2 * g + 1, s2, m2);
    const float d1 = __fmul_rn(d, s1), o1 = __fmul_rn(dmin, m1);
    const float d2 = __fmul_rn(d, s2), o2 = __fmul_rn(dmin, m2);
    const u8* qs = b + 16 + 4 * lane;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        const unsigned q = qs[j];
        v[j] = __fsub_rn(__fmul_rn(d1, (float)(q & 15)), o1);
        v[4 + j] = __fsub_rn(__fmul_rn(d2, (float)(q >> 4)), o2);
    }
}

__device__ __forceinline__ void q5_k_lane(const u8* b, int lane, float (&v)[8]) {
    const int g = lane >> 3, k = lane & 7;
    const float d = q_half(b), dmin = q_half(b + 2);
    float s1, m1, s2, m2;
    scale_min_k4(b + 4, 2 * g, s1, m1);
    scale_min_k4(b + 4, 2 * g + 1, s2, m2);
    const float d1 = __fmul_rn(d, s1), o1 = __fmul_rn(dmin, m1);
    const float d2 = __fmul_rn(d, s2), o2 = __fmul_rn(dmin, m2);
    const unsigned q = load32_bytes(b + 48 + 4 * lane);
    const unsigned h = load32_bytes(b + 16 + 4 * k);
    const int sh0 = 2 * g, sh1 = 2 * g + 1;
    const unsigned lo = (q & 0x0f0f0f0fu) | (((h >> sh0) & 0x01010101u) << 4);
    const unsigned hi = ((q >> 4) & 0x0f0f0f0fu) | (((h >> sh1) & 0x01010101u) << 4);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        v[j] = __fsub_rn(__fmul_rn(d1, (float)((lo >> (8 * j)) & 0xffu)), o1);
        v[4 + j] = __fsub_rn(__fmul_rn(d2, (float)((hi >> (8 * j)) & 0xffu)), o2);
    }
}

// Q6_K: one lane covers four consecutive weights in each of the four groups of a 128-weight half.
__device__ __forceinline__ void q6_k_lane(const u8* b, int lane, float (&v)[4][4]) {
    const int n = lane >> 3, k = lane & 7;
    const float d = q_half(b + 208);
    const s8* sc = reinterpret_cast<const s8*>(b + 192 + 8 * n) + k / 4;
    const unsigned qa = load32_bytes(b + 64 * n + 4 * k);
    const unsigned qb = load32_bytes(b + 64 * n + 4 * k + 32);
    const unsigned qh = load32_bytes(b + 128 + 32 * n + 4 * k);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        const unsigned a = (qa >> (8 * j)) & 0xFFu, c = (qb >> (8 * j)) & 0xFFu, h = (qh >> (8 * j)) & 0xFFu;
        v[0][j] = __fmul_rn(__fmul_rn(d, (float)sc[0]), (float)((int)((a & 0xF) | ((h & 3) << 4)) - 32));
        v[1][j] = __fmul_rn(__fmul_rn(d, (float)sc[2]), (float)((int)((c & 0xF) | (((h >> 2) & 3) << 4)) - 32));
        v[2][j] = __fmul_rn(__fmul_rn(d, (float)sc[4]), (float)((int)((a >> 4) | (((h >> 4) & 3) << 4)) - 32));
        v[3][j] = __fmul_rn(__fmul_rn(d, (float)sc[6]), (float)((int)((c >> 4) | (((h >> 6) & 3) << 4)) - 32));
    }
}

// Q1_0 and Q2_0: a block of 128 or 64 weights with one half scale. One part is eight weights.
__device__ __forceinline__ void q1_0_eight(const u8* b, int part, float (&v)[8]) {
    const float d = q_half(b);
    const unsigned bits = b[2 + part];
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = __fmul_rn(d, (bits & (1u << j)) ? 1.0f : -1.0f);
}

__device__ __forceinline__ void q2_0_eight(const u8* b, int part, float (&v)[8]) {
    const float d = q_half(b);
    const unsigned q = (unsigned)b[2 + 2 * part] | ((unsigned)b[3 + 2 * part] << 8);
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = __fmul_rn(d, (float)((int)((q >> (2 * j)) & 3u) - 1));
}
