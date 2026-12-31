// Q2_K and Q3_K store four 32-weight groups in the same 32 bytes.
// Each group uses two different scales, one for each run of 16 weights.
template<int Bits> __device__ __forceinline__ constexpr int low_k_bytes() { return Bits == 2 ? 84 : 110; }

template<int Bits>
__device__ __forceinline__ void low_k_scale(const u8* b, int run, float& d, float& minimum) {
    if constexpr (Bits == 2) {
        d = h2f(b + 80) * (b[run] & 15);
        minimum = h2f(b + 82) * (b[run] >> 4);
    } else {
        const int lo = (b[96 + run % 8] >> (4 * (run / 8))) & 15;
        const int hi = (b[104 + run % 4] >> (2 * (run / 4))) & 3;
        d = h2f(b + 108) * (lo + 16 * hi - 32);
        minimum = 0.0f;
    }
}

// The levels of four consecutive weights as signed bytes. A Q3_K block
// occupies 110 bytes, so even a word inside it may start at 2 mod 4.
template<int Bits>
__device__ __forceinline__ unsigned low_k_word(const u8* b, int group, int offset) {
    const u8* p = b + (Bits == 2 ? 16 : 32) + 32 * (group / 4) + offset;
    const unsigned lo = (load32(p) >> (2 * (group % 4))) & 0x03030303u;
    if constexpr (Bits == 2) return lo;
    // A clear high bit represents a negative value. Set bits 2..7 in its byte.
    const unsigned neg = (~load32(b + offset) >> group) & 0x01010101u;
    return lo | (neg * 252u);
}
