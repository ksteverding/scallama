// One value of a table or matrix as a file stores it, in each format that `table.cu` and the redone
// sums of `experts.cu` meet. The values are those of gguf/Dequant.scala to the last bit: each
// product is rounded before it is added to, which a contraction would not do.

__device__ __forceinline__ float half_at(const u8* p) {
    return __half2float(__ushort_as_half((unsigned short)(p[0] | (p[1] << 8))));
}

__constant__ const s8 UNEVEN_LEVELS[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// Value `j` of 32 in 16 bytes of two four-bit codes each, the first sixteen in the low bits.
__device__ __forceinline__ int nibble(const u8* codes, int j) { return (codes[j % 16] >> (4 * (j / 16))) & 15; }

// Value `i` of a table whose blocks begin at `w`. `format` is the GGML number of its type.
__device__ __forceinline__ float table_value(const u8* w, size_t i, int format) {
    switch (format) {
        case 1: return half_at(w + 2 * i);
        case 30: return __uint_as_float((unsigned)(w[2 * i] | (w[2 * i + 1] << 8)) << 16);
        case 2: case 20: { // Q4_0, IQ4_NL
            const u8* b = w + i / 32 * 18;
            const int code = nibble(b + 2, i % 32);
            return __fmul_rn(half_at(b), (float)(format == 2 ? code - 8 : UNEVEN_LEVELS[code]));
        }
        case 6: { // Q5_0
            const u8* b = w + i / 32 * 22;
            const int j = i % 32, high = (b[2 + j / 8] >> (j % 8)) & 1;
            return __fmul_rn(half_at(b), (float)((nibble(b + 6, j) | (high << 4)) - 16));
        }
        case 8: { // Q8_0
            const u8* b = w + i / 32 * 34;
            return __fmul_rn(half_at(b), (float)(s8)b[2 + i % 32]);
        }
        case 12: case 13: { // Q4_K, Q5_K: eight scales and eight minimums of six bits in twelve bytes
            const bool fifth = format == 13;
            const u8* b = w + i / 256 * (fifth ? 176 : 144);
            const int j = i % 256, g = j / 32, lane = j % 32, half = g % 2;
            const u8* sc = b + 4;
            const int scale = g < 4 ? sc[g] & 63 : (sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4);
            const int least = g < 4 ? sc[g + 4] & 63 : (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4);
            int code = (b[(fifth ? 48 : 16) + 32 * (g / 2) + lane] >> (4 * half)) & 15;
            if (fifth) code |= ((b[16 + lane] >> g) & 1) << 4;
            return __fsub_rn(__fmul_rn(__fmul_rn(half_at(b), (float)scale), (float)code), __fmul_rn(half_at(b + 2), (float)least));
        }
        case 14: { // Q6_K
            const u8* b = w + i / 256 * 210;
            const int j = i % 256, n = j / 128, run = j % 128 / 32, lane = j % 32;
            const int low = (b[64 * n + 32 * (run % 2) + lane] >> (4 * (run / 2))) & 15;
            const int high = (b[128 + 32 * n + lane] >> (2 * run)) & 3;
            const float scale = __fmul_rn(half_at(b + 208), (float)(s8)b[192 + 8 * n + 2 * run + lane / 16]);
            return __fmul_rn(scale, (float)((low | (high << 4)) - 32));
        }
        default: { // IQ4_XS: a scale of six bits for each group of 32
            const u8* b = w + i / 256 * 136;
            const int j = i % 256, g = j / 32;
            const int high = ((b[2] | (b[3] << 8)) >> (2 * g)) & 3, low = (b[4 + g / 2] >> (4 * (g % 2))) & 15;
            return __fmul_rn(__fmul_rn(half_at(b), (float)((high << 4 | low) - 32)), (float)UNEVEN_LEVELS[nibble(b + 8 + 16 * g, j % 32)]);
        }
    }
}
