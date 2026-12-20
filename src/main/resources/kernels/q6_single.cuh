// A 32-weight Q6_K group has one activation scale and two signed weight scales.
// For byte inputs the weighted dot is bounded by 32 * 32 * 128 * 128.
__device__ __forceinline__ int q6_signed_word(unsigned lo, unsigned hi, int group) {
    const unsigned low = (lo >> (4 * (group / 2))) & 0x0f0f0f0fu;
    const unsigned high = (hi >> (2 * group)) & 0x03030303u;
    return centered_q6(low | (high << 4));
}

// One lane owns a group, taking four packed products for each scale.
template <typename Code>
__device__ __forceinline__ double q6_whole_group(const u8* b, const Code* x, const float* dx, int group) {
    const int half = group / 4, quarter = group % 4;
    const u8* lo = b + 64 * half + 32 * (quarter % 2);
    const u8* hi = b + 128 + 32 * half;
    const s8* sc = reinterpret_cast<const s8*>(b + 192) + 2 * group;
    int dot[2] = {};
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        const int w = q6_signed_word(load32(lo + 4 * k), load32(hi + 4 * k), quarter);
        const Code* p = x + 32 * group + 4 * k;
        if constexpr (sizeof(Code) == 1) dot[k / 4] = dot4_i8(w, *reinterpret_cast<const int*>(p), dot[k / 4]);
#ifdef WIDE_INPUT
        else dot[k / 4] = dot4_i16(w, *reinterpret_cast<const int2*>(p), dot[k / 4]);
#endif
    }
    // 16 * 32 * 32767 * 128 fits a signed int. The two halves together need 33 bits.
    const auto weighted = sizeof(Code) == 1 ? (double)(dot[0] * sc[0] + dot[1] * sc[1])
                                             : (double)(dot[0] * sc[0]) + (double)(dot[1] * sc[1]);
    return weighted * h2f(b + 208) * dx[group];
}

// Eight lanes share four groups. They exchange integer contributions before
// applying floating-point scales. The first four lanes hold the group sums.
__device__ __forceinline__ double q6_shared_groups(const u8* b, const int* x, const float* dx, int half, int k) {
    const unsigned a = load32(b + 64 * half + 4 * k);
    const unsigned c = load32(b + 64 * half + 32 + 4 * k);
    const unsigned h = load32(b + 128 + 32 * half + 4 * k);
    const s8* sc = reinterpret_cast<const s8*>(b + 192) + 8 * half + k / 4;
    x += 32 * half + k;
    const int i0 = dot4_i8(q6_signed_word(a, h, 0), x[0], 0) * sc[0];
    const int i1 = dot4_i8(q6_signed_word(c, h, 1), x[8], 0) * sc[2];
    const int i2 = dot4_i8(q6_signed_word(a, h, 2), x[16], 0) * sc[4];
    const int i3 = dot4_i8(q6_signed_word(c, h, 3), x[24], 0) * sc[6];
    const unsigned mask = 0xffu << ((threadIdx.x % WARP) & ~7);
    const int lo = (k & 1 ? i1 : i0) + __shfl_xor_sync(mask, k & 1 ? i0 : i1, 1, 8);
    const int hi = (k & 1 ? i3 : i2) + __shfl_xor_sync(mask, k & 1 ? i2 : i3, 1, 8);
    const int four = (k & 2 ? hi : lo) + __shfl_xor_sync(mask, k & 2 ? lo : hi, 2, 8);
    const int eight = four + __shfl_xor_sync(mask, four, 4, 8);
    return k < 4 ? (double)eight * h2f(b + 208) * dx[4 * half + k] : 0.0;
}

template <bool Whole, typename Code>
__device__ __forceinline__ void q6_single(const u8* w, const Code* xq, const float* xd, float* y,
                                          int rows, int cols, bool adding, int shared, int block) {
    static_assert(Whole || sizeof(Code) == 1, "shared Q6 groups take byte inputs");
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const int owner = warp / shared, rank = warp % shared;
    const int r = block * (blockDim.x / WARP / shared) + owner;
    if (r >= rows && shared == 1) return; // Other warps do not wait for this row.
    const int nb = cols / 256, perWarp = Whole ? 2 : 1;
    // The launch puts at most ROWS output rows in a CTA. A row's owner warp
    // reduces up to 32 partials at a time, each covering two stored blocks.
    __shared__ double partial[ROWS][WARP];
    double total = 0.0;
    for (int first = 0; first < nb; first += 2 * WARP) {
        const int pairs = min(WARP, (nb - first + 1) / 2);
        for (int pair = rank * perWarp; pair < pairs; pair += shared * perWarp) {
            const int ib = first + 2 * pair + (Whole ? lane / 8 : lane / 16);
            double v = 0.0;
            if (r < rows && ib < nb) {
                const u8* b = w + ((size_t)r * nb + ib) * 210;
                const Code* x = xq + 256 * ib;
                const float* dx = xd + 8 * ib;
                if constexpr (Whole) v = q6_whole_group(b, x, dx, lane % 8);
                else v = q6_shared_groups(b, reinterpret_cast<const int*>(x), dx, (lane / 8) % 2, lane % 8);
            }
            // Logical group distances 8, 4, 2, 1 in both layouts. The shared
            // layout leaves four empty lanes between four-group block halves.
            v += __shfl_down_sync(0xffffffffu, v, Whole ? 8 : 16);
            v += __shfl_down_sync(0xffffffffu, v, Whole ? 4 : 8);
            v += __shfl_down_sync(0xffffffffu, v, 2);
            v += __shfl_down_sync(0xffffffffu, v, 1);
            if (lane == 0) partial[owner][pair] = v;
            if (Whole && lane == 16 && pair + 1 < pairs) partial[owner][pair + 1] = v;
        }
        if (shared == 1) __syncwarp(); else __syncthreads();
        if (rank == 0) {
            double v = lane < pairs ? partial[owner][lane] : 0.0;
            for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) total += v;
        }
        if (first + 2 * WARP < nb) {
            if (shared == 1) __syncwarp(); else __syncthreads();
        }
    }
    if (r < rows && rank == 0 && lane == 0) {
        const float v = (float)total;
        y[r] = adding ? y[r] + v : v;
    }
}
