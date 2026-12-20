// Each lane takes one or both groups of a packed Q4_K chunk. Two aligned
// vector loads cover the chunk. Recompute each signed activation sum in
// integers because the pre-scaled FP32 sum has already rounded.
__device__ __forceinline__ void q4_word(unsigned q, int x, int shift, int& dot, int& sum) {
    dot = dot4_i8((q >> shift) & 0x0f0f0f0fu, x, dot);
    sum = dot4_i8(0x01010101, x, sum);
}

__device__ __forceinline__ void q4_vector(uint4 q, int4 x, int shift, int& dot, int& sum) {
    q4_word(q.x, x.x, shift, dot, sum);
    q4_word(q.y, x.y, shift, dot, sum);
    q4_word(q.z, x.z, shift, dot, sum);
    q4_word(q.w, x.w, shift, dot, sum);
}

__device__ __forceinline__ double q4_scaled_group(const u8* b, int group, int dot, int sum, float dx) {
    float sc, mn;
    scale_min_k4(b + 4, group, sc, mn);
    // 63 * 32 * 15 * 32767 fits in a signed integer. Multiplication by an
    // FP16 weight scale is exact in double for both integer products.
    const double weighted = __dmul_rn((double)h2f(b), (double)((int)sc * dot));
    const double offset = __dmul_rn((double)h2f(b + 2), (double)((int)mn * sum));
    return __dmul_rn(__dsub_rn(weighted, offset), (double)dx);
}

// A finite binary16 is a signed integer times 2^-24. Fold a group integer
// into that coefficient before aligning the two half scales for subtraction.
__device__ __forceinline__ long long q4_half_units(unsigned halfBits, int value) {
    const int exponent = (halfBits >> 10) & 31;
    const int mantissa = (halfBits & 1023) + (exponent ? 1024 : 0);
    const long long product = (long long)((halfBits & 32768) ? -mantissa : mantissa) * value;
    return product * (1LL << max(0, exponent - 1));
}

__device__ __forceinline__ void scale_min_k4_i(const u8* q, int j, int& sc, int& mn) {
    if (j < 4) {
        sc = (int)(q[j] & 63);
        mn = (int)(q[j + 4] & 63);
    } else {
        sc = (int)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        mn = (int)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

__device__ __noinline__ double q4_scaled_group_cold(const u8* b, int group, int dot, int sum, float dx) {
    return q4_scaled_group(b, group, dot, sum, dx);
}

// Paired lanes remove two FP64 multiplies and the subtraction per group.
__device__ __forceinline__ double q4_paired_group(const u8* b, int group, int dot, int sum, float dx) {
    const unsigned scales = *reinterpret_cast<const unsigned*>(b);
    const unsigned d = scales & 0xffffu, m = scales >> 16;
    if ((d & 0x7c00u) != 0x7c00u && (m & 0x7c00u) != 0x7c00u) {
        int sc, mn;
        scale_min_k4_i(b + 4, group, sc, mn);
        // |units| <= 2047 * 2^29 * 63 * 32 * 128 * (15 + 1) < 2^62.
        const long long units = q4_half_units(d, sc * dot) - q4_half_units(m, mn * sum);
        if (units != 0) {
            const double rounded = __ll2double_rn(units);
            // Both products are exact in FP64. Round their difference once,
            // then scale by 2^-24 by adjusting the normal FP64 exponent.
            const double difference = __hiloint2double(__double2hiint(rounded) - (24 << 20), __double2loint(rounded));
            return __dmul_rn(difference, (double)dx);
        }
    }
    // Preserve signed zero and the canonical handling of nonfinite halves.
    return q4_scaled_group_cold(b, group, dot, sum, dx);
}

template <bool Whole>
__device__ __forceinline__ double q4_lane_groups(const u8* b, const s8* x, const float* dx, int group) {
    const uint4* packed = reinterpret_cast<const uint4*>(b + 16 + (group / 2) * 32);
    const int4* words = reinterpret_cast<const int4*>(x + group * 32);
    int lowDot = 0, lowSum = 0, highDot = 0, highSum = 0;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint4 q = packed[i];
        q4_vector(q, words[i], Whole ? 4 * (group % 2) : 0, lowDot, lowSum);
        if constexpr (!Whole) q4_vector(q, words[2 + i], 4, highDot, highSum);
    }
    if constexpr (Whole) return q4_scaled_group(b, group, lowDot, lowSum, dx[group]);
    const double low = q4_paired_group(b, group, lowDot, lowSum, dx[group]);
    const double high = q4_paired_group(b, group + 1, highDot, highSum, dx[group + 1]);
    return __dadd_rn(low, high);
}

#ifdef WIDE_INPUT
template <bool Whole>
__device__ __forceinline__ double q4_lane_groups(const u8* b, const short* x, const float* dx, int group) {
    static_assert(Whole, "one 32-weight group per lane");
    const uint4* packed = reinterpret_cast<const uint4*>(b + 16 + (group / 2) * 32);
    const uint4 ones = make_uint4(0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u);
    int dot = 0, sum = 0;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const short* in = x + group * 32 + i * 16;
        dot += dot16_q4(4 * (group % 2), packed[i], in);
        sum += dot16_q4(0, ones, in);
    }
    return q4_scaled_group(b, group, dot, sum, dx[group]);
}
#endif

template <bool Whole, typename Code>
__device__ __forceinline__ void q4_single_row(const u8* w, const Code* x, const float* xd, float* y,
                                              int rows, int cols, bool adding, int shared, int block) {
    constexpr int GroupsPerLane = Whole ? 1 : 2, Lanes = 8 / GroupsPerLane;
    constexpr int BlocksPerWarp = WARP / Lanes, Segments = WARP / BlocksPerWarp;
    __shared__ double partial[ROWS][Segments];
    const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP;
    const int owner = warp / shared, rank = warp % shared;
    const int r = block * (blockDim.x / WARP / shared) + owner;
    const int blocks = cols / 256;
    double total = 0.0;
    // Each tile has 32 consecutive stored blocks. Reducing adjacent pairs at
    // every level fixes the order across warp counts and incomplete tiles.
    for (int first = 0; first < blocks; first += WARP) {
        const int count = min(WARP, blocks - first);
        const int segments = (count + BlocksPerWarp - 1) / BlocksPerWarp;
        double held = 0.0;
        for (int seg = rank; seg < segments; seg += shared) {
            const int i = seg * BlocksPerWarp + lane / Lanes;
            double v = 0.0;
            if (r < rows && i < count) {
                const size_t ib = first + i;
                const u8* b = w + ((size_t)r * blocks + ib) * 144;
                v = q4_lane_groups<Whole>(b, x + ib * 256, xd + ib * 8, (lane % Lanes) * GroupsPerLane);
            }
            #pragma unroll
            for (int d = 1; d < WARP; d *= 2)
                v = __dadd_rn(v, __shfl_down_sync(0xffffffffu, v, d));
            if (shared == 1) {
                const double subtotal = __shfl_sync(0xffffffffu, v, 0);
                if (lane == seg) held = subtotal;
            } else if (lane == 0) partial[owner][seg] = v;
        }
        if (shared != 1) __syncthreads();
        if (rank == 0) {
            double v = shared == 1 ? held : (lane < segments ? partial[owner][lane] : 0.0);
            #pragma unroll
            for (int d = 1; d < Segments; d *= 2)
                v = __dadd_rn(v, __shfl_down_sync(0xffffffffu, v, d));
            if (lane == 0) total = __dadd_rn(total, v);
        }
        if (shared != 1 && first + WARP < blocks) __syncthreads();
    }
    if (r < rows && rank == 0 && lane == 0) {
        const float product = __double2float_rn(total);
        y[r] = adding ? __fadd_rn(y[r], product) : product;
    }
}
