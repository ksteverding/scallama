// Exclusive scan over 512 threads. Each warp scans the same sixteen totals.
__device__ __forceinline__ int nemo_scan(int x, int* sums, int& total) {
    const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP;
    int sum = x;
#pragma unroll
    for (int i = 1; i < WARP; i *= 2) {
        const int y = __shfl_up_sync(0xffffffffu, sum, i);
        if (lane >= i) sum += y;
    }
    if (lane == WARP - 1) sums[warp] = sum;
    __syncthreads();
    int top = lane < 16 ? sums[lane] : 0;
#pragma unroll
    for (int i = 1; i < 16; i *= 2) {
        const int y = __shfl_up_sync(0xffffffffu, top, i);
        if (lane >= i) top += y;
    }
    total = __shfl_sync(0xffffffffu, top, 15);
    const int before = __shfl_sync(0xffffffffu, top, (warp + 31) % WARP);
    __syncthreads();
    return sum - x + (warp ? before : 0);
}

// Descending bins with six fraction bits around unit magnitude. Clamping
// the exponent trades resolution for a smaller histogram. Even the two
// end bins (including infinities) are refined when the cutoff falls there.
__device__ __forceinline__ int nemo_bin(float x) {
    const unsigned bits = __float_as_uint(x);
    const int mag = min(2047, max(0, (int)((bits & 0x7fffffffu) >> 17) - (111 << 6)));
    return x < 0.0f ? 2048 + mag : 2047 - mag;
}

// The kth largest value is monotone in each input. Binning both endpoints
// rounded outwards brackets the exact kth score, including ties. Borrow the
// first two slots of the result for bin numbers until nemo_select writes IDs.
extern "C" __global__ void __launch_bounds__(512) nemo_cutoff(
        const float2* scores, float* chosen, int row0, int pos0, int most, int stride) {
    const int tid = threadIdx.x, visible = pos0 + blockIdx.x + 1;
    if (visible <= most) return;
    const float2* row = scores + (size_t)blockIdx.x * stride;
    __shared__ int bins[2][4096], sums[16];
    for (int b = tid; b < 4096; b += 512) bins[0][b] = bins[1][b] = 0;
    __syncthreads();
    // Many rows have a large exact tie at zero after ReLU. Count it
    // locally to keep all lanes from contending on one shared address.
    int zeros = 0;
    for (int t = tid; t < visible; t += 512) {
        const float2 s = row[t];
        if (s.y == 0.0f && s.x == 0.0f) {
            ++zeros;
            continue;
        }
        atomicAdd(&bins[0][nemo_bin(__fsub_rd(s.x, s.y))], 1);
        atomicAdd(&bins[1][nemo_bin(__fadd_ru(s.x, s.y))], 1);
    }
    if (zeros) {
        atomicAdd(&bins[0][nemo_bin(0.0f)], zeros);
        atomicAdd(&bins[1][nemo_bin(0.0f)], zeros);
    }
    __syncthreads();
    for (int side = 0; side < 2; ++side) {
        int count = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) count += bins[side][tid * 8 + i];
        int total;
        int left = most - nemo_scan(count, sums, total);
        if (left > 0 && left <= count) {
            int b = tid * 8;
            while (left > bins[side][b]) left -= bins[side][b++];
            chosen[(size_t)(row0 + blockIdx.x) * most + side] = (float)b;
        }
    }
}

// Each thread replaces its own float pair by an ordered double key. Zero
// and all ones stand for definite losers and winners. Reserve 1 for a NaN,
// which loses to every numeric key, including negative infinity.
extern "C" __global__ void nemo_refine(
        const float2* scores, unsigned long long* refined, const float* chosen, int row0, int pos0, int most,
        int stride, const float* queries, const float* keys, const float* weights) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int visible = pos0 + blockIdx.y + 1;
    if (t >= visible || visible <= most) return;
    const size_t row = row0 + blockIdx.y, at = (size_t)blockIdx.y * stride + t;
    const float2 s = scores[at];
    const float* cut = chosen + row * most;
    unsigned long long key;
    if (nemo_bin(__fsub_rd(s.x, s.y)) < (int)cut[1]) key = ~0ull;
    else if (nemo_bin(__fadd_ru(s.x, s.y)) > (int)cut[0]) key = 0;
    else if (s.y == 0.0f) key = nemo_key((double)s.x);
    else {
        key = nemo_exact_score(queries, keys, weights, row * 4, t, 4, 128);
        if (!key) key = 1;
    }
    refined[at] = key;
}

using NemoKey = unsigned long long;

// Skip common leading bits, take up to eight more bits, and stop when
// all remaining keys tie. Rank then counts how many ties to keep.
__device__ NemoKey nemo_rank(const NemoKey* keys, int n, int& rank, int* bins, int* sums) {
    const int tid = threadIdx.x;
    __shared__ NemoKey low[16], high[16], cutoff;
    __shared__ int keep;
    NemoKey prefix = 0, mask = 0;
    for (;;) {
        NemoKey lo = ~0ull, hi = 0;
        for (int i = tid; i < n; i += 512) {
            const NemoKey key = keys[i];
            if (key && key != ~0ull && (key & mask) == prefix) {
                lo = min(lo, key);
                hi = max(hi, key);
            }
        }
        for (int d = 16; d; d /= 2) {
            lo = min(lo, __shfl_down_sync(0xffffffffu, lo, d));
            hi = max(hi, __shfl_down_sync(0xffffffffu, hi, d));
        }
        if (tid % WARP == 0) {
            low[tid / WARP] = lo;
            high[tid / WARP] = hi;
        }
        if (tid < 256) bins[tid] = 0;
        __syncthreads();
        lo = low[0];
        hi = high[0];
        for (int i = 1; i < 16; ++i) {
            lo = min(lo, low[i]);
            hi = max(hi, high[i]);
        }
        if (lo == hi) return lo;
        const int shift = max(0, 56 - __clzll(lo ^ hi));
        for (int i = tid; i < n; i += 512) {
            const NemoKey key = keys[i];
            if (key && key != ~0ull && (key & mask) == prefix) atomicAdd(&bins[255 - ((key >> shift) & 255)], 1);
        }
        __syncthreads();
        const int count = tid < 256 ? bins[tid] : 0;
        int total;
        const int left = rank - nemo_scan(count, sums, total);
        mask = ~0ull << shift;
        if (left > 0 && left <= count) {
            cutoff = (lo & ~(255ull << shift) & mask) | ((NemoKey)(255 - tid) << shift);
            keep = left;
        }
        __syncthreads();
        prefix = cutoff;
        rank = keep;
        if (!shift) return prefix;
        __syncthreads();
    }
}

// Compact the undecided keys into shared memory when they fit. Order in
// scratch does not matter. The last pass processes positions in their original order.
extern "C" __global__ void __launch_bounds__(512) nemo_select(
        const NemoKey* refined, float* chosen, int row0, int pos0, int most, int stride) {
    const int tid = threadIdx.x, visible = pos0 + blockIdx.x + 1;
    float* out = chosen + (size_t)(row0 + blockIdx.x) * most;
    if (visible <= most) {
        for (int j = tid; j < most; j += 512) out[j] = j < visible ? (float)j : -1.0f;
        return;
    }
    const NemoKey* row = refined + (size_t)blockIdx.x * stride;
    __shared__ NemoKey near[2048];
    __shared__ int used, bins[256], sums[16];
    if (!tid) used = 0;
    __syncthreads();
    int won = 0;
    const int lane = tid % WARP;
    for (int base = 0; base < visible; base += 512) {
        const int t = base + tid;
        const NemoKey key = t < visible ? row[t] : 0;
        won += key == ~0ull;
        const bool candidate = key && key != ~0ull;
        const unsigned mask = __ballot_sync(0xffffffffu, candidate);
        if (mask) {
            const int start = lane == 0 ? atomicAdd(&used, __popc(mask)) : 0;
            const int i = __shfl_sync(0xffffffffu, start, 0) + __popc(mask & ((1u << lane) - 1));
            if (candidate && i < 2048) near[i] = key;
        }
    }
    int winners;
    nemo_scan(won, sums, winners);
    int rank = most - winners;
    const bool compact = used <= 2048;
    const NemoKey cutoff = nemo_rank(compact ? near : row, compact ? used : visible, rank, bins, sums);
    int written = 0;
    for (int base = 0; base < visible && written < most; base += 2048) {
        // Fetch four tiles ahead of their dependent scans.
        NemoKey keys[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = base + tid + j * 512;
            keys[j] = t < visible ? row[t] : 0;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = base + tid + j * 512;
            const NemoKey key = keys[j];
            // Both counts fit independently in ten bits. A single scan
            // gives the number of strictly better and equal keys before t.
            int total;
            const int before = nemo_scan((key > cutoff) + ((key == cutoff) << 10), sums, total);
            const int earlier = before >> 10;
            const int at = (before & 1023) + min(rank, earlier);
            if (key > cutoff || (key == cutoff && earlier < rank)) out[written + at] = (float)t;
            written += (total & 1023) + min(rank, total >> 10);
            rank = max(0, rank - (total >> 10));
        }
    }
}
