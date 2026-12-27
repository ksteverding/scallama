// NemoChonk Nano, after the prefix that fits in the chosen list. A block
// takes 16 consecutive entries of that list for all 16 heads, for up to
// two query rows. Every row has 'most' real entries (at most 2048).
//
// Each head stores one float4 per tile (peak, mass, retry, padding),
// then one vector of 256 weighted sums per tile.
// grid = (ceil(most / 16), ceil(rows / 2)), block = 512.
extern "C" __global__ void __launch_bounds__(512) nemo_attend_tiles(
        const float* q, const void* k, const void* v, const float* chosen,
        float* parts, int row0, int rows, int most, int halfCache) {
    __shared__ float keys[16][256], values[16][256];
    const NemoRows kr{k, 256, halfCache != 0}, vr{v, 256, halfCache != 0};
    const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP;
    const int first = 2 * blockIdx.y, tile = blockIdx.x, tiles = gridDim.x;
    const int n = min(16, most - tile * 16);
    int previous = -1;
    bool largeKV = false;
#pragma unroll 1
    for (int r = first; r < min(first + 2, rows); ++r) {
        const size_t row = (size_t)row0 + r;
        const float* list = chosen + row * most + tile * 16;
        const float* query = q + (row * 16 + warp) * 256;
        const int cell = warp < n ? (int)list[warp] : -1;
        // A warp brings in one position. Keep it for the next row when
        // its ID matches here, even if other IDs in this tile differ.
        if (r == first || cell != previous) {
            largeKV = false;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * WARP;
                const float a = cell < 0 ? 0.0f : kr(cell, d);
                const float b = cell < 0 ? 0.0f : vr(cell, d);
                keys[warp][d] = a;
                values[warp][d] = b;
                largeKV |= !(fabsf(a) <= 64.0f && fabsf(b) <= 256.0f);
            }
            previous = cell;
        }
        float x[8];
        bool largeQ = false;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[i] = query[lane + i * WARP];
            largeQ |= !(fabsf(x[i]) <= 64.0f);
        }
        // A float dot can lose small terms between large products even
        // without overflow. Retry the whole head in double for NaNs and
        // outliers. These heuristic cutoffs bound each term in a dot
        // or a weighted sum by 2^12 on the float path.
        const bool retryQ = __any_sync(0xffffffffu, largeQ);
        const bool retryKV = __syncthreads_or(largeKV);
        // One warp per head. Lane c keeps the score of position c.
        float score = -3.402823466e38f;
#pragma unroll 4
        for (int c = 0; c < 16; ++c) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot += x[i] * keys[c][lane + i * WARP];
#pragma unroll
            for (int o = WARP / 2; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            if (lane == c && c < n) score = dot * 0.0625f;
        }
        float peak = score;
#pragma unroll
        for (int o = WARP / 2; o; o >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, o));
        const float weight = lane < n ? expf(score - peak) : 0.0f;
        float mass = weight;
#pragma unroll
        for (int o = WARP / 2; o; o >>= 1) mass += __shfl_down_sync(0xffffffffu, mass, o);
        float* head = parts + ((size_t)r * 16 + warp) * tiles * 260;
        if (lane == 0) ((float4*)head)[tile] = make_float4(peak, mass, retryQ || retryKV, 0.0f);
        float acc[8] = {};
#pragma unroll 4
        for (int c = 0; c < 16; ++c) {
            const float w = __shfl_sync(0xffffffffu, weight, c);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] += w * values[c][lane + i * WARP];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) head[tiles * 4 + tile * 256 + lane + i * WARP] = acc[i];
        __syncthreads();
    }
}

// Restore a common peak before adding either masses or weighted sums.
// grid = (16, rows), block = 256.
extern "C" __global__ void nemo_attend_reduce(
        const float* q, const void* k, const void* v, const float* chosen,
        const float* parts, float* out, int row0, int most, int halfCache) {
    const int tid = threadIdx.x, tiles = (most + 15) / 16;
    const size_t row = (size_t)row0 + blockIdx.y;
    const size_t base = (row * 16 + blockIdx.x) * 256;
    const float4* head = (const float4*)(parts + ((size_t)blockIdx.y * 16 + blockIdx.x) * tiles * 260);
    const float4 h = tid < tiles ? head[tid] : make_float4(-3.402823466e38f, 0.0f, 0.0f, 0.0f);
    if (__syncthreads_or(h.z != 0.0f)) {
        __shared__ double exact[64];
        const NemoRows keys{k, 256, halfCache != 0}, values{v, 256, halfCache != 0};
        // Every cell is picked, so attend_exact never reads an unfinished block.
        const bool finite = attend_exact(q + base, keys, values, chosen + row * most, most, most, 1,
                                         most, 0, 256, 0.0625f, exact, out + base);
        if (!finite) out[base + tid] = __int_as_float(0x7fc00000);
        return;
    }
    __shared__ float scratch[8], factors[128];
    const float peak = block_max(h.x, scratch);
    const float factor = tid < tiles ? expf(h.x - peak) : 0.0f;
    if (tid < tiles) factors[tid] = factor;
    const float mass = block_sum(h.y * factor, scratch);
    // Four groups take interleaved tiles of the same 256 components.
    __shared__ float4 sums[4][64];
    const int group = tid / 64, d = tid % 64;
    const float4* vectors = head + tiles;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 8
    for (int t = group; t < tiles; t += 4) {
        const float4 a = vectors[t * 64 + d];
        const float w = factors[t];
        acc.x += w * a.x;
        acc.y += w * a.y;
        acc.z += w * a.z;
        acc.w += w * a.w;
    }
    sums[group][d] = acc;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) total += ((float*)sums[g])[tid];
    out[base + tid] = total / mass;
}
