// (Guarded: a program that has kv_q8.cu and kv_q8_heads.cu in one file includes this twice.)
#ifndef KV_Q8_ONLINE
#define KV_Q8_ONLINE
// A cache row starts a fresh Q8 block even if the last block of the previous row had
// spare lanes. The two scale bytes are little-endian; no word alignment is required.
__device__ __forceinline__ float kv_q8_scale(const u8* block) {
    return __half2float(__ushort_as_half((unsigned short)(block[0] | (block[1] << 8))));
}

__device__ __forceinline__ __half kv_q8_value(const u8* block, int lane) {
    // Rounding the stored scale can take a finite FP16 input beyond FP16's range.
    const float value = kv_q8_scale(block) * (float)((s8)block[2 + lane]);
    return __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, value)));
}

struct Q8Planes { const u8* k; const u8* v; };

// A sequence's rows in its ring: position j of the sequence is in slot firstSlot + j, modulo capacity.
struct Q8Ring {
    Q8Planes planes;
    unsigned firstSlot, capacity;

    __device__ __forceinline__ Q8Planes row(unsigned j, size_t stride) const {
        unsigned slot = firstSlot + j;
        if (slot >= capacity) slot -= capacity;
        return {planes.k + slot * stride, planes.v + slot * stride};
    }
    // For a reader that takes a chunk of rows at a time (kv_q8_heads.cu), where the chunk's
    // rows are: a ring's are where `row` says, and a block keeps no address at hand for it.
    static constexpr unsigned AT_HAND = 0;
    __device__ __forceinline__ Q8Ring near(unsigned, unsigned, unsigned, unsigned, const u8**) const { return *this; }
};

// A block owns one query head and one slice of a single causal query. Four warps
// visit independent positions, gathering the packed scale and 32 codes together.
// Each warp keeps its softmax maximum, weight sum and weighted values in registers.
// The final warp merge leaves the same partial layout used by attention_merge (G=1).
template<int D, class Cache>
__device__ __forceinline__ void attend_kv_q8(const float* q, Cache cache, float* out, float* partial,
        int h, int heads, int kvHeads, unsigned count, int slices, float scale, const float* sinks) {
    constexpr int warps = 4, groups = (D + WARP - 1) / WARP;
    __shared__ float maximum[warps], denom[warps], weighted[warps][D];
    const int tid = threadIdx.x, warp = tid / WARP, lane = tid % WARP;
    const int slice = blockIdx.y;
    const int kvh = h / (heads / kvHeads);
    const size_t stride = (((size_t)kvHeads * D + WARP - 1) / WARP) * 34;
    const size_t headCol = (size_t)kvh * D;
    float query[groups], acc[groups] = {};
    #pragma unroll
    for (int g = 0; g < groups; ++g) {
        const int c = g * WARP + lane;
        query[g] = c < D ? q[(size_t)h * D + c] : 0.0f;
    }

    float mx = -0x1.fffffep127f, sum = 0.0f;
    for (unsigned j = slice * warps + warp; j < count; j += slices * warps) {
        const Q8Planes row = cache.row(j, stride);
        float dot = 0.0f;
        #pragma unroll
        for (int g = 0; g < groups; ++g) {
            const int c = g * WARP + lane;
            if (c < D) {
                const size_t col = headCol + c;
                dot += query[g] * __half2float(kv_q8_value(row.k + (col / WARP) * 34, (int)(col % WARP)));
            }
        }
        const float score = CAPPED(__shfl_sync(0xffffffffu, warp_sum(dot), 0) * scale);
        if (sum == 0.0f) {
            mx = score;
            sum = 1.0f;
            #pragma unroll
            for (int g = 0; g < groups; ++g) {
                const int c = g * WARP + lane;
                if (c < D) {
                    const size_t col = headCol + c;
                    acc[g] = __half2float(kv_q8_value(row.v + (col / WARP) * 34, (int)(col % WARP)));
                }
            }
        } else {
            const float next = fmaxf(mx, score);
            const float keep = mx == next ? 1.0f : expf(mx - next);
            const float weight = score == next ? 1.0f : expf(score - next);
            sum = sum * keep + weight;
            #pragma unroll
            for (int g = 0; g < groups; ++g) {
                const int c = g * WARP + lane;
                if (c < D) {
                    const size_t col = headCol + c;
                    const float v = __half2float(kv_q8_value(row.v + (col / WARP) * 34, (int)(col % WARP)));
                    acc[g] = acc[g] * keep + weight * v;
                }
            }
            mx = next;
        }
    }

    if (lane == 0) { maximum[warp] = mx; denom[warp] = sum; }
    #pragma unroll
    for (int g = 0; g < groups; ++g) if (g * WARP + lane < D) weighted[warp][g * WARP + lane] = acc[g];
    __syncthreads();
    const size_t base = (size_t)h * slices * (D + 2);
    if (tid == 0) {
        float top = -0x1.fffffep127f, total = 0.0f;
        bool any = false;
        for (int w = 0; w < warps; ++w)
            if (denom[w] > 0.0f) { top = any ? fmaxf(top, maximum[w]) : maximum[w]; any = true; }
        for (int w = 0; w < warps; ++w) {
            const float fac = denom[w] > 0.0f ? (maximum[w] == top ? 1.0f : expf(maximum[w] - top)) : 0.0f;
            maximum[w] = fac;
            total += fac * denom[w];
        }
        if (slices > 1) {
            partial[base + slice] = top;
            partial[base + slices + slice] = total;
        }
        denom[0] = total;
        denom[1] = top;
    }
    __syncthreads();
    for (int d = tid; d < D; d += warps * WARP) {
        float v = 0.0f;
        for (int w = 0; w < warps; ++w) v += maximum[w] * weighted[w][d];
        if (slices == 1) out[(size_t)h * D + d] = sink_div(v, denom[0], denom[1], sinks, h);
        else partial[base + 2 * slices + (size_t)slice * D + d] = v;
    }
}
#endif
