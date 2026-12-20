// A block of eight warps multiplies 128 FP16 inputs by 128 Q4_K rows.
// Each warp owns a 32 x 64 rectangle of the result. It accumulates 64
// columns at a time in FP16, then adds each partial to its FP32 result.
// The weights are read packed even when a decoded copy would not fit.
namespace q4_half {
__device__ __forceinline__ void load4(unsigned* r, const __half* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}

__device__ __forceinline__ void load2(unsigned* r, const __half* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"((unsigned)__cvta_generic_to_shared(p)));
}

__device__ __forceinline__ __half2 halves(unsigned value) {
    return *reinterpret_cast<const __half2*>(&value);
}

__device__ __forceinline__ __half2 scales(unsigned pair, unsigned bits) {
    const __half2 base = __half2half2(__ushort_as_half((unsigned short)bits));
    return __hmul2(base, __floats2half2_rn((float)(pair & 63), (float)((pair >> 8) & 63)));
}

// Two half numbers with exponent 10 represent 1024 + q exactly.
__device__ __forceinline__ unsigned two(unsigned bits, __half2 d, __half2 m) {
    const __half2 q = __hsub2(halves(bits), __float2half2_rn(1024.0f));
    const __half2 h = __hfma2(q, d, m);
    return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ uint4 eight(unsigned a, unsigned b, __half2 d, __half2 m) {
    a &= 0x0f0f0f0fu;
    b &= 0x0f0f0f0fu;
    return make_uint4(two(__byte_perm(a, 0x64646464, 0x4140), d, m), two(__byte_perm(a, 0x64646464, 0x4342), d, m),
                      two(__byte_perm(b, 0x64646464, 0x4140), d, m), two(__byte_perm(b, 0x64646464, 0x4342), d, m));
}

// A finite result can have an overflowing FP16 partial, scale or minimum.
// Only a lane that saw a nonfinite sum needs to revisit the original blocks.
__device__ __noinline__ float retry(const u8* w, const __half* x, int cols) {
    float sum = 0;
    for (int i = 0; i < cols; i += 32) {
        const u8* b = w + (i / 256) * 144;
        const int g = (i / 32) & 7;
        float sc, mn;
        scale_min_k4(b + 4, g, sc, mn);
        const float d = h2f(b) * sc, m = h2f(b + 2) * mn;
        for (int j = 0; j < 32; j++) {
            const int q = (b[16 + (g / 2) * 32 + j] >> (4 * (g & 1))) & 15;
            sum = fmaf(d * q - m, __half2float(x[i + j]), sum);
        }
    }
    return sum;
}
} // namespace q4_half

// grid = (rows / 128, ceil(n / 128)), block = 256. Weight rows
// have whole blocks of 256 and both operands start on 16-byte boundaries.
extern "C" __global__ void q4_half_tiles(const u8* __restrict__ w, const __half* __restrict__ x,
                                          float* __restrict__ out, int rows, int cols, int n, int adding) {
    using namespace q4_half;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int m = (warp / 2) * 32, r = (warp % 2) * 64;
    const int m0 = blockIdx.y * 128, r0 = blockIdx.x * 128;
    const int row = tid / 2, part = tid % 2, stride = (cols / 256) * 9;
    const uint4* weight = reinterpret_cast<const uint4*>(w) + (size_t)(r0 + row) * stride;
    __shared__ __align__(16) __half inputs[2][128][64], weights[128][64];
    float sum[2][8][4] = {};
    uint4 header = {}, packed = {};

    // Overlap the next input copy and weight reads with this step's product.
    // XOR the index of an eight-half vector with the low row bits so that
    // the eight lanes of a shared matrix load read different banks.
    auto fetch = [&](int step) {
        for (int i = tid; i < 128 * 8; i += 256) {
            const int index = m0 + i / 8;
            __half* dst = &inputs[step & 1][i / 8][((i % 8) ^ ((i / 8) % 8)) * 8];
            const __half* src = x + (size_t)(index < n ? index : 0) * cols + step * 64 + (i % 8) * 8;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src), "r"(index < n ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;");
        const uint4* block = weight + (step / 4) * 9;
        if ((step & 3) == 0) header = block[0];
        packed = block[1 + (step & 3) * 2 + part];
    };

    fetch(0);
    #pragma unroll 1
    for (int step = 0; step < cols / 64; step++) {
        const int g = step & 3, shift = (g & 1) * 16;
        const unsigned a = header.y >> shift, b = header.z >> shift, c = header.w >> shift;
        const __half2 d = scales(g < 2 ? a : (c & 0x0f0f) | ((a >> 2) & 0x3030), header.x);
        const __half2 neg = scales(g < 2 ? b : ((c >> 4) & 0x0f0f) | ((b >> 2) & 0x3030), (header.x >> 16) ^ 0x8000u);
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const __half2 scale = h ? __high2half2(d) : __low2half2(d);
            const __half2 bias = h ? __high2half2(neg) : __low2half2(neg);
            const int offset = (h * 4 + part * 2) ^ (row % 8);
            uint4* dest = reinterpret_cast<uint4*>(weights[row]);
            dest[offset] = eight(packed.x >> (4 * h), packed.y >> (4 * h), scale, bias);
            dest[offset ^ 1] = eight(packed.z >> (4 * h), packed.w >> (4 * h), scale, bias);
        }
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (step + 1 < cols / 64) fetch(step + 1);

        unsigned partial[2][8][2] = {};
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            unsigned left[2][4], right[8][2];
            #pragma unroll
            for (int i = 0; i < 2; i++)
                load4(left[i], &inputs[step & 1][m + i * 16 + lane % 16][(k + lane / 16 * 8) ^ (lane % 8 * 8)]);
            #pragma unroll
            for (int j = 0; j < 8; j++)
                load2(right[j], &weights[r + j * 8 + lane % 8][(k + lane / 8 % 2 * 8) ^ (lane % 8 * 8)]);
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++)
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                                 : "+r"(partial[i][j][0]), "+r"(partial[i][j][1])
                                 : "r"(left[i][0]), "r"(left[i][1]), "r"(left[i][2]), "r"(left[i][3]), "r"(right[j][0]), "r"(right[j][1]));
        }
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 8; j++)
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    const float2 v = __half22float2(halves(partial[i][j][h]));
                    sum[i][j][2 * h] += v.x;
                    sum[i][j][2 * h + 1] += v.y;
                }
        __syncthreads();
    }
    // Mark exceptions while the register indices are constant. Recompute
    // those outputs separately so a call in the loop cannot spill the tile.
    unsigned failed[2] = {};
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++)
            #pragma unroll
            for (int h = 0; h < 4; h++) {
                const int token = m0 + m + i * 16 + (h / 2) * 8 + lane / 4;
                const int col = r0 + r + j * 8 + 2 * (lane % 4) + h % 2;
                if (token < n) {
                    const size_t at = (size_t)token * rows + col;
                    const float value = sum[i][j][h];
                    if (isfinite(value)) out[at] = adding ? out[at] + value : value;
                    else failed[i] |= 1u << (4 * j + h);
                }
            }

    #pragma unroll
    for (int i = 0; i < 2; i++) {
        for (unsigned bits = failed[i]; bits; bits &= bits - 1) {
            const int index = __ffs(bits) - 1;
            const int token = m0 + m + i * 16 + ((index / 2) & 1) * 8 + lane / 4;
            const int col = r0 + r + (index / 4) * 8 + 2 * (lane % 4) + index % 2;
            const size_t at = (size_t)token * rows + col;
            const float value = retry(w + (size_t)col * stride * 16, x + (size_t)token * cols, cols);
            out[at] = adding ? out[at] + value : value;
        }
    }
}
