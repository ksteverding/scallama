// Batch attention for wide heads (D = 256, SM >= 8.0) that reads the keys as the Q8 cache holds them.
//
// Each warp serves 16 query rows of one query head. The queries stay in registers as signed
// 16-bit integers (a signed high byte and an unsigned low byte) with one scale a row. The keys
// stay in Q8_0 (34 bytes for 32 components): they are copied asynchronously into shared
// memory, unpacked without divergence, and multiplied with the queries by `mma.m16n8k32`. The
// values are gathered once into float16, and the weighted sums over the context are float32
// (`mma.m16n8k16` with a float32 accumulator): a float16 sum stops growing once the weights
// spread over a few thousand positions, it was 13% off at 32,768 positions of even weights.

constexpr float Q8_NONE = -3.402823466e+38f;
__device__ __forceinline__ float q8_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ unsigned q8_halves2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ void q8_load_rows(unsigned* r, const unsigned* row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "l"(row));
}
__device__ __forceinline__ void q8_load_columns(unsigned* r, const unsigned* row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "l"(row));
}
__device__ __forceinline__ void q8_mma_f32(float* d, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void q8_mma_s8(int* d, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void q8_mma_u8(int* d, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ unsigned q8_pack4(int a, int b, int c, int d) {
    return ((unsigned)a & 0xffu) | (((unsigned)b & 0xffu) << 8) |
           (((unsigned)c & 0xffu) << 16) | (((unsigned)d & 0xffu) << 24);
}
__device__ __forceinline__ float q8_row_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float q8_row_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ unsigned q8_read32_unaligned(const u8* p) {
    if (((size_t)p & 3) == 0) return *reinterpret_cast<const unsigned*>(p);
    if (((size_t)p & 1) == 0) return load32(p);
    return p[0] | (p[1] << 8) | (p[2] << 16) | ((unsigned)p[3] << 24);
}
__device__ __forceinline__ void q8_unpack_even(const u8* blk, unsigned short& scaleBits, uint4& c0, uint4& c1) {
    const unsigned* p = reinterpret_cast<const unsigned*>(blk);
    const unsigned w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
    const unsigned w5 = p[5], w6 = p[6], w7 = p[7], w8 = p[8];
    scaleBits = (unsigned short)(w0 & 0xffffu);
    c0 = make_uint4(__byte_perm(w0, w1, 0x5432), __byte_perm(w1, w2, 0x5432),
                    __byte_perm(w2, w3, 0x5432), __byte_perm(w3, w4, 0x5432));
    c1 = make_uint4(__byte_perm(w4, w5, 0x5432), __byte_perm(w5, w6, 0x5432),
                    __byte_perm(w6, w7, 0x5432), __byte_perm(w7, w8, 0x5432));
}
__device__ __forceinline__ void q8_unpack_odd(const u8* blk, unsigned short& scaleBits, uint4& c0, uint4& c1) {
    scaleBits = *reinterpret_cast<const unsigned short*>(blk);
    const unsigned* p = reinterpret_cast<const unsigned*>(blk + 2);
    c0 = make_uint4(p[0], p[1], p[2], p[3]);
    c1 = make_uint4(p[4], p[5], p[6], p[7]);
}

__device__ __forceinline__ void q8_load_q16(const float* __restrict__ q, const int row[2], int n, int heads, int head,
                                            int t, float scale, unsigned q_hi[8][4], unsigned q_lo[8][4], float qs[2]) {
    constexpr int D = 256, NB = 8;
    constexpr float LOG2E = 1.4426950408889634f;
    float peak[2] = {0.0f, 0.0f};
    #pragma unroll
    for (int b = 0; b < NB; b++)
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            const int r = row[i];
            if (r < n) {
                const float* qp = q + ((size_t)r * heads + head) * D + 32 * b;
                const float4 f0 = *reinterpret_cast<const float4*>(qp + 4 * t);
                const float4 f1 = *reinterpret_cast<const float4*>(qp + 16 + 4 * t);
                peak[i] = fmaxf(peak[i], fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w))));
                peak[i] = fmaxf(peak[i], fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
            }
        }
#ifdef SOFT_CAP
    const float postScale = scale;
#else
    const float postScale = scale * LOG2E;
#endif
    float inv[2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        peak[i] = q8_row_max(peak[i]);
        inv[i] = peak[i] > 0.0f ? (32767.0f / peak[i]) : 0.0f;
        qs[i] = (peak[i] > 0.0f ? (peak[i] / 32767.0f) : 0.0f) * postScale;
    }
    #pragma unroll
    for (int b = 0; b < NB; b++)
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            const int r = row[i];
            const float* qp = q + ((size_t)r * heads + head) * D + 32 * b;
            const float4 f0 = r < n ? *reinterpret_cast<const float4*>(qp + 4 * t) : make_float4(0, 0, 0, 0);
            const float4 f1 = r < n ? *reinterpret_cast<const float4*>(qp + 16 + 4 * t) : make_float4(0, 0, 0, 0);
            const int v0 = __float2int_rn(f0.x * inv[i]), v1 = __float2int_rn(f0.y * inv[i]);
            const int v2 = __float2int_rn(f0.z * inv[i]), v3 = __float2int_rn(f0.w * inv[i]);
            const int v4 = __float2int_rn(f1.x * inv[i]), v5 = __float2int_rn(f1.y * inv[i]);
            const int v6 = __float2int_rn(f1.z * inv[i]), v7 = __float2int_rn(f1.w * inv[i]);
            q_hi[b][i]     = q8_pack4(v0 >> 8, v1 >> 8, v2 >> 8, v3 >> 8);
            q_lo[b][i]     = q8_pack4(v0, v1, v2, v3);
            q_hi[b][2 + i] = q8_pack4(v4 >> 8, v5 >> 8, v6 >> 8, v7 >> 8);
            q_lo[b][2 + i] = q8_pack4(v4, v5, v6, v7);
        }
}

extern "C" __global__ void attend_q8k_d256(const float* __restrict__ q, const u8* __restrict__ keysQ8,
                                           const __half* __restrict__ valuesH, float* __restrict__ out, int n, int pos0,
                                           int heads, int kvHeads, float scale, int window, int end, int share, int slices,
                                           float* __restrict__ partial, int* __restrict__ counters,
                                           const float* sinks, unsigned firstSlot, unsigned capacity) {
    // 32 * (17 + 17 + 33) * 16 + 8 * 32 * 4 = 35,328 bytes.
    __shared__ __align__(16) uint4 smem[2208];
    const CacheView view = {firstSlot, capacity};
    constexpr int C = 32, D = 256, NB = 8, DT = 32, KT = C / 8, KS = C / 16, RAW_U4 = 17, K_U4 = 17, K_W = 68, V_U4 = 33, V_W = 132;
    constexpr float LOG2E = 1.4426950408889634f, LN2 = 0.6931471805599453f;
    uint4* raw_k = smem;
    uint4* ksmem = raw_k + C * RAW_U4;
    uint4* vsmem = ksmem + C * K_U4;
    float* kscales = reinterpret_cast<float*>(vsmem + C * V_U4);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int tq = (blockDim.x / 32) / share;
    const int head = blockIdx.y * share + warp % share, kvHead = head / (heads / kvHeads);
    const int group = blockIdx.x / slices, slice = blockIdx.x % slices;
    const int rows = tq * 16, first = group * rows, last = min(n, first + rows) - 1;
    const int row[2] = {first + (warp / share) * 16 + g, first + (warp / share) * 16 + g + 8};
    unsigned len[2] = {}, lo[2] = {};
    for (int i = 0; i < 2; i++)
        if (row[i] < n) {
            const int here = pos0 + row[i] + 1;
            len[i] = attention_until(here, window, end);
            lo[i] = max(0, here - window);
        }
    const unsigned lowest = max(0, pos0 + first + 1 - window);
    const unsigned highest = attention_until(pos0 + last + 1, window, end);
    const unsigned stretch = ((highest - lowest + slices - 1) / slices + C - 1) / C * C;
    const unsigned from = lowest + slice * stretch, until = min(highest, from + stretch);
    const unsigned maxLo = (pos0 + last + 1 > window) ? (unsigned)(pos0 + last + 1 - window) : 0u;
    const unsigned minLen = (unsigned)attention_until(pos0 + first + 1, window, end);
    const int width = kvHeads * D;
    const size_t rowBytes = (size_t)kvHeads * 272;
    const size_t headOff = (size_t)kvHead * 272;
    // Every Q8 row for D=256 is a multiple of 272 = 17*16 bytes, so 16-byte alignment is grid-uniform.
    const bool kAligned = (((size_t)keysQ8 & 15) == 0);

    unsigned q_hi[NB][4], q_lo[NB][4];
    float qs[2];
    q8_load_q16(q, row, n, heads, head, t, scale, q_hi, q_lo, qs);

    float o32[DT][4];
    #pragma unroll
    for (int dt = 0; dt < DT; dt++) o32[dt][0] = o32[dt][1] = o32[dt][2] = o32[dt][3] = 0.0f;
    float most[2] = {Q8_NONE, Q8_NONE}, sum[2] = {0.0f, 0.0f};
    float* gathered[2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const size_t rowHead = (size_t)row[i] * heads + head;
        gathered[i] = (slices > 1 ? partial + (rowHead * slices + slice) * (D + 2) : out + rowHead * D) + 2 * t;
    }
    auto write = [&](const float factor[2]) {
        #pragma unroll
        for (int i = 0; i < 2; i++)
            if (row[i] < n) {
                #pragma unroll
                for (int dt = 0; dt < DT; dt++)
                    *reinterpret_cast<float2*>(gathered[i] + 8 * dt) = make_float2(o32[dt][2 * i] * factor[i], o32[dt][2 * i + 1] * factor[i]);
            }
    };
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    const u8* rawBytes = reinterpret_cast<const u8*>(raw_k);
    const unsigned* kwords = reinterpret_cast<const unsigned*>(ksmem);
    const unsigned* vwords = reinterpret_cast<const unsigned*>(vsmem);

    auto fetch_k = [&](unsigned j0) {
        for (int p = tid; p < C * RAW_U4; p += blockDim.x) {
            const int r = p / RAW_U4, c = p % RAW_U4;
            const unsigned j = j0 + (unsigned)r;
            uint4* dst = raw_k + p;
            if (j < until) {
                const u8* src = keysQ8 + (size_t)view.slot(j) * rowBytes + headOff + (size_t)c * 16;
                if (kAligned) {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                                 :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src));
                } else {
                    *dst = make_uint4(q8_read32_unaligned(src), q8_read32_unaligned(src + 4),
                                      q8_read32_unaligned(src + 8), q8_read32_unaligned(src + 12));
                }
            } else *dst = zero4;
        }
        asm volatile("cp.async.commit_group;");
    };
    auto fetch_v = [&](unsigned j0) {
        for (int p = tid; p < C * (D / 8); p += blockDim.x) {
            const int r = p / (D / 8), pc = p % (D / 8);
            const unsigned j = j0 + (unsigned)r;
            uint4* dst = vsmem + r * V_U4 + pc;
            if (j < until) {
                const __half* src = valuesH + (size_t)j * width + kvHead * D + 8 * pc;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src));
            } else *dst = zero4;
        }
        asm volatile("cp.async.commit_group;");
    };

    if (from < until) fetch_k(from);
    for (unsigned j0 = from; j0 < until; j0 += C) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        fetch_v(j0);
        // Even blocks go to lower 128 threads, odd blocks to upper 128 (zero divergence at 256 threads).
        for (int p = tid; p < C * NB; p += blockDim.x) {
            const int half = (p >> 7) & 1;
            const int loc = p & 127;
            const int r = (p >> 8) * 32 + (loc >> 2);
            const int b = ((loc & 3) << 1) | half;
            unsigned short sb; uint4 c0, c1;
            const u8* blk = rawBytes + r * 272 + b * 34;
            if (half == 0) q8_unpack_even(blk, sb, c0, c1);
            else           q8_unpack_odd(blk, sb, c0, c1);
            kscales[b * C + r] = __half2float(__ushort_as_half(sb));
            uint4* dst = ksmem + r * K_U4 + 2 * b;
            dst[0] = c0; dst[1] = c1;
        }
        __syncthreads();
        if (j0 + C < until) fetch_k(j0 + C);

        float s[KT][4];
        #pragma unroll
        for (int kt = 0; kt < KT; kt++) s[kt][0] = s[kt][1] = s[kt][2] = s[kt][3] = 0.0f;

        #pragma unroll
        for (int blk = 0; blk < NB; blk++) {
            #pragma unroll
            for (int kt = 0; kt < KT; kt += 2) {
                const int keyIdx = 8 * kt + (lane & 7) + 8 * (lane >> 4);
                const int halfIdx = (lane >> 3) & 1;
                unsigned kb[4];
                q8_load_rows(kb, kwords + keyIdx * K_W + 8 * blk + 4 * halfIdx);
                #pragma unroll
                for (int sub = 0; sub < 2; sub++) {
                    int dhi[4] = {0, 0, 0, 0}, dlo[4] = {0, 0, 0, 0};
                    q8_mma_s8(dhi, q_hi[blk], kb + 2 * sub);
                    q8_mma_u8(dlo, q_lo[blk], kb + 2 * sub);
                    dhi[0] = (dhi[0] << 8) + dlo[0]; dhi[1] = (dhi[1] << 8) + dlo[1];
                    dhi[2] = (dhi[2] << 8) + dlo[2]; dhi[3] = (dhi[3] << 8) + dlo[3];
                    const float2 ks = *reinterpret_cast<const float2*>(&kscales[blk * C + 8 * (kt + sub) + 2 * t]);
                    s[kt + sub][0] = fmaf((float)dhi[0], ks.x, s[kt + sub][0]);
                    s[kt + sub][1] = fmaf((float)dhi[1], ks.y, s[kt + sub][1]);
                    s[kt + sub][2] = fmaf((float)dhi[2], ks.x, s[kt + sub][2]);
                    s[kt + sub][3] = fmaf((float)dhi[3], ks.y, s[kt + sub][3]);
                }
            }
        }
        #pragma unroll
        for (int kt = 0; kt < KT; kt++) {
            s[kt][0] *= qs[0]; s[kt][1] *= qs[0];
            s[kt][2] *= qs[1]; s[kt][3] *= qs[1];
#ifdef SOFT_CAP
            s[kt][0] = CAPPED(s[kt][0]) * LOG2E;
            s[kt][1] = CAPPED(s[kt][1]) * LOG2E;
            s[kt][2] = CAPPED(s[kt][2]) * LOG2E;
            s[kt][3] = CAPPED(s[kt][3]) * LOG2E;
#endif
        }

        const bool interior = (j0 >= maxLo) && (j0 + C <= minLen);
        float cmax[2] = {Q8_NONE, Q8_NONE};
        if (interior) {
            #pragma unroll
            for (int kt = 0; kt < KT; kt++)
                #pragma unroll
                for (int i = 0; i < 4; i++) cmax[i >> 1] = fmaxf(cmax[i >> 1], s[kt][i]);
        } else {
            #pragma unroll
            for (int kt = 0; kt < KT; kt++)
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    const unsigned j = j0 + 8 * kt + 2 * t + (i & 1);
                    if (j >= lo[i >> 1] && j < len[i >> 1]) cmax[i >> 1] = fmaxf(cmax[i >> 1], s[kt][i]);
                }
        }
        float down[2];
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            cmax[i] = q8_row_max(cmax[i]);
            const float larger = fmaxf(most[i], cmax[i]);
            down[i] = most[i] == larger ? 1.0f : q8_exp2(most[i] - larger);
            most[i] = larger; sum[i] *= down[i];
        }
        if (down[0] != 1.0f || down[1] != 1.0f) {
            #pragma unroll
            for (int dt = 0; dt < DT; dt++) {
                o32[dt][0] *= down[0]; o32[dt][1] *= down[0]; o32[dt][2] *= down[1]; o32[dt][3] *= down[1];
            }
        }
        unsigned pa[KS][4];
        #pragma unroll
        for (int kt = 0; kt < KT; kt++) {
            float p[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const unsigned j = j0 + 8 * kt + 2 * t + (i & 1);
                const bool seen = interior || (j >= lo[i >> 1] && j < len[i >> 1]);
                p[i] = seen ? q8_exp2(s[kt][i] - most[i >> 1]) : 0.0f;
                sum[i >> 1] += p[i];
            }
            pa[kt / 2][2 * (kt & 1)]     = q8_halves2(p[0], p[1]);
            pa[kt / 2][2 * (kt & 1) + 1] = q8_halves2(p[2], p[3]);
        }

        if (j0 + C < until) asm volatile("cp.async.wait_group 1;");
        else                asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < KS; ks++)
            #pragma unroll
            for (int dt = 0; dt < DT; dt += 2) {
                unsigned b[4];
                q8_load_columns(b, vwords + (16 * ks + (lane & 7) + 8 * ((lane >> 3) & 1)) * V_W + 4 * (dt + (lane >> 4)));
                q8_mma_f32(o32[dt], pa[ks], b);
                q8_mma_f32(o32[dt + 1], pa[ks], b + 2);
            }
    }

    const float total[2] = {q8_row_sum(sum[0]), q8_row_sum(sum[1])};
    const float mostE[2] = {most[0] == Q8_NONE ? Q8_NONE : most[0] * LN2,
                            most[1] == Q8_NONE ? Q8_NONE : most[1] * LN2};
    if (slices > 1) {
        const float one[2] = {1.0f, 1.0f};
        write(one);
        #pragma unroll
        for (int i = 0; i < 2; i++)
            if (row[i] < n && t == 0) *reinterpret_cast<float2*>(gathered[i] + D) = make_float2(mostE[i], total[i]);
        __threadfence();
        __syncthreads();
        int* last_one = reinterpret_cast<int*>(raw_k);
        int* counter = counters + group * gridDim.y + blockIdx.y;
        if (tid == 0) {
            int prev;
            asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(prev) : "l"(counter) : "memory");
            *last_one = prev + 1 == slices;
        }
        __syncthreads();
        if (!*last_one) return;
        if (tid == 0) *counter = 0;
        #pragma unroll
        for (int i = 0; i < 2; i++)
            if (row[i] < n) {
                const size_t rowHead = (size_t)row[i] * heads + head;
                const float* of = partial + rowHead * slices * (D + 2);
                float m = Q8_NONE;
                for (int p = 0; p < slices; p++) m = fmaxf(m, __ldcg(of + p * (D + 2) + D));
                float tot = 0.0f;
                float acc0[DT], acc1[DT];
                #pragma unroll
                for (int dt = 0; dt < DT; dt++) acc0[dt] = acc1[dt] = 0.0f;
                for (int p = 0; p < slices; p++) {
                    const float* sl = of + p * (D + 2);
                    const float sm = __ldcg(sl + D), st = __ldcg(sl + D + 1);
                    const float w = st > 0.0f ? (sm == m ? 1.0f : expf(sm - m)) : 0.0f;
                    tot += w * st;
                    #pragma unroll
                    for (int dt = 0; dt < DT; dt++) {
                        acc0[dt] += w * __ldcg(sl + 8 * dt + 2 * t);
                        acc1[dt] += w * __ldcg(sl + 8 * dt + 2 * t + 1);
                    }
                }
                const float inv = tot > 0.0f ? sink_div(1.0f, tot, m, sinks, head) : 0.0f;
                float* to = out + rowHead * D + 2 * t;
                #pragma unroll
                for (int dt = 0; dt < DT; dt++) { to[8 * dt] = acc0[dt] * inv; to[8 * dt + 1] = acc1[dt] * inv; }
            }
        return;
    }
    float inv[2];
    #pragma unroll
    for (int i = 0; i < 2; i++) inv[i] = total[i] > 0.0f ? sink_div(1.0f, total[i], mostE[i], sinks, head) : 0.0f;
    write(inv);
}
