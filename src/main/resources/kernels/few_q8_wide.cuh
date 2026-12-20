// Q8_0 tiles for 16-bit inputs: the same products, sums and accumulation order as
// few_q4_0_wide (fmaf(d * (float)dot, xd, acc) per 32-weight block).
//
// Each lane loads eight contiguous signed weight bytes (columns 8t..8t+7 of a 32-weight
// block) and one aligned 128-bit `uint4` of eight signed 16-bit inputs. Because integer
// addition is commutative, permuting the 32 columns into [8t..8t+3, 8t+4..8t+7] yields the
// exact same 32-bit integer dot product (at most 32 * 128 * 32768 = 2^27 in magnitude) while
// halving input load instructions. Unrolling weight loads across blocks hides cold memory
// latency; the main loop for NT >= 2 stops before the row's final block so branchless
// 32-bit aligned loads never read past the weight tensor, and the tail loop finishes the
// remaining blocks with 16-bit `load32`.

__device__ __forceinline__ void q8_0_load8_aligned(const u8* p, int& w0, int& w1) {
    const size_t at = (size_t)p;
    const unsigned sh = (unsigned)(at & 2u) * 8u;
    const unsigned* a = reinterpret_cast<const unsigned*>(at & ~(size_t)3);
    const unsigned u0 = a[0], u1 = a[1], u2 = a[2];
    w0 = (int)__funnelshift_r(u0, u1, sh);
    w1 = (int)__funnelshift_r(u1, u2, sh);
}

// The dense single tile (FAST_ONE) unrolls two blocks with aligned loads and is launched with
// __launch_bounds__(256, 4): 64 registers and no spills on sm_86 and sm_89, four blocks per SM.
// The grouped single tile keeps four blocks of load32 per iteration without a launch bound.
template <int NT, bool FAST_ONE = false>
__device__ __forceinline__ void few_q8_0_wide(const u8* w, const short* xq, const float* xd, const float*,
                                              float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    FEW_PROLOGUE(NT)
    constexpr int U = NT == 1 && !FAST_ONE ? 4 : 2;
    constexpr bool FAST_LOAD = NT >= 2 || FAST_ONE;
    const int nb = cols / 32;
    const u8* rowA = w + (size_t)rA * nb * 34;
    const u8* rowB = w + (size_t)rB * nb * 34;
    // With FAST_LOAD, the last block touched in the main loop is ib + (U - 1) * shared < nb - 1,
    // leaving at least one 34-byte block behind it in the same row so 32-bit aligned loads stay in bounds.
    const int limit = FAST_LOAD ? nb - 1 - (U - 1) * shared : nb - (U - 1) * shared;
    int ib = warp % shared;
    for (; live && ib < limit; ib += U * shared) {
        float dA[U], dB[U];
        int a[U][4];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const int b = ib + u * shared;
            const u8* A = rowA + (size_t)b * 34;
            const u8* B = rowB + (size_t)b * 34;
            dA[u] = __half2float(*reinterpret_cast<const __half*>(A));
            dB[u] = __half2float(*reinterpret_cast<const __half*>(B));
            if constexpr (FAST_LOAD) {
                q8_0_load8_aligned(A + 2 + 8 * t, a[u][0], a[u][2]);
                q8_0_load8_aligned(B + 2 + 8 * t, a[u][1], a[u][3]);
            } else {
                a[u][0] = (int)load32(A + 2 + 8 * t);
                a[u][1] = (int)load32(B + 2 + 8 * t);
                a[u][2] = (int)load32(A + 6 + 8 * t);
                a[u][3] = (int)load32(B + 6 + 8 * t);
            }
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const int b = ib + u * shared;
            if constexpr (NT >= 2) {
                #pragma unroll
                for (int k0 = 0; k0 < NT; k0 += 2) {
                    uint4 xv[2];
                    float d0[2], d1[2];
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int k = k0 + r;
                        const int in = min(8 * k + g, n - 1), i = min(8 * k + 2 * t, n - 1), j = min(8 * k + 2 * t + 1, n - 1);
                        xv[r] = *reinterpret_cast<const uint4*>(xq + (size_t)in * cols + b * 32 + 8 * t);
                        d0[r] = xd[(size_t)i * nb + b];
                        d1[r] = xd[(size_t)j * nb + b];
                    }
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int k = k0 + r;
                        int c[4] = {};
                        q4_mma(c, a[u], xv[r]);
                        acc[k][0] = fmaf(dA[u] * (float)c[0], d0[r], acc[k][0]);
                        acc[k][1] = fmaf(dA[u] * (float)c[1], d1[r], acc[k][1]);
                        acc[k][2] = fmaf(dB[u] * (float)c[2], d0[r], acc[k][2]);
                        acc[k][3] = fmaf(dB[u] * (float)c[3], d1[r], acc[k][3]);
                    }
                }
            } else {
                const int in = min(g, n - 1), i = min(2 * t, n - 1), j = min(2 * t + 1, n - 1);
                const uint4 xv = *reinterpret_cast<const uint4*>(xq + (size_t)in * cols + b * 32 + 8 * t);
                int c[4] = {};
                q4_mma(c, a[u], xv);
                const float d0 = xd[(size_t)i * nb + b], d1 = xd[(size_t)j * nb + b];
                acc[0][0] = fmaf(dA[u] * (float)c[0], d0, acc[0][0]);
                acc[0][1] = fmaf(dA[u] * (float)c[1], d1, acc[0][1]);
                acc[0][2] = fmaf(dB[u] * (float)c[2], d0, acc[0][2]);
                acc[0][3] = fmaf(dB[u] * (float)c[3], d1, acc[0][3]);
            }
        }
    }
    for (; live && ib < nb; ib += shared) {
        const u8* A = rowA + (size_t)ib * 34;
        const u8* B = rowB + (size_t)ib * 34;
        const float dA = __half2float(*reinterpret_cast<const __half*>(A));
        const float dB = __half2float(*reinterpret_cast<const __half*>(B));
        const int a[4] = {
            (int)load32(A + 2 + 8 * t),
            (int)load32(B + 2 + 8 * t),
            (int)load32(A + 6 + 8 * t),
            (int)load32(B + 6 + 8 * t)
        };
        #pragma unroll
        for (int k = 0; k < NT; ++k) {
            const int in = min(8 * k + g, n - 1), i = min(8 * k + 2 * t, n - 1), j = min(8 * k + 2 * t + 1, n - 1);
            const uint4 xv = *reinterpret_cast<const uint4*>(xq + (size_t)in * cols + ib * 32 + 8 * t);
            int c[4] = {};
            q4_mma(c, a, xv);
            const float d0 = xd[(size_t)i * nb + ib], d1 = xd[(size_t)j * nb + ib];
            acc[k][0] = fmaf(dA * (float)c[0], d0, acc[k][0]);
            acc[k][1] = fmaf(dA * (float)c[1], d1, acc[k][1]);
            acc[k][2] = fmaf(dB * (float)c[2], d0, acc[k][2]);
            acc[k][3] = fmaf(dB * (float)c[3], d1, acc[k][3]);
        }
    }
    FEW_EPILOGUE(NT)
}

template <int NT>
__device__ __forceinline__ void few_q8_0_wide_dense(const u8* w, const short* xq, const float* xd, const float* xs,
                                                    float* y, int rows, int cols, int n, bool adding, int shared, int block) {
    few_q8_0_wide<NT, true>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block);
}
