// IQ4_NL, IQ4_XS and NVFP4 tiles for 16-bit inputs: the lanes of few_nib and few_nvfp4 in
// tensor.cu with the two instructions of q4_mma or q6_mma for each of theirs.

__device__ __forceinline__ uint4 uneven_input(const short* xq, int in, int cols, int ib, int t) {
    const uint2* x = reinterpret_cast<const uint2*>(xq + (size_t)in * cols + 32 * ib) + t;
    return make_uint4(x[0].x, x[0].y, x[4].x, x[4].y);
}

template<int NIB, int NT>
__device__ __forceinline__ void few_nib_wide(const u8* w, const short* xq, const float* xd, float* y,
                                             int rows, int cols, int n, bool adding, int shared, int block) {
    FEW_PROLOGUE(NT)
    const int nb = cols / 32;
    for (int ib = warp % shared; live && ib < nb; ib += shared) {
        const size_t A = (size_t)rA * nb + ib, B = (size_t)rB * nb + ib;
        const float dA = nib_group_scale<NIB>(w, A), dB = nib_group_scale<NIB>(w, B);
        const uint2 u = uneven_levels(load32_any_wide(nib_codes<NIB>(w, A) + 4 * t));
        const uint2 v = uneven_levels(load32_any_wide(nib_codes<NIB>(w, B) + 4 * t));
        const int a[4] = {(int)u.x, (int)v.x, (int)u.y, (int)v.y};
        #pragma unroll
        for (int k = 0; k < NT; ++k) {
            const int in = min(8 * k + g, n - 1), i = min(8 * k + 2 * t, n - 1), j = min(8 * k + 2 * t + 1, n - 1);
            int c[4] = {};
            q4_mma(c, a, uneven_input(xq, in, cols, ib, t));
            const float d0 = xd[(size_t)i * nb + ib], d1 = xd[(size_t)j * nb + ib];
            acc[k][0] = fmaf(dA * (float)c[0], d0, acc[k][0]);
            acc[k][1] = fmaf(dA * (float)c[1], d1, acc[k][1]);
            acc[k][2] = fmaf(dB * (float)c[2], d0, acc[k][2]);
            acc[k][3] = fmaf(dB * (float)c[3], d1, acc[k][3]);
        }
    }
    FEW_EPILOGUE(NT)
}

template<int NT>
__device__ __forceinline__ void iq4_nl_wide(const u8* w, const short* xq, const float* xd, const float*, float* y,
                                            int rows, int cols, int n, bool adding, int shared, int block) {
    few_nib_wide<20, NT>(w, xq, xd, y, rows, cols, n, adding, shared, block);
}

template<int NT>
__device__ __forceinline__ void iq4_xs_wide(const u8* w, const short* xq, const float* xd, const float*, float* y,
                                            int rows, int cols, int n, bool adding, int shared, int block) {
    few_nib_wide<23, NT>(w, xq, xd, y, rows, cols, n, adding, shared, block);
}

template<int NT>
__device__ __forceinline__ void nvfp4_wide(const u8* w, const short* xq, const float* xd, const float*, float* y,
                                           int rows, int cols, int n, bool adding, int shared, int block) {
    FEW_PROLOGUE(NT)
    const int nb = cols / 32;
    const float factor = nvfp4_factor(w);
    for (int ib = warp % shared; live && ib < nb; ib += shared) {
        const size_t A = (size_t)rA * nb + ib, B = (size_t)rB * nb + ib;
        const float2 dA = nvfp4_scales(w, A, factor), dB = nvfp4_scales(w, B, factor);
        int first[2], second[2];
        nvfp4_fragments(w, A, t, first[0], second[0]);
        nvfp4_fragments(w, B, t, first[1], second[1]);
        #pragma unroll
        for (int k = 0; k < NT; ++k) {
            const int in = min(8 * k + g, n - 1), i = min(8 * k + 2 * t, n - 1), j = min(8 * k + 2 * t + 1, n - 1);
            const uint4 x = uneven_input(xq, in, cols, ib, t);
            int c[4] = {}, e[4] = {};
            q6_mma_v(c, first, make_uint2(x.x, x.y));
            q6_mma_v(e, second, make_uint2(x.z, x.w));
            split_terms(acc[k], dA.x, dA.y, dB.x, dB.y, xd[(size_t)i * nb + ib], xd[(size_t)j * nb + ib], c, e);
        }
    }
    FEW_EPILOGUE(NT)
}

#ifdef CODEBOOK
template<int FMT, int NT>
__device__ __forceinline__ void few_iq_wide(const u8* w, const short* xq, const float* xd, const float*, float* y,
                                            int rows, int cols, int n, bool adding, int shared, int block) {
    FEW_PROLOGUE(NT)
    const int nb = cols / 32;
    for (int ib = warp % shared; live && ib < nb; ib += shared) {
        const size_t A = (size_t)rA * nb + ib, B = (size_t)rB * nb + ib;
        const u8 *bA = iq_block<FMT>(w, A), *bB = iq_block<FMT>(w, B);
        const IqCodes ca = iq_codes<FMT>(bA, (int)(A & 7)), cb = iq_codes<FMT>(bB, (int)(B & 7));
        const float2 dA = iq_scales<FMT>(bA, ca), dB = iq_scales<FMT>(bB, cb);
        const int first[2] = {(int)iq_four_weights<FMT>(ca, t), (int)iq_four_weights<FMT>(cb, t)};
        const int second[2] = {(int)iq_four_weights<FMT>(ca, t + 4), (int)iq_four_weights<FMT>(cb, t + 4)};
        if constexpr (IqTraits<FMT>::halves == 2) {
            #pragma unroll
            for (int k = 0; k < NT; ++k) {
                const int in = min(8 * k + g, n - 1), i = min(8 * k + 2 * t, n - 1), j = min(8 * k + 2 * t + 1, n - 1);
                const uint4 x = uneven_input(xq, in, cols, ib, t);
                int c[4] = {}, e[4] = {};
                q6_mma_v(c, first, make_uint2(x.x, x.y));
                q6_mma_v(e, second, make_uint2(x.z, x.w));
                split_terms(acc[k], dA.x, dA.y, dB.x, dB.y, xd[(size_t)i * nb + ib], xd[(size_t)j * nb + ib], c, e);
            }
        } else {
            const int a[4] = {first[0], first[1], second[0], second[1]};
            #pragma unroll
            for (int k = 0; k < NT; ++k) {
                const int in = min(8 * k + g, n - 1), i = min(8 * k + 2 * t, n - 1), j = min(8 * k + 2 * t + 1, n - 1);
                int c[4] = {};
                q4_mma(c, a, uneven_input(xq, in, cols, ib, t));
                const float d0 = xd[(size_t)i * nb + ib], d1 = xd[(size_t)j * nb + ib];
                acc[k][0] = fmaf(dA.x * (float)c[0], d0, acc[k][0]);
                acc[k][1] = fmaf(dA.x * (float)c[1], d1, acc[k][1]);
                acc[k][2] = fmaf(dB.x * (float)c[2], d0, acc[k][2]);
                acc[k][3] = fmaf(dB.x * (float)c[3], d1, acc[k][3]);
            }
        }
    }
    FEW_EPILOGUE(NT)
}
#define FEW_IQ_WIDE(NAME, FMT) \
template<int NT> __device__ __forceinline__ void NAME(const u8* w, const short* xq, const float* xd, const float* xs, float* y, \
                                                      int rows, int cols, int n, bool adding, int shared, int block) { \
    few_iq_wide<FMT, NT>(w, xq, xd, xs, y, rows, cols, n, adding, shared, block); \
}
FEW_IQ_WIDE(iq2_xxs_wide, 16)
FEW_IQ_WIDE(iq2_xs_wide, 17)
FEW_IQ_WIDE(iq3_xxs_wide, 18)
FEW_IQ_WIDE(iq3_s_wide, 21)
FEW_IQ_WIDE(iq2_s_wide, 22)
FEW_IQ_WIDE(iq1_m_wide, 29)
#undef FEW_IQ_WIDE
#endif
