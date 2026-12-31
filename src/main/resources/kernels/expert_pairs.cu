// The FP32 product of expert groups of one or two rows, compiled for one format of weights at a
// time: FORMAT is its GGML type, and a codebook format needs CODEBOOK too.
#include "mxfp4.cuh"
#ifdef CODEBOOK
#include "iq.cuh"
#endif
#include "i8_rows.cuh"
#include "low_k_values.cuh"
#include "quant_k_rows.cuh"
#include "expert_group.cuh"

// One or two consecutive slots per group. The table supplies the input
// offset normally taken from grid.y. Keep the exact FP32 reduction order.
extern "C" __global__ void expert_pairs(const ExpertGroup* groups, size_t offset, const float* x, float* y, int rows, int cols) {
    constexpr int bits = FORMAT == 12 ? 4 : FORMAT == 14 ? 6 : FORMAT; // Q4_K, Q6_K
    // The 17-byte MXFP4 blocks scatter reads when a warp switches
    // between four adjacent weight rows on every 32 columns.
    constexpr int outputs = FORMAT == 39 ? 1 : 4;
    const ExpertGroup group = groups[blockIdx.y];
    if (!group.count) return; // Padding from expert_tiles can start beyond the final slot.
    const u8* w = group.base + offset;
    x += (size_t)group.first * cols;
    y += (size_t)group.first * rows;
    if (group.count == 1) matmul_k_rows<bits, 1, outputs, true>(w, x, y, rows, cols, 1);
    else matmul_k_rows<bits, 2, outputs, true>(w, x, y, rows, cols, 2);
}
