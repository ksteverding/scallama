// Run expert_pairs.cu one lane at a time on the host. A unit vector leaves
// only one nonzero term, so the order of the warp sum cannot change a weight.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#define __device__
#define __global__
#define __forceinline__ inline
using std::isinf;
using std::min;
using u8 = unsigned char;
using s8 = signed char;
struct float4 { float x, y, z, w; };
struct Index { int x, y; } blockDim{PAIR_WARPS * WARP, 1}, threadIdx{}, blockIdx{};

// Declarations for the other formats included by expert_pairs.cu.
struct uint2 { unsigned x, y; };
struct uint4 { unsigned x, y, z, w; };
struct float2 { float x, y; };
uint2 make_uint2(unsigned, unsigned);
uint4 make_uint4(unsigned, unsigned, unsigned, unsigned);
float2 make_float2(float, float);
float __uint_as_float(unsigned);
unsigned __byte_perm(unsigned, unsigned, unsigned);
unsigned __funnelshift_rc(unsigned, unsigned, unsigned);

// ExpertFixture supplies finite half scales, including possible subnormals.
using __half = unsigned short;
__half __ushort_as_half(unsigned short h) { return h; }
float __half2float(__half h) {
    const int exp = (h >> 10) & 31;
    const int mantissa = (h & 1023) + (exp ? 1024 : 0);
    return std::ldexp(float(h & 32768 ? -mantissa : mantissa), exp ? exp - 25 : -24);
}
unsigned load32(const u8* p) {
    unsigned word;
    std::memcpy(&word, p, sizeof(word));
    return word;
}
float __fmul_rn(float a, float b) { return a * b; }
float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
float* partial;
float warp_sum(float v) { return *partial++ += v; }

#include "expert_pairs.cu"

int main() {
    // A nonzero matrix offset and a group starting after the first input row.
    constexpr int offset = 16;
    alignas(16) u8 weights[offset + PAIR_BYTES] = {};
    if (std::fread(weights + offset, PAIR_BYTES, 1, stdin) != 1) return 1;
    for (int count : {1, 2}) {
        const ExpertGroup group{weights, 1, count};
        for (int c = 0; c < PAIR_COLS; ++c) {
            alignas(16) float x[3 * PAIR_COLS] = {};
            for (int t = 0; t < count; ++t) x[(1 + t) * PAIR_COLS + (c + t) % PAIR_COLS] = 1;
            float y[4 * PAIR_ROWS];
            std::fill_n(y, 4 * PAIR_ROWS, NAN);
            for (blockIdx.x = 0; blockIdx.x * 4 * PAIR_WARPS < PAIR_ROWS; ++blockIdx.x) {
                // Four outputs per input. Lane zero writes after all the others have added.
                for (int warp = 0; warp < PAIR_WARPS; ++warp) {
                    float sums[2 * 4] = {};
                    for (int lane = WARP - 1; lane >= 0; --lane) {
                        threadIdx.x = warp * WARP + lane;
                        partial = sums;
                        expert_pairs(&group, offset, x, y, PAIR_ROWS, PAIR_COLS);
                    }
                }
            }
            for (int i = 0; i < PAIR_ROWS; ++i)
                if (!std::isnan(y[i]) || !std::isnan(y[(1 + count) * PAIR_ROWS + i])) return 2;
            if (std::fwrite(y + PAIR_ROWS, sizeof(float) * count * PAIR_ROWS, 1, stdout) != 1) return 1;
        }
    }
}
