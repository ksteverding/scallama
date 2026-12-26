// What the kernel files of scallama share. This text is put in front of each of them when
// it is compiled.

#include <cuda_fp16.h>

typedef unsigned char u8;
typedef signed char s8;

#define WARP 32

// A wrapped view ends on the second turn of its KV ring. Linear
// views have first = 0 and may use zero capacity for identity.
struct CacheView {
    unsigned first, capacity;
    __device__ __forceinline__ unsigned slot(unsigned row) const {
        // The seam can lie before row zero on the second turn. All
        // valid row numbers and both offsets fit a signed int.
        const int seam = (int)capacity - (int)first;
        return row + ((int)row < seam ? first : first - capacity);
    }
};

// Masked attention weights can multiply any cached value, so FP16 overflow must stay finite.
__device__ __forceinline__ __half saturated(float v) {
    return __float2half(v == v ? fminf(fmaxf(v, -65504.0f), 65504.0f) : v);
}

// Largest 8-bit group input scale whose product with any finite float16-based weight scale
// (at most 65504 * 128 = 8,384,512 in Q6_K) stays finite in FP32 (8,384,512 * 2^105 < FLT_MAX).
// Keeping input scales within this bound lets tile kernels multiply weight_scale * input_scale
// before the integer dot without turning zero dots into NaN, while leaving every activation
// up to 127 * 2^105 (~5.15e33) unchanged.
#define MAX_I8_SCALE 0x1p+105f

__device__ __forceinline__ float bounded_i8_scale(float d) {
    return isfinite(d) && fabsf(d) > MAX_I8_SCALE ? copysignf(MAX_I8_SCALE, d) : d;
}

// The sum of one warp's values, in lane 0; every lane of the warp takes part.
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

// Little-endian 32-bit load from a 2-byte aligned address.
__device__ __forceinline__ unsigned load32(const u8* p) {
    const unsigned short* h = reinterpret_cast<const unsigned short*>(p);
    return (unsigned)h[0] | ((unsigned)h[1] << 16);
}

// The four weights of two bits in a byte of a Q2_0 block, as four bytes: each less one, which
// is what it stands for (-1, 0, 1 or 2), in two's complement.
__device__ __forceinline__ unsigned q2_bytes(unsigned v) {
    const unsigned q = (v | (v << 6) | (v << 12) | (v << 18)) & 0x03030303u;
    return ((q | 0x80808080u) - 0x01010101u) ^ 0x80808080u;
}

// A nonlinearity by its number: SiLU (0), the tanh approximation of GELU (1), ReLU (2), the
// value itself (3), GELU with the error function (4, the default arm), GPT-OSS's bounded
// SwiGLU gate (5), and Inkling 2's gate (6), bent to the bound a model has for it: a file is
// compiled with the model's two bounds, -DSITU_BETA=4.0f -DSITU_LINEAR=25.0f, and has the
// function only then.
__device__ __forceinline__ float activation(float g, int which) {
    switch (which) {
#ifdef SITU_BETA
        case 6: return SITU_BETA * tanhf(g / SITU_BETA) / (1.0f + expf(-g));
#endif
        case 0: return g / (1.0f + expf(-g));
        case 1: return 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g)));
        case 2: return g > 0.0f ? g : (g == g ? 0.0f : g);
        case 3: return g;
        case 5: g = g == g ? fminf(g, 7.0f) : g; return g / (1.0f + expf(-1.702f * g));
        default: return 0.5f * g * (1.0f + erff(g * 0.70710678f));
    }
}

__device__ __forceinline__ float gated_value(float gate, float up, int which) {
#ifdef SITU_BETA
    if (which == 6) return activation(gate, which) * (SITU_LINEAR * tanhf(up / SITU_LINEAR));
#endif
    return activation(gate, which) * (which == 5 ? (up == up ? fminf(7.0f, fmaxf(-7.0f, up)) : up) + 1.0f : up);
}

// A scaled attention score as the softmax takes it. A model that soft-caps its scores
// (Gemma 2) has every kernel that scores keys compiled with its cap, -DSOFT_CAP=50.0f, and
// each score bent to cap * tanh(s / cap): nearly s where it is small, never beyond the cap
// either way. Without the define, softmax receives the original scaled score.
#ifdef SOFT_CAP
#define CAPPED(s) ((SOFT_CAP) * tanhf((s) / (SOFT_CAP)))
#else
#define CAPPED(s) (s)
#endif

// Normalize a partial numerator after every real key has contributed. Rescale
// to the larger of the two logits so that even an infinite sink is well defined.
__device__ __forceinline__ float sink_div(float value, float sum, float top, const float* sinks, int head) {
    if (!sinks) return value / sum;
    // A disabled sink has zero mass. A positive infinite sink ties an infinite
    // score just as two real scores do. Neither tie can use infinity - infinity.
    const float sink = sinks[head];
    if (sink == top) return value / (sum + (sink == __int_as_float(0xff800000) ? 0.0f : 1.0f));
    const float delta = sink - top;
    if (delta <= 0.0f) return value / (sum + expf(delta));
    const float keep = expf(-delta);
    return (value * keep) / (1.0f + sum * keep);
}

// The sum over a block of each thread's `v`. `partial` is shared scratch of one float per warp,
// and every thread of the block takes part. The block is whole warps, which every launch rounds
// its threads up to. Every call is a barrier, also for a block of one warp: callers read shared
// memory that other threads wrote before the sum (chosen.cu).
__device__ __forceinline__ float block_sum(float v, float* partial) {
    v = warp_sum(v);
    if (threadIdx.x % WARP == 0) partial[threadIdx.x / WARP] = v;
    __syncthreads();
    float s = 0.0f;
    for (int i = 0; i < blockDim.x / WARP; i++) s += partial[i];
    __syncthreads();
    return s;
}

// The largest of each thread's `v` over a block; `partial` as for block_sum.
__device__ __forceinline__ float block_max(float v, float* partial) {
    for (int o = WARP / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    if (threadIdx.x % WARP == 0) partial[threadIdx.x / WARP] = v;
    __syncthreads();
    float most = partial[0];
    for (int i = 1; i < blockDim.x / WARP; i++) most = fmaxf(most, partial[i]);
    __syncthreads();
    return most;
}

// Where a row is that belongs to a sequence of its own (many sequences that advance by one
// token each): its cache and its position there.
struct RowPlace {
    __half* k;     // keys of the row's sequence, all layers
    __half* v;     // and its values
    long long pos; // the row's position in its sequence
};

// Exclusive right edge for a query at here - 1. A negative end selects the text encoder's
// centered window. The host passes radius + 1 as window so the two endpoints are included.
__device__ __forceinline__ int attention_until(int here, int window, int end) {
    return end == 0 ? here : end > 0 ? end : here + min(window - 1, -end - here);
}
