// The CUDA language as the kernels of scallama use it, for an ordinary C++ compiler. Every
// thread of a block is a fiber of the driver (driver.cpp), which runs it from one point of
// synchronization to the next. What a card leaves undefined is an error here.
#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

struct float2 { float x, y; } __attribute__((aligned(8)));
struct float4 { float x, y, z, w; } __attribute__((aligned(16)));
struct int2 { int x, y; } __attribute__((aligned(8)));
struct int4 { int x, y, z, w; } __attribute__((aligned(16)));
struct uint2 { unsigned x, y; } __attribute__((aligned(8)));
struct uint3 { unsigned x, y, z; };
struct uint4 { unsigned x, y, z, w; } __attribute__((aligned(16)));
struct short4 { short x, y, z, w; } __attribute__((aligned(8)));
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
inline int2 make_int2(int x, int y) { return {x, y}; }
inline int4 make_int4(int x, int y, int z, int w) { return {x, y, z, w}; }
inline uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
inline short4 make_short4(short x, short y, short z, short w) { return {x, y, z, w}; }

namespace soft {
// A value that a thread hands to the others of its warp or block.
struct Slot { unsigned char bytes[16]; bool there; };
struct Thread { uint3 thread, block, blocks, grid; unsigned lane; };
struct Fence { char bytes[256]; };
struct Runtime {
    // Waits for the threads of `mask` in the warp at the same line and gives all their values.
    const Slot* (*warp)(unsigned mask, const void* value, size_t bytes, int line);
    // Waits for every thread of the block; `add` is summed over them.
    int (*block)(int add, int line);
    void (*bar)(int id, int threads, int line);
    // The first thread of a block that comes past a shared variable makes it unreadable garbage, and the fences around it.
    void (*shared)(void* at, size_t bytes, const char* name);
    void (*copy)(void* to, const void* from, int bytes, int real);
    void (*commit)();
    void (*wait)(int pending);
    [[noreturn]] void (*fail)(const char* what, int line);
};
struct Kernel { const char* name; void (*run)(void** args); int count; const unsigned* sizes; };
}
extern "C" { extern soft::Thread* soft_self; extern const soft::Runtime* soft_runtime; extern char soft_anchor; }

#define threadIdx (soft_self->thread)
#define blockIdx (soft_self->block)
#define blockDim (soft_self->blocks)
#define gridDim (soft_self->grid)
#define __device__
#define __forceinline__ inline __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)
#define __constant__ static
#define alignas(n) __attribute__((aligned(n)))
#define LINE_ int line = __builtin_LINE()

// ---- waiting
inline void __syncthreads(LINE_) { soft_runtime->block(0, line); }
inline int __syncthreads_or(int p, LINE_) { return soft_runtime->block(p != 0, line) != 0; }
inline int __syncthreads_count(int p, LINE_) { return soft_runtime->block(p != 0, line); }
inline void __syncwarp(unsigned mask = 0xffffffffu, LINE_) { soft_runtime->warp(mask, nullptr, 0, line); }
inline void __threadfence() {}

namespace soft {
template <class T> inline T taken(const Slot* all, unsigned lane, int line) {
    if (!all[lane].there) soft_runtime->fail("a warp reads the value of a thread that takes no part", line);
    T v; memcpy(&v, all[lane].bytes, sizeof(T)); return v;
}
template <class T> inline const Slot* give(unsigned mask, const T& v, int line) {
    static_assert(sizeof(T) <= 16); return soft_runtime->warp(mask, &v, sizeof(T), line);
}
}
template <class T> inline T __shfl_sync(unsigned mask, T v, int lane, int width = 32, LINE_) {
    const unsigned at = soft_self->lane; const soft::Slot* all = soft::give(mask, v, line);
    return soft::taken<T>(all, (at & ~(width - 1)) | (lane & (width - 1)), line);
}
template <class T> inline T __shfl_xor_sync(unsigned mask, T v, int lane, int width = 32, LINE_) {
    const unsigned at = soft_self->lane; const soft::Slot* all = soft::give(mask, v, line);
    return soft::taken<T>(all, at ^ lane, line);
}
template <class T> inline T __shfl_down_sync(unsigned mask, T v, unsigned by, int width = 32, LINE_) {
    const unsigned at = soft_self->lane; const soft::Slot* all = soft::give(mask, v, line);
    return (at & (width - 1)) + by < (unsigned)width ? soft::taken<T>(all, at + by, line) : v;
}
template <class T> inline T __shfl_up_sync(unsigned mask, T v, unsigned by, int width = 32, LINE_) {
    const unsigned at = soft_self->lane; const soft::Slot* all = soft::give(mask, v, line);
    return (at & (width - 1)) >= by ? soft::taken<T>(all, at - by, line) : v;
}
inline unsigned __ballot_sync(unsigned mask, int p, LINE_) {
    const int mine = p != 0; const soft::Slot* all = soft::give(mask, mine, line);
    unsigned r = 0;
    for (int i = 0; i < 32; i++) if (all[i].there && (mask >> i & 1)) r |= (unsigned)soft::taken<int>(all, i, line) << i;
    return r;
}
inline int __any_sync(unsigned mask, int p, LINE_) { return __ballot_sync(mask, p, line) != 0; }
template <class T, class F> inline T soft_reduce(unsigned mask, T v, F f, int line) {
    const soft::Slot* all = soft::give(mask, v, line); bool first = true; T r = v;
    for (int i = 0; i < 32; i++) if (all[i].there && (mask >> i & 1)) {
        const T other = soft::taken<T>(all, i, line); r = first ? other : f(r, other); first = false;
    }
    return r;
}
template <class T> inline T __reduce_max_sync(unsigned mask, T v, LINE_) { return soft_reduce(mask, v, [](T a, T b) { return a > b ? a : b; }, line); }
template <class T> inline T __reduce_min_sync(unsigned mask, T v, LINE_) { return soft_reduce(mask, v, [](T a, T b) { return a < b ? a : b; }, line); }

// ---- memory
template <class T> inline T __ldcg(const T* p) { return *p; }
template <class T> inline T __ldg(const T* p) { return *p; }
template <class T> inline T atomicAdd(T* p, T v) { const T old = *p; *p = old + v; return old; }

// ---- bits
template <class To, class From> inline To soft_bits(From v) { static_assert(sizeof(To) == sizeof(From)); To r; memcpy(&r, &v, sizeof r); return r; }
inline float __int_as_float(int v) { return soft_bits<float>(v); }
inline float __uint_as_float(unsigned v) { return soft_bits<float>(v); }
inline int __float_as_int(float v) { return soft_bits<int>(v); }
inline unsigned __float_as_uint(float v) { return soft_bits<unsigned>(v); }
inline double __longlong_as_double(long long v) { return soft_bits<double>(v); }
inline long long __double_as_longlong(double v) { return soft_bits<long long>(v); }
inline int __double2loint(double v) { return (int)(unsigned)soft_bits<unsigned long long>(v); }
inline int __double2hiint(double v) { return (int)(soft_bits<unsigned long long>(v) >> 32); }
inline double __hiloint2double(int hi, int lo) { return soft_bits<double>((unsigned long long)(unsigned)hi << 32 | (unsigned)lo); }
inline int __popc(unsigned v) { return __builtin_popcount(v); }
inline int __clz(unsigned v) { return v ? __builtin_clz(v) : 32; }
inline int __clzll(unsigned long long v) { return v ? __builtin_clzll(v) : 64; }
inline int __ffs(int v) { return __builtin_ffs(v); }
inline unsigned __brev(unsigned v) { unsigned r = 0; for (int i = 0; i < 32; i++) r |= (v >> i & 1u) << (31 - i); return r; }
inline unsigned __funnelshift_r(unsigned lo, unsigned hi, unsigned by) { return (unsigned)(((unsigned long long)hi << 32 | lo) >> (by & 31)); }
inline unsigned __funnelshift_rc(unsigned lo, unsigned hi, unsigned by) { return (unsigned)(((unsigned long long)hi << 32 | lo) >> (by < 32 ? by : 32)); }
inline unsigned __byte_perm(unsigned x, unsigned y, unsigned s) {
    const unsigned long long both = (unsigned long long)y << 32 | x; unsigned r = 0;
    for (int i = 0; i < 4; i++) r |= (unsigned)(both >> ((s >> 4 * i & 7) * 8) & 0xff) << 8 * i;
    return r;
}

// ---- arithmetic. A product that must not be fused with a sum passes an empty statement.
#if defined(__x86_64__)
#define SOFT_KEEP(v) __asm__ volatile("" : "+x"(v))
#else
#define SOFT_KEEP(v) __asm__ volatile("" : "+w"(v))
#endif
template <class T> inline T soft_kept(T v) { SOFT_KEEP(v); return v; }
inline float __fmul_rn(float a, float b) { return soft_kept(a * b); }
inline float __fadd_rn(float a, float b) { return soft_kept(soft_kept(a) + soft_kept(b)); }
inline float __fsub_rn(float a, float b) { return soft_kept(soft_kept(a) - soft_kept(b)); }
inline float __fdiv_rn(float a, float b) { return soft_kept(a / b); }
inline float __fsqrt_rn(float a) { return sqrtf(a); }
inline float __fmaf_rn(float a, float b, float c) { return fmaf(a, b, c); }
inline double __dadd_rn(double a, double b) { return soft_kept(soft_kept(a) + soft_kept(b)); }
inline double __dsub_rn(double a, double b) { return soft_kept(soft_kept(a) - soft_kept(b)); }
inline double __dmul_rn(double a, double b) { return soft_kept(a * b); }
inline double __ddiv_rn(double a, double b) { return soft_kept(a / b); }
inline double __dsqrt_rn(double a) { return sqrt(a); }
inline double __fma_rn(double a, double b, double c) { return fma(a, b, c); }
inline double __ll2double_rn(long long v) { return (double)v; }
inline float __double2float_rn(double v) { return (float)v; }
// The sum of two floats is exact in double, except where they are too far apart: then the smaller
// one is below the last place, and its sign alone decides (fma keeps it as the sum's remainder).
inline float soft_directed(float a, float b, bool up) {
    const float r = soft_kept(a + b);
    if (!isfinite(r)) return r;
    const float t = soft_kept(r - a), e = soft_kept(soft_kept(a - soft_kept(r - t)) + soft_kept(b - t));
    return up ? (e > 0 ? nextafterf(r, INFINITY) : r) : (e < 0 ? nextafterf(r, -INFINITY) : r);
}
inline float __fadd_ru(float a, float b) { return soft_directed(a, b, true); }
inline float __fsub_rd(float a, float b) { return soft_directed(a, -b, false); }
inline int __float2int_rn(float v) { // the nearest even, held inside an int; NaN is 0
    return v != v ? 0 : v >= 2147483648.0f ? 2147483647 : v <= -2147483648.0f ? -2147483647 - 1 : (int)nearbyintf(v);
}
inline float rsqrtf(float v) { return 1.0f / sqrtf(v); }
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
inline unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }
inline unsigned min(int a, unsigned b) { return min((unsigned)a, b); }
inline unsigned min(unsigned a, int b) { return min(a, (unsigned)b); }
inline unsigned max(int a, unsigned b) { return max((unsigned)a, b); }
inline unsigned max(unsigned a, int b) { return max(a, (unsigned)b); }
inline long long min(long long a, long long b) { return a < b ? a : b; }
inline long long max(long long a, long long b) { return a > b ? a : b; }
inline size_t min(size_t a, size_t b) { return a < b ? a : b; }
inline size_t max(size_t a, size_t b) { return a > b ? a : b; }
inline unsigned long long min(unsigned long long a, unsigned long long b) { return a < b ? a : b; }
inline unsigned long long max(unsigned long long a, unsigned long long b) { return a > b ? a : b; }
inline long min(long a, long b) { return a < b ? a : b; }
inline long max(long a, long b) { return a > b ? a : b; }
inline float min(float a, float b) { return fminf(a, b); }
inline float max(float a, float b) { return fmaxf(a, b); }
inline int abs(int v) { return v < 0 ? -v : v; }
namespace soft {
// Where a kernel for this kind of card has an instruction that came later, as the card's compiler refuses it (translate.py).
#ifdef __CUDA_ARCH__ // a kernel, and not the driver
template <int Least, int Here = __CUDA_ARCH__> inline void since() { static_assert(Here >= Least, "a card of this compute capability does not have the instruction"); }
#endif
inline int dp4a(int a, int b, int c) { for (int i = 0; i < 4; i++) c += (signed char)(a >> 8 * i) * (signed char)(b >> 8 * i); return c; }
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
inline int __dp4a(int a, int b, int c) { return soft::dp4a(a, b, c); }
#endif

// ---- the assembly lines of the kernels, one function to an instruction (translate.py). The layouts are
// those of the matrix fragments in https://docs.nvidia.com/cuda/parallel-thread-execution/
inline unsigned __cvta_generic_to_shared(const void* p) { return (unsigned)((const char*)p - &soft_anchor + 0x40000000); }
namespace soft {
inline char* at(unsigned a, long long by = 0) { return &soft_anchor + ((long long)a - 0x40000000 + by); }
template <class T> inline char* at(T* p, long long by = 0) { return (char*)p + by; }
template <class T> inline void load(T& to, const char* from) { memcpy(&to, from, sizeof(T)); }
template <class T> inline unsigned word(const T& v) { static_assert(sizeof(T) == 4); return soft_bits<unsigned>(v); }
template <class T> inline void put(T& to, unsigned v) { static_assert(sizeof(T) == 4); memcpy(&to, &v, 4); }

// Eight addresses to a matrix, one from each of eight threads: the rows of the matrix.
inline void ldmatrix(int count, bool turned, const char* row, unsigned* out, int line) {
    const Slot* all = give(0xffffffffu, row, line);
    const int group = soft_self->lane / 4, own = soft_self->lane % 4;
    for (int m = 0; m < count; m++) {
        unsigned short v[2];
        for (int i = 0; i < 2; i++) {
            const int r = turned ? own * 2 + i : group, c = turned ? group : own * 2 + i;
            const char* base = taken<const char*>(all, m * 8 + r, line);
            if ((uintptr_t)base & 15) soft_runtime->fail("ldmatrix from an address that is not aligned to 16 bytes", line);
            memcpy(&v[i], base + 2 * c, 2);
        }
        memcpy(&out[m], v, 4);
    }
}
struct Fragments { unsigned a[4], b[2]; };
// The product of the fragments that the 32 threads hold: C + A(16 x K) * B(K x 8), this thread's four values.
template <int K, class E, class S, class GetA, class GetB>
inline void mma(const unsigned* a, int na, const unsigned* b, int nb, S* c, GetA getA, GetB getB, int line) {
    struct Eight { unsigned v[4]; } x{}, y{};
    memcpy(x.v, a, 4 * na); memcpy(y.v, b, 4 * nb);
    Eight A[32], B[32];
    const Slot* all = give(0xffffffffu, x, line); for (int t = 0; t < 32; t++) A[t] = taken<Eight>(all, t, line);
    all = give(0xffffffffu, y, line); for (int t = 0; t < 32; t++) B[t] = taken<Eight>(all, t, line);
    const int group = soft_self->lane / 4, own = soft_self->lane % 4;
    for (int i = 0; i < 4; i++) {
        const int row = i < 2 ? group : group + 8, col = own * 2 + (i & 1);
        E sum = 0;
        for (int k = 0; k < K; k++) sum += getA((const void*)A, row, k) * getB((const void*)B, k, col);
        c[i] = (S)(c[i] + sum);
    }
}
typedef unsigned Words[4];
inline float half(const Words* m, int t, int i) { _Float16 v; memcpy(&v, (const char*)m[t] + 2 * i, 2); return (float)v; }
template <class T> inline int byte(const Words* m, int t, int i) { T v; memcpy(&v, (const char*)m[t] + i, 1); return v; }
// Which thread holds the element, and as which of its elements: the page's formulas the other way round.
inline float half_a(const void* m, int r, int c) { return half((const Words*)m, r % 8 * 4 + c % 8 / 2, (c / 8) * 4 + (r / 8) * 2 + c % 2); }
inline float half_b(const void* m, int r, int c) { return half((const Words*)m, c * 4 + r % 8 / 2, (r / 8) * 2 + r % 2); }
template <class T> inline int byte_a16(const void* m, int r, int c) { return byte<T>((const Words*)m, r % 8 * 4 + c / 4, (r / 8) * 4 + c % 4); }
template <class T> inline int byte_b16(const void* m, int r, int c) { return byte<T>((const Words*)m, c * 4 + r / 4, r % 4); }
template <class T> inline int byte_a32(const void* m, int r, int c) { return byte<T>((const Words*)m, r % 8 * 4 + c % 16 / 4, (c / 16) * 8 + (r / 8) * 4 + c % 4); }
template <class T> inline int byte_b32(const void* m, int r, int c) { return byte<T>((const Words*)m, c * 4 + r % 16 / 4, (r / 16) * 4 + r % 4); }
}
#define PTX_LDMATRIX(COUNT, TURNED, ...) template <class... T> inline void ptx_ldmatrix_sync_aligned_m8n8_x##COUNT##__VA_ARGS__##_b16(int line, T&&... all) { soft::ldmatrix_call<COUNT, TURNED>(line, all...); }
namespace soft {
template <int N, bool TURNED, class R, class A> inline void ldmatrix_call(int line, R& a, A p) requires(N == 1) { unsigned o[1]; ldmatrix(1, TURNED, at(p), o, line); put(a, o[0]); }
template <int N, bool TURNED, class R, class A> inline void ldmatrix_call(int line, R& a, R& b, A p) requires(N == 2) { unsigned o[2]; ldmatrix(2, TURNED, at(p), o, line); put(a, o[0]); put(b, o[1]); }
template <int N, bool TURNED, class R, class A> inline void ldmatrix_call(int line, R& a, R& b, R& c, R& d, A p) requires(N == 4) {
    unsigned o[4]; ldmatrix(4, TURNED, at(p), o, line); put(a, o[0]); put(b, o[1]); put(c, o[2]); put(d, o[3]); }
}
PTX_LDMATRIX(1, false) PTX_LDMATRIX(2, false) PTX_LDMATRIX(4, false)
PTX_LDMATRIX(1, false, _shared) PTX_LDMATRIX(2, false, _shared) PTX_LDMATRIX(4, false, _shared)
PTX_LDMATRIX(2, true, _trans) PTX_LDMATRIX(4, true, _trans) PTX_LDMATRIX(2, true, _trans_shared) PTX_LDMATRIX(4, true, _trans_shared)
template <class D, class A> inline void ptx_movmatrix_sync_aligned_m8n8_trans_b16(int line, D& d, A a) {
    const unsigned in = soft::word(a); const soft::Slot* all = soft::give(0xffffffffu, in, line);
    const int group = soft_self->lane / 4, own = soft_self->lane % 4; unsigned r = 0;
    for (int i = 0; i < 2; i++) r |= (soft::taken<unsigned>(all, (own * 2 + i) * 4 + group / 2, line) >> (group % 2 * 16) & 0xffff) << 16 * i;
    soft::put(d, r);
}
template <class D, class A, class B, class C> inline void ptx_mma_sync_aligned_m16n8k16_row_col_f32_f16_f16_f32(
    int line, D& d0, D& d1, D& d2, D& d3, A a0, A a1, A a2, A a3, B b0, B b1, C c0, C c1, C c2, C c3) {
    const unsigned a[] = {soft::word(a0), soft::word(a1), soft::word(a2), soft::word(a3)}, b[] = {soft::word(b0), soft::word(b1)};
    float c[] = {c0, c1, c2, c3};
    soft::mma<16, float>(a, 4, b, 2, c, soft::half_a, soft::half_b, line); d0 = c[0]; d1 = c[1]; d2 = c[2]; d3 = c[3];
}
template <class D, class A, class B, class C> inline void ptx_mma_sync_aligned_m16n8k16_row_col_f16_f16_f16_f16(
    int line, D& d0, D& d1, A a0, A a1, A a2, A a3, B b0, B b1, C c0, C c1) {
    const unsigned a[] = {soft::word(a0), soft::word(a1), soft::word(a2), soft::word(a3)}, b[] = {soft::word(b0), soft::word(b1)};
    const unsigned in[] = {soft::word(c0), soft::word(c1)}; _Float16 c[4]; memcpy(c, in, 8);
    soft::mma<16, float>(a, 4, b, 2, c, soft::half_a, soft::half_b, line);
    unsigned out[2]; memcpy(out, c, 8); soft::put(d0, out[0]); soft::put(d1, out[1]);
}
#define PTX_MMA_K16(AT, BT, A8, B8) template <class D, class A, class B, class C> inline void ptx_mma_sync_aligned_m16n8k16_row_col_s32_##AT##_##BT##_s32( \
    int line, D& d0, D& d1, D& d2, D& d3, A a0, A a1, B b0, C c0, C c1, C c2, C c3) { \
    const unsigned a[] = {soft::word(a0), soft::word(a1)}, b[] = {soft::word(b0)}; int c[] = {(int)c0, (int)c1, (int)c2, (int)c3}; \
    soft::mma<16, int>(a, 2, b, 1, c, soft::byte_a16<A8>, soft::byte_b16<B8>, line); d0 = c[0]; d1 = c[1]; d2 = c[2]; d3 = c[3]; }
#define PTX_MMA_K32(AT, BT, A8, B8) template <class D, class A, class B, class C> inline void ptx_mma_sync_aligned_m16n8k32_row_col_s32_##AT##_##BT##_s32( \
    int line, D& d0, D& d1, D& d2, D& d3, A a0, A a1, A a2, A a3, B b0, B b1, C c0, C c1, C c2, C c3) { \
    const unsigned a[] = {soft::word(a0), soft::word(a1), soft::word(a2), soft::word(a3)}, b[] = {soft::word(b0), soft::word(b1)}; \
    int c[] = {(int)c0, (int)c1, (int)c2, (int)c3}; \
    soft::mma<32, int>(a, 4, b, 2, c, soft::byte_a32<A8>, soft::byte_b32<B8>, line); d0 = c[0]; d1 = c[1]; d2 = c[2]; d3 = c[3]; }
PTX_MMA_K16(s8, u8, signed char, unsigned char) PTX_MMA_K16(s8, s8, signed char, signed char) PTX_MMA_K16(u8, s8, unsigned char, signed char)
PTX_MMA_K32(s8, u8, signed char, unsigned char) PTX_MMA_K32(s8, s8, signed char, signed char) PTX_MMA_K32(u8, s8, unsigned char, signed char)
template <class T, class F> inline void ptx_cp_async_cg_shared_global(int line, T to, F from, int bytes, int real = -1) {
    if (((uintptr_t)soft::at(to) | (uintptr_t)soft::at(from)) & (bytes - 1)) soft_runtime->fail("cp.async of an address that is not aligned to its size", line);
    soft_runtime->copy(soft::at(to), soft::at(from), bytes, real < 0 ? bytes : real);
}
template <class T, class F> inline void ptx_cp_async_ca_shared_global(int line, T to, F from, int bytes, int real = -1) { ptx_cp_async_cg_shared_global(line, to, from, bytes, real); }
inline void ptx_cp_async_commit_group(int) { soft_runtime->commit(); }
inline void ptx_cp_async_wait_group(int, int pending) { soft_runtime->wait(pending); }
inline void ptx_bar_sync(int line, int id, int threads) { soft_runtime->bar(id, threads, line); }
template <class R, class A> inline void ptx_ld_shared_u8(int, R& r, A p) { unsigned char v; soft::load(v, soft::at(p)); r = v; }
template <class R, class A> inline void ptx_ld_shared_u32(int, R& r, A p) { soft::load(r, soft::at(p)); }
template <class R, class A> inline void ptx_ld_shared_f32(int, R& r, A p) { soft::load(r, soft::at(p)); }
template <class R, class A> inline void ptx_ld_shared_v2_f32(int, R& a, R& b, A p) { soft::load(a, soft::at(p)); soft::load(b, soft::at(p, 4)); }
template <class R, class A> inline void ptx_ld_shared_v4_f32(int, R& a, R& b, R& c, R& d, A p) { soft::load(a, soft::at(p)); soft::load(b, soft::at(p, 4)); soft::load(c, soft::at(p, 8)); soft::load(d, soft::at(p, 12)); }
template <class R, class A> inline void ptx_ld_shared_v4_u32(int, R& a, R& b, R& c, R& d, A p) { ptx_ld_shared_v4_f32(0, a, b, c, d, p); }
template <class R, class A> inline void ptx_ld_global_cs_v4_u32(int, R& a, R& b, R& c, R& d, A p) { ptx_ld_shared_v4_f32(0, a, b, c, d, p); }
template <class R, class A> inline void ptx_ld_global_cs_u16(int, R& r, A p) { unsigned short v; soft::load(v, soft::at(p)); r = v; }
template <class A, class V> inline void ptx_st_shared_f32(int, A p, V v) { memcpy(soft::at(p), &v, 4); }
template <class A, class V, class W, class X, class Y> inline void ptx_st_shared_v4_u32(int, A p, V a, W b, X c, Y d) { const unsigned v[] = {soft::word(a), soft::word(b), soft::word(c), soft::word(d)}; memcpy(soft::at(p), v, 16); }
template <class R, class A> inline void ptx_atom_acq_rel_gpu_global_add_s32(int, R& r, A p, int v) { int* at = (int*)soft::at(p); r = *at; *at += v; }
template <class R> inline void ptx_mov_u32(int, R& r, unsigned v) { soft::put(r, v); }
template <class R> inline void ptx_max_NaN_f32(int, R& r, float a, float b) { r = a != a || b != b ? NAN : fmaxf(a, b); }
template <class R> inline void ptx_ex2_approx_ftz_f32(int, R& r, float a) { const float v = exp2f(a); r = fabsf(v) < 0x1p-126f ? 0.0f : v; }
template <class R> inline void ptx_dp4a_s32_s32(int, R& r, int a, int b, int c) { r = soft::dp4a(a, b, c); }
template <class R> inline void ptx_dp2a_lo_s32_s32(int, R& r, int a, int b, int c) { r = c + (short)a * (signed char)b + (short)(a >> 16) * (signed char)(b >> 8); }
template <class R> inline void ptx_dp2a_hi_s32_s32(int, R& r, int a, int b, int c) { r = c + (short)a * (signed char)(b >> 16) + (short)(a >> 16) * (signed char)(b >> 24); }

// ---- a kernel's name with a function that takes its arguments as the driver gets them
namespace soft {
template <size_t... I> struct Indices {};
template <size_t N, size_t... I> struct Upto : Upto<N - 1, N - 1, I...> {};
template <size_t... I> struct Upto<0, I...> { typedef Indices<I...> type; };
template <auto F> struct Entry;
template <class... A, void (*F)(A...)> struct Entry<F> {
    static constexpr unsigned sizes[sizeof...(A) + 1] = {sizeof(A)..., 0};
    template <size_t... I> static void call(void** args, Indices<I...>) { F(*(typename Plain<A>::type*)args[I]...); }
    template <class T> struct Plain { typedef T type; };
    static void run(void** args) { call(args, typename Upto<sizeof...(A)>::type()); }
    static constexpr Kernel of(const char* name) { return {name, run, sizeof...(A), sizes}; }
};
}
#define __global__ __soft_global__
#define __shared__ __soft_shared__
#define __cdecl
extern "C" { extern char soft_room[]; }
