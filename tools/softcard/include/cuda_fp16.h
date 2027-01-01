// The half precision of cuda_fp16.h, as far as the kernels use it.
#pragma once
struct __half {
    unsigned short __x;
    __half() = default;
    __half(float v) { const _Float16 h = (_Float16)v; memcpy(&__x, &h, 2); }
    operator float() const { _Float16 h; memcpy(&h, &__x, 2); return (float)h; }
} __attribute__((aligned(2)));
struct __half2 { __half x, y; } __attribute__((aligned(4)));
struct __half2_raw { unsigned short x, y; __half2_raw(__half2 v) : x(v.x.__x), y(v.y.__x) {} };
typedef __half half;
typedef __half2 half2;
inline float __half2float(__half v) { return (float)v; }
inline __half __float2half(float v) { return __half(v); }
inline __half __float2half_rn(float v) { return __half(v); }
inline __half __ushort_as_half(unsigned short v) { __half h; h.__x = v; return h; }
inline unsigned short __half_as_ushort(__half v) { return v.__x; }
inline __half2 make_half2(__half x, __half y) { return {x, y}; }
inline __half2 __half2half2(__half v) { return {v, v}; }
inline __half2 __floats2half2_rn(float x, float y) { return {__half(x), __half(y)}; }
inline __half2 __float2half2_rn(float v) { return {__half(v), __half(v)}; }
inline float2 __half22float2(__half2 v) { return {(float)v.x, (float)v.y}; }
inline __half2 __low2half2(__half2 a) { return {a.x, a.x}; }
inline __half2 __high2half2(__half2 a) { return {a.y, a.y}; }
inline __half2 __hsub2(__half2 a, __half2 b) { return {__half((float)a.x - (float)b.x), __half((float)a.y - (float)b.y)}; }
inline __half2 __hmul2(__half2 a, __half2 b) { return {__half((float)a.x * (float)b.x), __half((float)a.y * (float)b.y)}; }
// The product of two halves is exact in double, and the sum is rounded once.
inline __half soft_hfma(__half a, __half b, __half c) { const _Float16 r = (_Float16)((double)(float)a * (double)(float)b + (double)(float)c); __half h; memcpy(&h.__x, &r, 2); return h; }
inline __half2 __hfma2(__half2 a, __half2 b, __half2 c) { return {soft_hfma(a.x, b.x, c.x), soft_hfma(a.y, b.y, c.y)}; }
inline __half soft_hpick(__half a, __half b, bool low) { const float x = a, y = b; return x != x || y != y ? __half(NAN) : low == (x < y) ? a : b; }
inline __half2 __hmin2_nan(__half2 a, __half2 b) { return {soft_hpick(a.x, b.x, true), soft_hpick(a.y, b.y, true)}; }
inline __half2 __hmax2_nan(__half2 a, __half2 b) { return {soft_hpick(a.x, b.x, false), soft_hpick(a.y, b.y, false)}; }
