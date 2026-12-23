"""Execute the CUDA IQ1, IQ2 and IQ3 codebook unpackers as ordinary C++ without a GPU."""
import ctypes
import math
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

HEADER = Path(__file__).resolve().parents[2] / "src/main/resources/kernels"
HARNESS = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#define __device__
#define __forceinline__ inline
using u8 = unsigned char;
using s8 = signed char;
using std::isinf;
struct uint2 { unsigned x, y; };
struct uint4 { unsigned x, y, z, w; };
struct float2 { float x, y; };
float2 make_float2(float x, float y) { return {x, y}; }
unsigned __funnelshift_r(unsigned lo, unsigned hi, unsigned shift) {
    return unsigned((((unsigned long long)hi << 32) | lo) >> (shift & 31));
}
uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
using __half = unsigned short;
__half __ushort_as_half(unsigned short h) { return h; }
float __half2float(__half h) {
    const int e = (h >> 10) & 31;
    const float v = std::ldexp(float((h & 1023) + (e ? 1024 : 0)), e ? e - 25 : -24);
    return h & 32768 ? -v : v;
}
#include "iq.cuh"
template <int FMT> unsigned four(const u8* w, size_t group, int point) {
    return iq_four_weights<FMT>(iq_codes<FMT>(iq_block<FMT>(w, group), group & 7), point);
}
template <int FMT> float scale(const u8* w, size_t group, int half) {
    const u8* b = iq_block<FMT>(w, group);
    const float2 both = iq_scales<FMT>(b, iq_codes<FMT>(b, group & 7));
    return half ? both.y : both.x;
}
template <int FMT> uint4 sixteen(const u8* w, size_t group, int half) {
    return iq_half_group<FMT>(iq_codes<FMT>(iq_block<FMT>(w, group), group & 7), half);
}
#define FOR_FORMAT(NAME, ...) \
    (fmt == 16 ? NAME<16>(__VA_ARGS__) : fmt == 17 ? NAME<17>(__VA_ARGS__) : fmt == 18 ? NAME<18>(__VA_ARGS__) \
     : fmt == 21 ? NAME<21>(__VA_ARGS__) : fmt == 22 ? NAME<22>(__VA_ARGS__) : NAME<29>(__VA_ARGS__))
extern "C" unsigned point_word(int fmt, const u8* w, size_t group, int point) { return FOR_FORMAT(four, w, group, point); }
extern "C" float group_scale(int fmt, const u8* w, size_t group, int half) { return FOR_FORMAT(scale, w, group, half); }
extern "C" void tile_half(int fmt, const u8* w, size_t group, int half, unsigned* out) {
    const uint4 v = FOR_FORMAT(sixteen, w, group, half);
    out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
}
"""

BLOCK = {16: 66, 17: 74, 18: 98, 21: 110, 22: 82, 29: 56}


def tables():
    text = (HEADER / "iq.cuh").read_text()
    def words(name):
        body = re.search(rf"{name}\[\d+\]\s*=\s*\{{(.*?)\}};", text, re.S).group(1)
        return [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", body)]
    iq3xxs = words("IQ3XXS_GRID")
    iq3s = words("IQ3S_GRID")
    def pairs(name):
        flat = words(name)
        return [flat[2 * i] | (flat[2 * i + 1] << 32) for i in range(len(flat) // 2)]
    return iq3xxs, iq3s, pairs("IQ2XXS_GRID"), pairs("IQ2XS_GRID"), pairs("IQ2S_GRID"), words("IQ1M_GRID")


IQ3XXS, IQ3S, IQ2XXS, IQ2XS, IQ2S, IQ1M = tables()


def signs(index):
    return index | ((bin(index).count("1") & 1) << 7)


def signed4(value, sign):
    out = 0
    for j in range(4):
        byte = (value >> (8 * j)) & 0xFF
        if (sign >> j) & 1:
            byte = (-byte) & 0xFF
        out |= byte << (8 * j)
    return out


def ref_point(fmt, data, group, point):
    block, g = divmod(group, 8)
    base = block * BLOCK[fmt]
    if fmt == 16:
        qs = base + 2 + 8 * g
        aux0, aux1 = struct.unpack_from("<II", data, qs)
        l, part = divmod(point, 2)
        sign = signs((aux1 >> (7 * l)) & 127)
        word = (IQ2XXS[(aux0 >> (8 * l)) & 255] >> (32 * part)) & 0xFFFFFFFF
        return signed4(word, sign >> (4 * part))
    if fmt == 17:
        qs = base + 2 + 8 * g
        l, part = divmod(point, 2)
        q = struct.unpack_from("<H", data, qs + 2 * l)[0]
        word = (IQ2XS[q & 511] >> (32 * part)) & 0xFFFFFFFF
        return signed4(word, signs(q >> 9) >> (4 * part))
    if fmt == 22:
        l, part = divmod(point, 2)
        qh = data[base + 66 + g]
        index = data[base + 2 + 4 * g + l] | ((qh << (8 - 2 * l)) & 0x300)
        word = (IQ2S[index] >> (32 * part)) & 0xFFFFFFFF
        return signed4(word, data[base + 34 + 4 * g + l] >> (4 * part))
    if fmt == 29:
        l, part = divmod(point, 2)
        high = data[base + 32 + 2 * g + l // 2] >> (4 * (l % 2))
        grid = IQ1M[data[base + 4 * g + l] | ((high & 7) << 8)] >> (8 * part)
        levels = [8 * (((grid >> (2 * j)) & 3) - 1) + (-1 if high & 8 else 1) for j in range(4)]
        return sum((v & 255) << (8 * j) for j, v in enumerate(levels))
    if fmt == 18:
        qs = base + 2 + 8 * g
        aux = struct.unpack_from("<I", data, base + 66 + 4 * g)[0]
        l, which = divmod(point, 2)
        sign = signs((aux >> (7 * l)) & 127)
        return signed4(IQ3XXS[data[qs + 2 * l + which]], sign >> (4 * which))
    p, part = divmod(g, 2)
    qs = base + 2 + 16 * p + 8 * part
    qh = data[base + 66 + 2 * p + part]
    l, which = divmod(point, 2)
    index = data[qs + 2 * l + which] | ((qh << ((7 if which else 8) - 2 * l)) & 256)
    return signed4(IQ3S[index], data[base + 74 + 8 * p + 4 * part + l] >> (4 * which))


def ref_scale(fmt, data, group, half):
    block, g = divmod(group, 8)
    base = block * BLOCK[fmt]
    if fmt == 29:
        sc = struct.unpack_from("<4H", data, base + 48)
        d = struct.unpack("<e", struct.pack("<H", sum((v >> 12) << (4 * i) for i, v in enumerate(sc))))[0]
        return d * 0.125 * (2 * ((sc[g // 2] >> (6 * (g % 2) + 3 * half)) & 7) + 1)
    d = struct.unpack_from("<e", data, base)[0]
    if fmt == 16:
        aux = struct.unpack_from("<I", data, base + 2 + 8 * g + 4)[0]
        return d * (0.5 + (aux >> 28)) * 0.25
    if fmt in (17, 22):
        sc = data[base + (66 if fmt == 17 else 74) + g]
        return d * (0.5 + (sc >> 4 if half else sc & 15)) * 0.25
    if fmt == 18:
        aux = struct.unpack_from("<I", data, base + 66 + 4 * g)[0]
        return d * (0.5 + (aux >> 28)) * 0.5
    p, part = divmod(g, 2)
    sc = data[base + 106 + p]
    return d * (2 * ((sc >> (4 * part)) & 15) + 1)


class IqKernels(unittest.TestCase):
    @unittest.skipUnless(shutil.which("c++"), "requires a C++ compiler")
    def test_device_decoders_match_the_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            cpp = Path(tmp, "iq.cpp")
            cpp.write_text(HARNESS)
            so = Path(tmp, "iq.so")
            subprocess.run(["c++", "-std=c++17", "-O2", "-fno-strict-aliasing", "-shared", "-fPIC",
                            "-I", str(HEADER), str(cpp), "-o", str(so)], check=True)
            lib = ctypes.CDLL(str(so))
            lib.point_word.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
            lib.point_word.restype = ctypes.c_uint32
            lib.group_scale.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
            lib.group_scale.restype = ctypes.c_float
            lib.tile_half.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                                      ctypes.POINTER(ctypes.c_uint32))
            rng = __import__("random").Random(7)
            for fmt in sorted(BLOCK):
                for trial in range(10):
                    blocks = 2
                    data = bytearray(rng.getrandbits(8) for _ in range(blocks * BLOCK[fmt] + 16))
                    for block in range(blocks):
                        scale = rng.choice([0.25, 0.5, 1.0, -0.5, 0.125])
                        if fmt == 29:
                            bits = struct.unpack("<H", struct.pack("<e", scale))[0]
                            for i in range(4):
                                at = block * 56 + 49 + 2 * i
                                data[at] = (data[at] & 15) | (((bits >> (4 * i)) & 15) << 4)
                        else:
                            data[block * BLOCK[fmt]:block * BLOCK[fmt] + 2] = struct.pack("<e", scale)
                    offset = 2 * (trial % 4)
                    buf = ctypes.create_string_buffer(bytes(offset) + bytes(data))
                    w = ctypes.byref(buf, offset)
                    for group in range(blocks * 8):
                        for half in ([0, 1] if fmt in (17, 22, 29) else [0]):
                            got = lib.group_scale(fmt, w, group, half)
                            want = ref_scale(fmt, data, group, half)
                            self.assertEqual(struct.pack("<f", got), struct.pack("<f", want),
                                             (fmt, trial, offset, group, half, got, want))
                        for point in range(8):
                            got = lib.point_word(fmt, w, group, point)
                            want = ref_point(fmt, data, group, point)
                            self.assertEqual(got, want, ("point", fmt, trial, offset, group, point, hex(got), hex(want)))
                        for half in (0, 1):
                            out = (ctypes.c_uint32 * 4)()
                            lib.tile_half(fmt, w, group, half, out)
                            want = [ref_point(fmt, data, group, 4 * half + i) for i in range(4)]
                            self.assertEqual(list(out), want, ("tile", fmt, trial, offset, group, half))


if __name__ == "__main__":
    unittest.main()
