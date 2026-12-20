"""Execute the CUDA MXFP4 and Q4_0 unpackers as ordinary C++ without a GPU."""
import ctypes
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

from mxfp4 import decode

HEADER = Path(__file__).resolve().parents[2] / "src/main/resources/kernels"
HARNESS = """
#include <cmath>
#include <cstdint>
#include <cstring>
#define __device__
#define __forceinline__ inline
using u8 = unsigned char;
using std::isinf;
struct uint4 { unsigned x,y,z,w; };
uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x,y,z,w}; }
float __uint_as_float(unsigned v) { float f; std::memcpy(&f, &v, 4); return f; }

// The integer intrinsics select four bytes from hi:lo, or shift it by up to 32 bits.
unsigned __byte_perm(unsigned lo, unsigned hi, unsigned selector) {
    const uint64_t both = (uint64_t(hi) << 32) | lo;
    unsigned result = 0;
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned byte = (selector >> (4 * i)) & 7;
        result |= unsigned((both >> (8 * byte)) & 255) << (8 * i);
    }
    return result;
}
unsigned __funnelshift_rc(unsigned lo, unsigned hi, unsigned shift) {
    return unsigned(((uint64_t(hi) << 32) | lo) >> (shift < 32 ? shift : 32));
}

// Finite binary16 scales for Q4_0, including subnormals.
using __half = unsigned short;
__half __ushort_as_half(unsigned short h) { return h; }
float __half2float(__half h) {
    const int e = (h >> 10) & 31;
    const float v = std::ldexp(float((h & 1023) + (e ? 1024 : 0)), e ? e - 25 : -24);
    return h & 32768 ? -v : v;
}
#include "mxfp4.cuh"

template <int N> float unpack_block(const u8* src, bool safe, float* dst, signed char* codes, unsigned* packed) {
    for (int i = 0; i < 32; ++i) dst[i] = nib_value<N>(src, i);
    for (int h = 0; h < 2; ++h) {
        auto v = N == 39 ? mx_half_block(src, h) : nib_half_block<N>(src, h);
        std::memcpy(codes + 16 * h, &v, 16);
    }
    float scale;
    unsigned words[4];
    nib_load_block<N>(src, N == 39 || !(uintptr_t(src) & 1), safe, scale, words);
    std::memcpy(packed, words, 16);
    return scale;
}

extern "C" float unpack(int type, const u8* src, bool safe, float* dst, signed char* codes, unsigned* packed) {
    return type == 39 ? unpack_block<39>(src, safe, dst, codes, packed)
                      : unpack_block<2>(src, safe, dst, codes, packed);
}
"""


class Mxfp4Kernels(unittest.TestCase):
    @unittest.skipUnless(shutil.which("c++"), "requires a C++ compiler")
    def test_device_decoder_and_packed_mma_operands(self):
        with tempfile.TemporaryDirectory() as tmp:
            cpp = Path(tmp, "unpack.cpp")
            cpp.write_text(HARNESS)
            so = Path(tmp, "unpack.so")
            subprocess.run(["c++", "-std=c++17", "-O2", "-fno-strict-aliasing", "-shared", "-fPIC", "-I", str(HEADER),
                            str(cpp), "-o", str(so)], check=True)
            unpack = ctypes.CDLL(str(so)).unpack
            unpack.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_bool, ctypes.POINTER(ctypes.c_float),
                               ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint32))
            unpack.restype = ctypes.c_float
            floats = (ctypes.c_float * 32)()
            codes = (ctypes.c_int8 * 32)()
            packed = (ctypes.c_uint32 * 4)()

            def same(ref, got):
                if math.isnan(ref):
                    self.assertTrue(math.isnan(got))
                else:
                    self.assertEqual(struct.pack("<f", got), struct.pack("<f", ref))

            def check(kind, block, shift, scale, values, levels):
                # Both neighbouring aligned words must be readable for the fast load.
                data = ctypes.create_string_buffer(bytes([0xa5]) * (4 + shift) + block + bytes([0x5a]) * 4)
                for safe in (False, True):
                    got = unpack(kind, ctypes.byref(data, 4 + shift), safe, floats, codes, packed)
                    same(scale, got)
                    self.assertEqual(bytes(packed), block[-16:])
                    self.assertEqual(list(codes), levels)
                    for ref, value in zip(values, floats):
                        same(ref, value)

            for e in range(256):
                nibbles = bytes(i | ((15 - i + e) % 16) << 4 for i in range(16))
                block = bytes([e]) + nibbles
                scale = math.nan if e == 255 else 2.0 ** (e - 128)
                levels = [int(2 * v) for v in decode(bytes([127]) + nibbles)]
                check(39, block, e % 16, scale, list(decode(block)), levels)

            for scale in (0.0, -0.0, 2.0 ** -24, -0.03125, 1.5, 65504.0):
                for shift in range(16):
                    nibbles = bytes((i * 29 + shift) % 256 for i in range(16))
                    levels = [((b >> k) & 15) - 8 for k in (0, 4) for b in nibbles]
                    block = struct.pack("<e", scale) + nibbles
                    check(2, block, shift, scale, [scale * q for q in levels], levels)


if __name__ == "__main__":
    unittest.main()
