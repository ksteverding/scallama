#!/usr/bin/env python3
"""Hash little-endian float32 values decoded from contiguous GGML MXFP4 blocks."""
import argparse
import ctypes
import hashlib
import math
import struct


def decode(block):
    scale = math.nan if block[0] == 255 else 2.0 ** (block[0] - 127)
    for index in range(32):
        code = (block[1 + index % 16] >> (4 * (index // 16))) & 15
        exponent, mantissa = (code >> 1) & 3, code & 1
        magnitude = 0.5 * mantissa if exponent == 0 else (1 + mantissa / 2) * 2 ** (exponent - 1)
        yield ctypes.c_float((-magnitude if code & 8 else magnitude) * scale).value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("offset", type=int, help="byte offset of the first E8M0 scale")
    parser.add_argument("blocks", type=int)
    args = parser.parse_args()
    digest = hashlib.sha256()
    with open(args.file, "rb") as source:
        source.seek(args.offset)
        for _ in range(args.blocks):
            digest.update(struct.pack("<32f", *decode(source.read(17))))
    print(digest.hexdigest())
