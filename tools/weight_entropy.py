#!/usr/bin/env python3
"""Entropy of the quantized values in a GGUF file's Q4_K and Q6_K tensors.

Shows how much an entropy coder could save over the stored format: the scales and offsets of
each block are counted as incompressible, the 4- or 6-bit values at their measured entropy.
Large tensors are sampled. Needs numpy.

    tools/weight_entropy.py /path/to/model.gguf
"""
import struct, sys, math, mmap
import numpy as np
f = open(sys.argv[1], 'rb'); mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
pos = 0
def rd(fmt):
    global pos
    v = struct.unpack_from('<' + fmt, mm, pos)[0]; pos += struct.calcsize(fmt); return v
def string():
    global pos
    n = rd('Q'); s = mm[pos:pos+n]; pos += n; return s.decode('utf-8', 'replace')
T = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(t):
    if t == 8: return string()
    if t == 9:
        et = rd('I'); n = rd('Q'); return [val(et) for _ in range(n)]
    return rd(T[t])
pos = 8; nt = rd('Q'); nk = rd('Q'); md = {}
for _ in range(nk):
    k = string(); t = rd('I'); md[k] = val(t)
ti = []
for _ in range(nt):
    n = string(); nd = rd('I'); dims = [rd('Q') for _ in range(nd)]; tp = rd('I'); off = rd('Q'); ti.append((n, dims, tp, off))
al = md.get('general.alignment', 32); base = (pos + al - 1) // al * al
def H(counts):
    p = counts[counts > 0] / counts.sum(); return float(-(p * np.log2(p)).sum())
tot = {12: [0, 0.0], 14: [0, 0.0]}
for name, dims, tp, off in ti:
    if tp not in (12, 14) or len(dims) < 2: continue
    elems = int(np.prod(dims)); bb = 144 if tp == 12 else 210
    raw = np.frombuffer(mm, dtype=np.uint8, count=elems // 256 * bb, offset=base + off).reshape(-1, bb)
    if raw.shape[0] > 40000: raw = raw[:: raw.shape[0] // 40000]
    if tp == 12:
        qs = raw[:, 16:]; nib = np.concatenate([qs & 15, qs >> 4], axis=1)
        h1 = H(np.bincount(nib.ravel(), minlength=16))
        nominal = 4.0
    else:
        ql = raw[:, :128].astype(np.uint16); qh = raw[:, 128:192]
        # 6-bit values: low nibble from ql, 2 high bits from qh
        lo = np.concatenate([ql[:, :32] & 15, ql[:, 32:64] & 15, ql[:, :32] >> 4, ql[:, 32:64] >> 4, ql[:, 64:96] & 15, ql[:, 96:] & 15, ql[:, 64:96] >> 4, ql[:, 96:] >> 4], axis=1)
        hi = np.concatenate([(qh[:, :32] >> s) & 3 for s in (0, 2, 4, 6)] + [(qh[:, 32:] >> s) & 3 for s in (0, 2, 4, 6)], axis=1)
        v = lo | (hi.astype(np.uint16) << 4)
        h1 = H(np.bincount(v.ravel(), minlength=64)); nominal = 6.0
    tot[tp][0] += elems; tot[tp][1] += h1 * elems
    if name in ('blk.0.ffn_up.weight', 'blk.10.attn_q.weight', 'blk.20.ffn_down.weight', 'token_embd.weight'): print(f'{name:28s} {"Q4_K" if tp == 12 else "Q6_K"}: entropy {h1:.3f} of {nominal:.0f} bits per weight')
for tp, (w, a) in tot.items():
    if w:
        nominal, side = (4.0, 0.5) if tp == 12 else (6.0, 0.5625)
        print(f'type {"Q4_K" if tp == 12 else "Q6_K"}: {w/1e9:.2f}B weights, mean entropy {a/w:.3f} of {nominal:.0f} value bits; stored {nominal+side:.3f} bpw -> entropy-coded {a/w+side:.3f} bpw ({(a/w+side)/(nominal+side)*100:.0f}%)')
