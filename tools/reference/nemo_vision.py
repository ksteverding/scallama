#!/usr/bin/env python3
"""Generate the random Pixtral and NemoChonk reference with NumPy in float64.

    OPENBLAS_NUM_THREADS=1 python3 tools/reference/nemo_vision.py target/vision.json

The decoder uses the four layers and F32 weights of tiny.gguf. The three
pictures use a 12-pixel limit, 2-pixel patches and a 2 by 2 merger.
In parts, -1 and -2 denote pictures. The IDs record all expanded positions.
"""

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np


FIXTURE = Path(__file__).resolve().parents[2] / "src/test/resources/nemochonk"
# The tiny vocabulary spells settings one character at a time. Its first 29
# entries are controls. This character order avoids tied index scores.
SETTINGS = '{"reasoning_effort": "high"}'
ALPHABET = 'abz "f{ri_g}nse:oth'
PREFIX = [1, 19, *(29 + ALPHABET.index(c) for c in SETTINGS), 20, 3]
PROMPTS = {
    "one": [*PREFIX, -1, 4],
    "two": [*PREFIX, -1, -2, 4],
    "nonsquare": [*PREFIX, -2, 4],
    "around": [*PREFIX, 29, -1, 31, 4],
}
BREAK = "v.token_embd.img_break"


def tiny(f):
    """Read just the GGUF types used by the text fixture."""
    def read(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

    def string():
        return f.read(read("Q")[0]).decode()

    def skip(kind):
        if kind == 9:
            subtype, count = read("IQ")
            for _ in range(count):
                skip(subtype)
        elif kind == 8:
            string()
        else:
            read({4: "I", 5: "i", 6: "f", 7: "?"}[kind])

    magic, version, count, fields = read("4sIQQ")
    assert magic == b"GGUF" and version == 3
    for _ in range(fields):
        string()
        skip(read("I")[0])
    directory = {}
    for _ in range(count):
        name = string().removesuffix(".weight")
        dims = read("Q" * read("I")[0])
        kind, offset = read("IQ")
        assert kind == 0
        directory[name] = (tuple(d for d in reversed(dims) if d != 1), offset)
    f.read(-f.tell() % 32)
    data = f.read()
    return {name: np.frombuffer(data, "<f4", math.prod(shape), offset).reshape(shape).astype(float)
            for name, (shape, offset) in directory.items()}


def group(weights, prefix):
    return {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}


def rms(x, gain, eps=1e-5):
    return x * gain / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + eps)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def projector(rng):
    weights = {}

    def matrix(name, *shape):
        weights[name] = rng.normal(0, 0.85 / math.sqrt(math.prod(shape[1:])), shape)

    def gain(name):
        weights[name] = rng.uniform(0.8, 1.2, 16)

    matrix("v.patch_embd", 16, 3, 2, 2)
    gain("v.pre_ln")
    for i in range(2):
        p = f"v.blk.{i}."
        gain(p + "ln1")
        gain(p + "ln2")
        for part in ("q", "k", "v", "out"):
            matrix(p + "attn_" + part, 16, 16)
        matrix(p + "ffn_gate", 32, 16)
        matrix(p + "ffn_up", 32, 16)
        matrix(p + "ffn_down", 16, 32)
    gain("mm.input_norm")
    matrix("mm.patch_merger", 16, 64)
    matrix("mm.1", 32, 16)
    matrix("mm.2", 32, 32)
    weights[BREAK] = rng.normal(0, 0.4, 32)
    return {name: x.astype(np.float32).astype(float) for name, x in weights.items()}


def resize_axis(size, target):
    # Cubic convolution with a = -0.75. Fold the weights of outlying samples
    # onto the first and last columns of this linear map.
    source = (np.arange(target) + 0.5) * size / target - 0.5
    sample = np.arange(-2, size + 2)
    d = np.abs(source[:, None] - sample)
    weights = np.where(d < 1, 1 - 2.25*d**2 + 1.25*d**3,
                       np.where(d < 2, -0.75 * (d - 1) * (d - 2)**2, 0))
    return weights @ np.eye(size)[sample.clip(0, size - 1)]


def encode(rgb, w, swap_axes=False, patch_major=False):
    h, width, _ = rgb.shape
    scale = max(1, max(h, width) / 12)
    ny, nx = (2 * math.ceil(max(1, round(n / scale)) / 4) for n in (h, width))
    resize_y, resize_x = resize_axis(h, 2*ny), resize_axis(width, 2*nx)
    pixels = np.einsum("yh,xw,hwc->yxc", resize_y, resize_x, rgb)
    pixels = (pixels / 255 - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
    patches = pixels.reshape(ny, 2, nx, 2, 3).transpose(0, 2, 4, 1, 3).reshape(-1, 12)
    product = patches @ w["v.patch_embd"].reshape(16, 12).T
    x = rms(product, w["v.pre_ln"])
    trace = dict(width=width, height=h, columns=nx//2, rgb=rgb, pixels=patches, patches=product, normalized=x)

    # Even frequency indices belong to rows, odd indices to columns.
    coords = np.indices((ny, nx)).reshape(2, -1)
    row, col = coords[::-1] if swap_axes else coords
    freq = 10000.0 ** (-2 * np.arange(4) / 8)
    phase = np.concatenate([np.outer(row, freq[::2]), np.outer(col, freq[1::2])], axis=1)

    def rotate(a):
        pairs = a.reshape(-1, 2, 4, 2)
        z = (pairs[..., 0] + 1j * pairs[..., 1]) * np.exp(1j * phase[:, None, :])
        return np.stack([z.real, z.imag], axis=-1).reshape(-1, 2, 8)

    for i in range(2):
        b = group(w, f"v.blk.{i}.")
        u = rms(x, b["ln1"])
        q, k = (rotate(u @ b["attn_" + name].T) for name in ("q", "k"))
        if i == 0:
            trace.update(q=q, k=k)
        v = (u @ b["attn_v"].T).reshape(-1, 2, 8)
        score = np.einsum("ihd,jhd->hij", q, k) / math.sqrt(8)
        attention = np.einsum("hij,jhd->ihd", softmax(score), v)
        x = x + attention.reshape(-1, 16) @ b["attn_out"].T
        u = rms(x, b["ln2"])
        gate = u @ b["ffn_gate"].T
        x = x + (gate * sigmoid(gate) * (u @ b["ffn_up"].T)) @ b["ffn_down"].T
        trace[f"block{i}"] = x

    grid = rms(x, w["mm.input_norm"]).reshape(ny//2, 2, nx//2, 2, 16)
    axes = (0, 2, 1, 3, 4) if patch_major else (0, 2, 4, 1, 3)
    merged = grid.transpose(axes).reshape(-1, 64) @ w["mm.patch_merger"].T
    z = merged @ w["mm.1"].T
    gelu = 0.5 * z * (1 + np.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z**3)))
    projected = gelu @ w["mm.2"].T
    rows = np.insert(projected, np.arange(nx//2, len(projected), nx//2), w[BREAK], axis=0)
    trace.update(merged=merged, projected=projected, rows=rows)
    return trace


def recurrent(x, w):
    def unit(a):
        return a / np.sqrt((a**2).sum(axis=-1, keepdims=True) + 1e-6)

    n = len(x)
    raw = np.concatenate([x @ w["attn_" + c].T for c in "qkv"], axis=1)
    history = np.lib.stride_tricks.sliding_window_view(np.pad(raw, ((3, 0), (0, 0))), 4, axis=0)
    conv = (history * w["ssm_conv1d"]).sum(axis=-1)
    q, k, v = np.split(conv * sigmoid(conv), [256, 1024], axis=1)
    q = unit(q.reshape(n, 2, 128))
    k = unit(k.reshape(n, 3, 2, 128))
    v = v.reshape(n, 3, 2, 64)
    beta = sigmoid(x @ w["ssm_beta"].T).reshape(n, 3, 2)
    dt = x @ w["ssm_alpha"].T + w["ssm_dt.bias"]
    decay = np.exp(w["ssm_a"] * np.where(dt > 20, dt, np.logaddexp(dt, 0)))
    state = np.zeros((2, 64, 128))
    answers = []
    for t in range(n):
        state *= decay[t, :, None, None]
        for j in range(3):
            key = k[t, j]
            delta = beta[t, j, :, None] * (v[t, j] - np.einsum("hvk,hk->hv", state, key))
            state += delta[:, :, None] * key[:, None, :]
        answers.append(np.einsum("hvk,hk->hv", state, q[t]) / math.sqrt(128))
    gate = (x @ w["attn_gate"].T).reshape(n, 2, 64)
    result = rms(np.array(answers) * gate * sigmoid(gate), w["ssm_norm"].reshape(2, 64))
    return result.reshape(n, -1) @ w["attn_output"].T


def top(scores, count, gaps):
    order = np.argsort(-scores, kind="stable")
    if len(order) > count:
        gaps.append(scores[order[count - 1]] - scores[order[count]])
    return order[:count]


def sparse(x, w, gaps):
    def norm(a, name):
        centered = a - a.mean(axis=-1, keepdims=True)
        return rms(centered, w[name], 1e-6) + w[name + ".bias"]

    q, k, v = (x @ w["attn_" + c].T for c in "qkv")
    keys = norm(x @ w["indexer.attn_k"].T, "indexer.k_norm")
    query = norm(x, "indexer.q_norm") @ w["indexer.attn_q_b"].T
    weights = x @ w["indexer.proj"].T / math.sqrt(128)
    answers = []
    for t in range(len(x)):
        scores = weights[t] @ np.maximum(0, query[t].reshape(4, 32) @ keys[:t+1].T)
        use = top(scores, 3, gaps)
        attn = softmax(q[t].reshape(2, 32) @ k[use].T / math.sqrt(32))
        answers.append((attn @ v[use]).ravel())
    return np.array(answers) @ w["attn_output"].T


def mlp(x, up, down):
    return np.maximum(0, 16 * np.tanh((x @ up.T) / 16))**2 @ down.T


def routed(z, w, gaps):
    p = sigmoid(w["ffn_gate_inp"] @ z)
    use = top(p + w["exp_probs_b.bias"], 2, gaps)
    shares = 3.16 * p[use] / max(2**-14, p[use].sum())
    a = w["ffn_latent_down"] @ z
    experts = [mlp(a, w["ffn_up_exps"][j], w["ffn_down_exps"][j]) for j in use]
    return w["ffn_latent_up"] @ rms(shares @ np.array(experts), w["ffn_routed_norm"])


def decode(inputs, w, gaps):
    streams = np.repeat(inputs[:, None, :], 3, axis=1)
    for layer in range(4):
        b = group(w, f"blk.{layer}.")
        x = rms(b["hc_attn_read"] @ streams, b["attn_norm"])
        if layer >= 2:
            z = rms(b["hc_moe_read"] @ streams, b["ffn_pre_exp_norm"])
        a = sparse(x, b, gaps) if layer == 2 else recurrent(x, b)
        streams = b["hc_attn_mix"] @ streams + b["hc_attn_write"][:, None] * a[:, None, :]
        if layer == 1:
            continue
        y = rms(b["hc_ffn_read"] @ streams, b["ffn_norm"])
        if layer == 0:
            u = mlp(y, b["ffn_up"], b["ffn_down"])
        else:
            shared = mlp(y, b["ffn_up_shexp"], b["ffn_down_shexp"])
            u = shared + np.array([routed(row, b, gaps) for row in z])
        streams = b["hc_ffn_mix"] @ streams + b["hc_ffn_write"][:, None] * u[:, None, :]
    return rms(w["hc_head_read"] @ streams, w["output_norm"]) @ w["output"].T


def expand(parts, images, embedding):
    ids, rows = [], []
    for token in parts:
        if token < 0:
            image = images[-token - 1]
            nx = image["columns"]
            for i, row in enumerate(image["rows"]):
                ids.append(12 if i % (nx + 1) == nx else 10)
                rows.append(row)
            token = 13
        ids.append(token)
        rows.append(embedding[token])
    return ids, np.array(rows)


def difference(label, a, b):
    error = np.max(np.abs(a - b))
    print(f"{label} max absolute difference {error:.9g}")
    return error


def fixture(text):
    embedding = text["token_embd"]
    lines = (FIXTURE / "reference.txt").read_text().splitlines()
    tokens = [int(t) for t in lines[0].split()[1:]]
    reference = np.array([line.split()[1:] for line in lines if line.startswith("logits")], float)
    assert difference("text logits", decode(embedding[tokens], text, []), reference) < 1e-5

    # Reject draws with an ambiguous third indexed position or second expert.
    for seed in range(100):
        rng = np.random.default_rng(seed)
        w = projector(rng)
        images = [encode(rng.integers(256, size=(h, width, 3)), w) for h, width in [(7, 7), (5, 9), (9, 24)]]
        prompts, gaps = [], []
        for name, parts in PROMPTS.items():
            ids, inputs = expand(parts, images, embedding)
            prompts.append(dict(name=name, parts=parts, ids=ids, logits=decode(inputs, text, gaps)))
        if min(gaps) > 1e-4:
            break
    else:
        raise ValueError("No draw with distinct cutoffs")
    print(f"seed {seed}, smallest score gap at a cutoff {min(gaps):.9g}")

    image = images[0]
    for label, choice in [("swapped axes", dict(swap_axes=True)), ("patch order", dict(patch_major=True))]:
        bad = encode(image["rgb"], w, **choice)
        assert difference(label + " projected", image["projected"], bad["projected"]) > 1e-3
    ids, inputs = expand(PROMPTS["one"], images, embedding)
    inputs[np.array(ids) == 12] = embedding[12]
    assert difference("text break logits", prompts[0]["logits"], decode(inputs, text, [])) > 1e-3
    weights = {(k if k == BREAK else k + ".weight"): dict(shape=v.shape, values=v) for k, v in w.items()}
    return dict(weights=weights, images=images, prompts=prompts)


def flat(array):
    if np.issubdtype(array.dtype, np.integer):
        return array.ravel().tolist()
    # Nine significant digits round-trip the F32 weights.
    return [float(f"{v:.9g}") for v in array.ravel()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with (FIXTURE / "tiny.gguf").open("rb") as source:
        result = fixture(tiny(source))
    args.output.write_text(json.dumps(result, default=flat, indent=2, allow_nan=False) + "\n")
