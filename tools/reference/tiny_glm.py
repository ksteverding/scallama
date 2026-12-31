#!/usr/bin/env python3
"""Generate a GLM-4.7-Flash test model and traces with expanded attention.

    python3 -I tools/reference/tiny_glm.py > target/tiny-glm.json

NumPy is the only dependency. All calculations use float64. Matrix weights
are binary fractions that also fit in float32. For the equations and GGUF
names see research/glm-4.7-flash.md.
"""

import json
import numpy as np

DIM, LAYERS, HEADS, VOCAB = 8, 3, 2, 13
QUERY, RANK, PLAIN, ROTARY, VALUE = 6, 5, 3, 4, 10
DENSE, EXPERT_WIDTH, EXPERTS, USED = 12, 6, 4, 2
EPS, THETA, SCALE = 1e-5, 1_000_000.0, 1.8
SEED = 4701


def weights():
    rng = np.random.default_rng(SEED)
    w = {}

    def put(name, *dims):
        gain = name.endswith("norm")
        w[name + ".weight"] = (1.0 if gain else 0.0) + rng.integers(-16, 17, dims) / 64

    put("token_embd", VOCAB, DIM)
    put("output_norm", DIM)
    put("output", VOCAB, DIM)
    for i in range(LAYERS):
        p = f"blk.{i}."
        put(p + "attn_norm", DIM)
        put(p + "attn_q_a", QUERY, DIM)
        put(p + "attn_q_a_norm", QUERY)
        put(p + "attn_q_b", HEADS * (PLAIN + ROTARY), QUERY)
        put(p + "attn_kv_a_mqa", RANK + ROTARY, DIM)
        put(p + "attn_kv_a_norm", RANK)
        put(p + "attn_k_b", HEADS, RANK, PLAIN)
        put(p + "attn_v_b", HEADS, VALUE, RANK)
        put(p + "attn_output", DIM, HEADS * VALUE)
        put(p + "ffn_norm", DIM)
        if i:
            put(p + "ffn_gate_inp", EXPERTS, DIM)
            w[p + "exp_probs_b.bias"] = rng.integers(-10, 11, EXPERTS) / 64
        groups = [("_exps", (EXPERTS,), EXPERT_WIDTH), ("_shexp", (), EXPERT_WIDTH)]
        for suffix, outer, hidden in groups if i else [("", (), DENSE)]:
            put(p + "ffn_gate" + suffix, *outer, hidden, DIM)
            put(p + "ffn_up" + suffix, *outer, hidden, DIM)
            put(p + "ffn_down" + suffix, *outer, DIM, hidden)

    # Make an accidental use of the block epsilon in the A norms observable.
    w["blk.0.attn_q_a.weight"] /= 128
    w["blk.1.attn_kv_a_mqa.weight"][:RANK] /= 128
    return w


def rms(x, gain, eps=EPS):
    return x * gain / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def attention(w, prefix, u, positions, visible, cut=None):
    """Expand each head's keys and values before computing attention."""
    def weight(name):
        return w[prefix + "attn_" + name + ".weight"]

    def rotate(x, pos):
        angles = pos[:, None] * THETA ** (-np.arange(0, ROTARY, 2) / ROTARY)
        cos, sin = np.cos(angles), np.sin(angles)
        a, b = x[..., ::2], x[..., 1::2]
        return np.stack((a * cos - b * sin, a * sin + b * cos), axis=-1).reshape(x.shape)

    n = len(u)
    a = rms(u @ weight("q_a").T, weight("q_a_norm"), 1e-6)
    q = (a @ weight("q_b").T).reshape(n, HEADS, PLAIN + ROTARY).swapaxes(0, 1)
    q[..., PLAIN:] = rotate(q[..., PLAIN:], positions)
    kv = u @ weight("kv_a_mqa").T
    c = rms(kv[:, :RANK], weight("kv_a_norm"), 1e-6)
    tail = rotate(kv[:, RANK:], positions)
    cache = np.concatenate((c, tail), axis=-1)

    # The GGUF stores the key projection transposed for each head.
    keys = np.concatenate((c @ weight("k_b"), np.broadcast_to(tail, (HEADS, n, ROTARY))), axis=-1)
    values = c @ weight("v_b").swapaxes(1, 2)
    scores = q @ keys.swapaxes(1, 2)
    if cut is not None:
        # Only queries after the cut see the prefix at its new positions.
        at, keep, drop = cut
        keys[:, :keep, PLAIN:] = rotate(kv[:keep, RANK:], positions[:keep] + drop)
        scores[:, at:, :keep] = q[:, at:] @ keys[:, :keep].swapaxes(1, 2)

    scores = np.where(visible, scores / np.sqrt(PLAIN + ROTARY), -np.inf)
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    heads = (probs @ values).swapaxes(0, 1).reshape(n, HEADS * VALUE)
    return heads @ weight("output").T, cache


def feed(w, prefix, z, dense):
    def ffn(suffix, expert=None):
        def matrix(name):
            a = w[prefix + "ffn_" + name + suffix + ".weight"]
            return a if expert is None else a[expert]

        gate = matrix("gate") @ z
        return matrix("down") @ ((gate / (1 + np.exp(-gate))) * (matrix("up") @ z))

    if dense:
        return ffn("")
    scores = 1 / (1 + np.exp(-(w[prefix + "ffn_gate_inp.weight"] @ z)))
    corrected = scores + w[prefix + "exp_probs_b.bias"]
    order = np.argsort(-corrected, kind="stable")
    chosen = order[:USED]
    ratios = SCALE * scores[chosen] / (scores[chosen].sum() + 1e-20)
    return ffn("_shexp") + ratios @ np.stack([ffn("_exps", e) for e in chosen])


def forward(w, tokens, cut=None):
    """Compute every position, recording the cache row as first written."""
    if not len(tokens) or min(tokens) < 0 or max(tokens) >= VOCAB:
        raise ValueError("expected at least one token and all IDs in the vocabulary")
    pos = np.arange(len(tokens))
    visible = pos[:, None] >= pos
    if cut is not None:
        at, keep, drop = cut
        assert 0 <= keep < keep + drop <= at < len(tokens)
        visible[at:, keep:keep + drop] = False

    x = w["token_embd.weight"][tokens]
    layers, cache = [], []
    for i in range(LAYERS):
        p = f"blk.{i}."
        u = rms(x, w[p + "attn_norm.weight"])
        out, stored = attention(w, p, u, pos, visible, cut)
        cache.append(stored)
        y = x + out
        z = rms(y, w[p + "ffn_norm.weight"])
        x = y + np.stack([feed(w, p, row, i == 0) for row in z])
        layers.append(x)
    logits = rms(x, w["output_norm.weight"]) @ w["output.weight"].T
    return dict(layers=np.stack(layers), cache=np.stack(cache), logits=logits)


def trace(w, tokens, start=0, cut=None):
    # Long prefixes need only the continuation in the fixture.
    values = forward(w, tokens, cut)
    return dict(tokens=tokens, start=start, cut=cut,
                layers=values["layers"][:, start:].tolist(),
                cache=values["cache"][:, start:].tolist(),
                logits=values["logits"][start:].tolist())


def fixture():
    w = weights()
    prompt = [1, 4, 7, 2, 4, 3, 9, 0]
    short = [8, 6, 11, 2]
    prefix = prompt * 16
    cases = dict(prompt=trace(w, prompt), other=trace(w, short),
                 cut=trace(w, prompt, 5, (5, 1, 2)),
                 donor=trace(w, prefix + short, 128),
                 fork=trace(w, prefix[:75] + prompt[:3], 75),
                 shifted=trace(w, prefix + short, 128, (128, 3, 66)))
    tensors = {k: dict(shape=a.shape, data=a.ravel().tolist()) for k, a in w.items()}
    return dict(seed=SEED, tensors=tensors, cases=cases)


if __name__ == "__main__":
    # Keep numeric rows together in the text fixture.
    def encode(value):
        if isinstance(value, dict):
            items = [json.dumps(k) + ": " + encode(v) for k, v in value.items()]
            return "{\n" + ",\n".join(items) + "}"
        if isinstance(value, list) and value and isinstance(value[0], list):
            return "[\n" + ",\n".join(map(encode, value)) + "]"
        return json.dumps(value, allow_nan=False, separators=(",", ":"))

    print(encode(fixture()))
