#!/usr/bin/env python3
"""Write a tiny Llama GGUF and a trace from an independent double-precision pass.

    python3 tools/reference/tiny_layers.py tiny.gguf tiny.trace 1 4 1

Both output paths must be new. Only the standard library is needed.
To trace another model, pass its own sequence of records to write_trace.
Each record holds one flat vector.
"""

import argparse
import math
import random
from pathlib import Path
from struct import pack


def write_trace(path, records):
    with path.open("xb") as out:
        out.write(b"scallama-layers 1\n")
        for pos, token, layer, visit, block, state, stream, values in records:
            count = len(values)
            line = f"{pos} {token} {layer} {visit} {block} {state} {stream} {count}\n"
            out.write(line.encode("ascii"))
            out.write(pack(f"<{count}f", *values))
        out.write(b"end\n")


LAYERS, DIM, HIDDEN, VOCAB, CONTEXT = 2, 8, 16, 8, 8
HEADS = 2  # both queries attend to one key and value per position
HEAD = DIM // HEADS
BASE, EPS = 10000.0, 1e-6


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def project(matrix, x):
    return [dot(row, x) for row in matrix]


def norm(x, gain):
    rms = math.sqrt(dot(x, x) / DIM + EPS)
    return [v * g / rms for v, g in zip(x, gain)]


def rotate(head, pos):
    result = []
    for i in range(0, HEAD, 2):
        angle = pos * BASE ** (-i / HEAD)
        c, s = math.cos(angle), math.sin(angle)
        a, b = head[i:i + 2]
        result.extend((a * c - b * s, a * s + b * c))
    return result


def attend(query, prefix):
    keys, values = zip(*prefix)
    scores = [dot(query, key) / math.sqrt(HEAD) for key in keys]
    peak = max(scores)
    weights = [math.exp(score - peak) for score in scores]
    total = sum(weights)
    return [dot(weights, column) / total for column in zip(*values)]


def forward(weights, ids):
    prefixes = [[] for _ in range(LAYERS)]
    for pos, token in enumerate(ids):
        x = weights["token_embd"][token]
        yield pos, token, -1, -1, "input", "residual", 0, x
        for layer, prefix in enumerate(prefixes):
            def weight(name):
                return weights[f"blk.{layer}.{name}"]

            z = norm(x, weight("attn_norm"))
            q = project(weight("attn_q"), z)
            k = rotate(project(weight("attn_k"), z), pos)
            v = project(weight("attn_v"), z)
            prefix.append((k, v))
            yield pos, token, layer, layer, "attention", "key", 0, k
            yield pos, token, layer, layer, "attention", "value", 0, v
            heads = []
            for start in range(0, DIM, HEAD):
                heads.extend(attend(rotate(q[start:start + HEAD], pos), prefix))
            delta = project(weight("attn_output"), heads)
            x = [a + b for a, b in zip(x, delta)]
            yield pos, token, layer, layer, "attention", "residual", 0, x

            z = norm(x, weight("ffn_norm"))
            gate = project(weight("ffn_gate"), z)
            up = project(weight("ffn_up"), z)
            hidden = [g * u / (1 + math.exp(-g)) for g, u in zip(gate, up)]
            delta = project(weight("ffn_down"), hidden)
            x = [a + b for a, b in zip(x, delta)]
            yield pos, token, layer, layer, "ffn", "residual", 0, x
        logits = project(weights["token_embd"], norm(x, weights["output_norm"]))
        yield pos, token, -1, -1, "output", "logits", 0, logits


def tiny_weights():
    # Binary fractions keep the inputs of the two passes identical after storage in F32.
    rng = random.Random(38)

    def matrix(rows, cols):
        return [[rng.randint(-8, 8) / 32 for _ in range(cols)] for _ in range(rows)]

    def gain():
        return [1 + rng.randint(-2, 2) / 16 for _ in range(DIM)]

    weights = {"token_embd": matrix(VOCAB, DIM), "output_norm": gain()}
    for layer in range(LAYERS):
        block = {
            "attn_norm": gain(), "attn_q": matrix(DIM, DIM),
            "attn_k": matrix(HEAD, DIM), "attn_v": matrix(HEAD, DIM),
            "attn_output": matrix(DIM, DIM), "ffn_norm": gain(),
            "ffn_gate": matrix(HIDDEN, DIM), "ffn_up": matrix(HIDDEN, DIM),
            "ffn_down": matrix(DIM, HIDDEN),
        }
        weights.update({f"blk.{layer}.{part}": w for part, w in block.items()})
    return weights


def write_gguf(path, weights):
    def string(text):
        raw = text.encode("ascii")
        return pack("<Q", len(raw)) + raw

    settings = {
        "embedding_length": DIM, "feed_forward_length": HIDDEN, "block_count": LAYERS,
        "context_length": CONTEXT, "attention.head_count": HEADS, "attention.head_count_kv": 1,
        "rope.freq_base": BASE, "attention.layer_norm_rms_epsilon": EPS,
    }
    header = bytearray(pack("<4sIQQ", b"GGUF", 3, len(weights), 1 + len(settings)))
    header += string("general.architecture") + pack("<I", 8) + string("llama")
    for key, value in settings.items():
        header += string("llama." + key)
        header += pack("<If", 6, value) if isinstance(value, float) else pack("<II", 4, value)

    # GGUF lists the contiguous dimension first and aligns every tensor to 32 bytes.
    data = bytearray()
    for name, tensor in weights.items():
        if isinstance(tensor[0], list):
            shape = (len(tensor[0]), len(tensor))
            values = [v for row in tensor for v in row]
        else:
            shape = (len(tensor),)
            values = tensor
        header += string(name + ".weight") + pack(f"<I{len(shape)}Q", len(shape), *shape)
        header += pack("<IQ", 0, len(data))  # GGML_TYPE_F32 and offset
        data += pack(f"<{len(values)}f", *values)
        data += bytes(-len(data) % 32)
    with path.open("xb") as out:
        out.write(header + bytes(-len(header) % 32) + data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", action="store_true", help="write just the hidden state after each layer")
    parser.add_argument("model", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("ids", type=int, nargs="+", choices=range(VOCAB))
    args = parser.parse_args()
    if len(args.ids) > CONTEXT:
        parser.error(f"the tiny model takes at most {CONTEXT} tokens")
    if args.model.resolve() == args.trace.resolve():
        parser.error("the model and trace need separate files")
    if args.model.exists() or args.trace.exists():
        parser.error("choose new paths for the model and trace")
    weights = tiny_weights()
    write_gguf(args.model, weights)
    records = forward(weights, args.ids)
    if args.layers:
        records = ((pos, token, layer, visit, "layer", state, stream, values)
                   for pos, token, layer, visit, block, state, stream, values in records if block == "ffn")
    write_trace(args.trace, records)


if __name__ == "__main__":
    main()
