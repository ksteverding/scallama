#!/usr/bin/env python3
"""Write a small random Qwen3.5 GGUF with Bonsai's grouped value heads.

    python3 tools/reference/tiny_bonsai.py target/tiny-bonsai.gguf

Use a new path. The text bebfjc gives token IDs 1 4 1 5 9 2 without a BOS.

For the reference logits in src/test/resources/bonsai, use the token IDs
in each JSON file, in a fresh context per prompt. Run b11556 on the CPU,
one token at a time with F32 keys and values and flash attention off.
Keep all 64 logits at each step in logits.json and only the last step in
long.json. Use the packed file for q2 and --expand for f32. For ordinary.json
set gdn_v_grouped to false and keep the last packed row for bebfjc.
"""

import argparse
import math
import random
import string
from itertools import product
from pathlib import Path
from struct import pack, unpack


DIM, HEAD, KV = 1024, 128, 2
KEYS, VALUES, TAPS = 8, 24, 4
INNER = VALUES * HEAD
MIXED = (2 * KEYS + VALUES) * HEAD
TOKENS = list(string.ascii_letters + string.digits) + ["<|endoftext|>", "<|im_end|>"]
F32, Q2_0 = 0, 42

# Each byte carries four ternary weights with codes 0, 1 and 2 for -1, 0 and 1.
TERNARY = [a + 4*b + 16*c + 64*d for a, b, c, d in product(range(3), repeat=4)]


def text(value):
    raw = value.encode("ascii")
    return pack("<Q", len(raw)) + raw


def setting(value):
    if isinstance(value, str):
        return pack("<I", 8) + text(value)
    if isinstance(value, list):
        if not value or isinstance(value[0], str):
            return pack("<IIQ", 9, 8, len(value)) + b"".join(map(text, value))
        return pack(f"<IIQ{len(value)}i", 9, 5, len(value), *value)
    if isinstance(value, bool):
        return pack("<I?", 7, value)
    if isinstance(value, float):
        return pack("<If", 6, value)
    return pack("<II", 4, value)


def write_model(out, expand):
    rng = random.Random(35)
    tensors = {}

    def matrix(name, rows, cols=DIM, scale=1/32):
        # Two consecutive Q2_0 blocks share the scale of a group of 128 weights.
        data = bytearray()
        for _ in range(rows * cols // 128):
            factor = pack("<e", scale * rng.uniform(0.75, 1.25))
            codes = bytes(rng.choices(TERNARY, k=32))
            if expand:
                # Preserve the rounded scale, so every weight is identical.
                d, = unpack("<e", factor)
                data += pack("<128f", *(d * (((b >> shift) & 3) - 1)
                                        for b in codes for shift in (0, 2, 4, 6)))
            else:
                data += factor + codes[:16] + factor + codes[16:]
        tensors[name + ".weight"] = (F32 if expand else Q2_0, (cols, rows), data)
        if name != "token_embd":
            folded.append(name + ".weight")

    def floats(name, shape, base=1.0, spread=0.125):
        size = math.prod(shape)
        values = [base + rng.uniform(-spread, spread) for _ in range(size)]
        tensors[name] = (F32, shape, pack(f"<{size}f", *values))

    folded = []
    matrix("token_embd", len(TOKENS), scale=1.0)
    matrix("output", len(TOKENS))
    floats("output_norm.weight", (DIM,))
    for layer in range(2):
        prefix = f"blk.{layer}."
        floats(prefix + "attn_norm.weight", (DIM,))
        if layer == 0:
            matrix(prefix + "attn_qkv", MIXED)
            matrix(prefix + "attn_gate", INNER)
            floats(prefix + "ssm_conv1d.weight", (TAPS, MIXED), 0, 0.875)
            floats(prefix + "ssm_dt.bias", (VALUES,), -0.5, 0.25)
            floats(prefix + "ssm_a", (VALUES,), -1.0, 0.25)
            for rate in ("alpha", "beta"):
                floats(prefix + f"ssm_{rate}.weight", (DIM, VALUES), 0, 1/32)
            floats(prefix + "ssm_norm.weight", (HEAD,))
            matrix(prefix + "ssm_out", DIM, INNER)
        else:
            matrix(prefix + "attn_q", 2 * DIM)
            matrix(prefix + "attn_k", KV * HEAD)
            matrix(prefix + "attn_v", KV * HEAD)
            matrix(prefix + "attn_output", DIM)
            floats(prefix + "attn_q_norm.weight", (HEAD,))
            floats(prefix + "attn_k_norm.weight", (HEAD,))
        floats(prefix + "post_attention_norm.weight", (DIM,))
        for part in ("gate", "up", "down"):
            matrix(prefix + f"ffn_{part}", DIM)

    # The three values of each key come from three different Hadamard blocks.
    # Give each slot its own sign to distinguish grouping before and after signs.
    metadata = {
        "general.architecture": "qwen35", "general.name": "Tiny random Bonsai",
        "general.quantization_version": 2, "general.file_type": 0 if expand else 41,
        "qwen35.block_count": 2, "qwen35.full_attention_interval": 2,
        "qwen35.embedding_length": DIM, "qwen35.feed_forward_length": DIM,
        "qwen35.context_length": 256, "qwen35.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen35.attention.head_count": DIM // HEAD, "qwen35.attention.head_count_kv": KV,
        "qwen35.attention.key_length": HEAD, "qwen35.attention.value_length": HEAD,
        "qwen35.rope.dimension_count": 64, "qwen35.rope.dimension_sections": [11, 11, 10, 0],
        "qwen35.rope.freq_base": 10000000.0,
        "qwen35.ssm.state_size": HEAD, "qwen35.ssm.conv_kernel": TAPS,
        "qwen35.ssm.group_count": KEYS, "qwen35.ssm.time_step_rank": VALUES,
        "qwen35.ssm.inner_size": INNER,
        "prism.hadamard.version": 1, "prism.hadamard.block_size": 1024,
        "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
        "prism.hadamard.axis": "input-last-dimension", "prism.hadamard.sign_mode": "explicit",
        "prism.hadamard.sign_widths": [DIM, INNER],
        "prism.hadamard.sign_values": rng.choices([-1, 1], k=DIM + INNER),
        "prism.hadamard.weight_names": folded,
        "prism.hadamard.inverse_weight_names": ["token_embd.weight"],
        "prism.hadamard.gdn_v_grouped": True,
        "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen35",
        "tokenizer.ggml.tokens": TOKENS, "tokenizer.ggml.token_type": [1] * 62 + [3, 3],
        "tokenizer.ggml.merges": [], "tokenizer.ggml.add_bos_token": False,
        "tokenizer.ggml.bos_token_id": 62, "tokenizer.ggml.padding_token_id": 62,
        "tokenizer.ggml.eos_token_id": 63,
    }
    out.write(pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
    for name, value in metadata.items():
        out.write(text(name) + setting(value))
    offset = 0
    for name, (kind, shape, data) in tensors.items():
        out.write(text(name) + pack(f"<I{len(shape)}QIQ", len(shape), *shape, kind, offset))
        offset += len(data) + (-len(data) % 32)
    out.write(bytes(-out.tell() % 32))
    for _, _, data in tensors.values():
        out.write(data)
        out.write(bytes(-len(data) % 32))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--expand", action="store_true", help="write the same weights as float32")
    args = parser.parse_args()
    with args.model.open("xb") as out:
        write_model(out, args.expand)
