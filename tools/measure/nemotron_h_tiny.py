#!/usr/bin/env python3
"""Write a small random F32 model for checking Nemotron-H MoE by token ID.

Usage: python3 tools/measure/nemotron_h_tiny.py OUT.gguf
Only the Python standard library is needed.
"""

from math import prod, sqrt
from pathlib import Path
from random import Random
from string import ascii_letters
from struct import pack
import sys


ARCH = "nemotron_h_moe"
BLOCKS = "MEMEMAE"  # Lightning's first seven blocks, Mamba, experts and attention
WIDTH = 24
HEADS, KV, HEAD_DIM = 4, 2, 8
SSM_HEADS, CHANNELS, STATE, GROUPS, TAPS = 8, 4, 8, 4, 4
INNER = SSM_HEADS * CHANNELS
XBC = INNER + 2 * GROUPS * STATE
EXPERTS, USED, ROUTED, SHARED = 8, 6, 16, 32
TOKENS = ["<unk>", "<s>", "</s>"] + list(ascii_letters + "012345ĠĊ") + ["ab"]


def metadata():
    fields = {
        "block_count": len(BLOCKS),
        "context_length": 256,
        "embedding_length": WIDTH,
        "feed_forward_length": [ROUTED if b == "E" else 0 for b in BLOCKS],
        "attention.head_count": HEADS,
        "attention.head_count_kv": [KV if b == "A" else 0 for b in BLOCKS],
        "attention.key_length": HEAD_DIM,
        "attention.value_length": HEAD_DIM,
        "attention.layer_norm_rms_epsilon": 1e-5,
        "attention.layer_norm_epsilon": 1e-5,
        # Lightning carries these fields even though its attention skips rotation.
        "rope.dimension_count": WIDTH // HEADS,
        "rope.freq_base": 10000.0,
        "rope.scaling.finetuned": False,
        "ssm.conv_kernel": TAPS,
        "ssm.state_size": STATE,
        "ssm.group_count": GROUPS,
        "ssm.inner_size": INNER,
        "ssm.time_step_rank": SSM_HEADS,
        "expert_count": EXPERTS,
        "expert_used_count": USED,
        "expert_group_count": 1,
        "expert_group_used_count": 1,
        "expert_feed_forward_length": ROUTED,
        "expert_shared_feed_forward_length": SHARED,
        "expert_shared_count": 1,
        "expert_weights_norm": True,
        "expert_weights_scale": 2.5,
        "vocab_size": len(TOKENS),
    }
    return {
        "general.architecture": ARCH,
        "general.name": "Tiny random Nemotron-H MoE",
        "general.file_type": 0,
        **{f"{ARCH}.{k}": v for k, v in fields.items()},
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "pixtral",
        "tokenizer.ggml.tokens": TOKENS,
        "tokenizer.ggml.token_type": [2, 3, 3] + [1] * (len(TOKENS) - 3),
        "tokenizer.ggml.merges": ["a b"],
        "tokenizer.ggml.unknown_token_id": 0,
        "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 2,
        "tokenizer.ggml.add_bos_token": True,
    }


def weights():
    rng = Random(20)
    tensors = {}

    def tensor(name, *shape, center=0.0, radius=None):
        # Scale each projection by its input width to keep residual branches comparable.
        if radius is None:
            radius = sqrt(2 / shape[-1])
        count = prod(shape)
        values = (center + radius * (2 * rng.random() - 1) for _ in range(count))
        tensors[name] = shape, pack(f"<{count}f", *values)

    tensor("token_embd.weight", len(TOKENS), WIDTH, radius=1.5)
    tensor("output.weight", len(TOKENS), WIDTH)
    tensor("output_norm.weight", WIDTH, center=1, radius=0.2)
    for index, kind in enumerate(BLOCKS):
        prefix = f"blk.{index}."
        tensor(prefix + "attn_norm.weight", WIDTH, center=1, radius=0.2)
        if kind == "M":
            tensor(prefix + "ssm_in.weight", INNER + XBC + SSM_HEADS, WIDTH)
            tensor(prefix + "ssm_conv1d.weight", XBC, TAPS)
            tensor(prefix + "ssm_conv1d.bias", XBC, radius=0.25)
            tensor(prefix + "ssm_dt.bias", SSM_HEADS, center=-0.6, radius=0.5)
            # The file holds one negative decay and one skip coefficient per head.
            tensor(prefix + "ssm_a", SSM_HEADS, 1, center=-0.7, radius=0.5)
            tensor(prefix + "ssm_d", SSM_HEADS, 1, center=0.8, radius=0.4)
            tensor(prefix + "ssm_norm.weight", GROUPS, INNER // GROUPS, center=1, radius=0.3)
            tensor(prefix + "ssm_out.weight", WIDTH, INNER)
        elif kind == "A":
            tensor(prefix + "attn_q.weight", HEADS * HEAD_DIM, WIDTH)
            tensor(prefix + "attn_k.weight", KV * HEAD_DIM, WIDTH)
            tensor(prefix + "attn_v.weight", KV * HEAD_DIM, WIDTH)
            tensor(prefix + "attn_output.weight", WIDTH, HEADS * HEAD_DIM)
        else:
            tensor(prefix + "ffn_gate_inp.weight", EXPERTS, WIDTH)
            tensor(prefix + "exp_probs_b.bias", EXPERTS, radius=0.18)
            tensor(prefix + "ffn_up_exps.weight", EXPERTS, ROUTED, WIDTH)
            tensor(prefix + "ffn_down_exps.weight", EXPERTS, WIDTH, ROUTED)
            tensor(prefix + "ffn_up_shexp.weight", SHARED, WIDTH)
            tensor(prefix + "ffn_down_shexp.weight", WIDTH, SHARED)
    return tensors


# GGUF v3. Scalars use unsigned integers, integer arrays use signed ones.
UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY = 4, 5, 6, 7, 8, 9


def string(text):
    raw = text.encode("utf-8")
    return pack("<Q", len(raw)) + raw


def field(value):
    if isinstance(value, list):
        if isinstance(value[0], str):
            return pack("<IIQ", ARRAY, STRING, len(value)) + b"".join(map(string, value))
        return pack(f"<IIQ{len(value)}i", ARRAY, INT32, len(value), *value)
    if isinstance(value, str):
        return pack("<I", STRING) + string(value)
    if isinstance(value, bool):
        return pack("<I?", BOOL, value)
    if isinstance(value, float):
        return pack("<If", FLOAT32, value)
    return pack("<II", UINT32, value)


def write(path):
    fields, tensors = metadata(), weights()
    header = bytearray(pack("<4sIQQ", b"GGUF", 3, len(tensors), len(fields)))
    for key, value in fields.items():
        header.extend(string(key) + field(value))
    data = bytearray()
    for name, (shape, raw) in tensors.items():
        # The innermost dimension comes first on disk. GGML type 0 is F32.
        header.extend(string(name))
        header.extend(pack(f"<I{len(shape)}QIQ", len(shape), *reversed(shape), 0, len(data)))
        data.extend(raw)
        data.extend(bytes(-len(data) % 32))
    header.extend(bytes(-len(header) % 32))
    path.write_bytes(header + data)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    write(Path(sys.argv[1]))
