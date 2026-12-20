#!/usr/bin/env python3
"""Writes a small qwen4exp GGUF with random weights: tiny_model.py GGUF_PY_DIR OUT [TOP_K].

The file has every part of Qwen4 (four streams, n-gram embeddings in layer 1, linear attention,
indexed attention, routed and shared experts) in sizes that llama.cpp and scallama both run in
seconds; docs/internal/qwen4-design.md says what it is compared for. TOP_K is the indexer's
budget in tokens (default 32: attention is exact up to 35 tokens)."""
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import gguf

out, top_k = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 32
A = "qwen4exp"
D, HC, RANK = 32, 4, 8              # width, streams, mixer rank
HEADS, KV, HEAD = 2, 1, 16          # attention
KH, VH, SD, KERNEL = 2, 4, 32, 4    # linear attention: key heads, value heads, head width, taps
EXPERTS, USED, FF = 8, 2, 16
IH, ID = 2, 8                       # indexer heads and width
NG, PER, PW, PK = 3, 2, 8, 4        # n-gram size, heads per size, row width, conv taps
LAYERS, VOCAB = 4, 64
EOT, EOS, IMG = 62, 63, 61
moduli = [101, 103, 107, 109]
offsets = [0, 101, 204, 311]
rows = offsets[-1] + moduli[-1]
rng = np.random.default_rng(4)

w = gguf.GGUFWriter(out, A)
w.add_name("Qwen4 tiny random")
w.add_uint32(f"{A}.block_count", LAYERS)
w.add_uint32(f"{A}.context_length", 256)
w.add_uint32(f"{A}.embedding_length", D)
w.add_uint32(f"{A}.attention.head_count", HEADS)
w.add_uint32(f"{A}.attention.head_count_kv", KV)
w.add_array(f"{A}.rope.dimension_sections", [2, 1, 1, 0])
w.add_float32(f"{A}.rope.freq_base", 10000000.0)
w.add_float32(f"{A}.attention.layer_norm_rms_epsilon", 1e-6)
w.add_uint32(f"{A}.expert_count", EXPERTS)
w.add_uint32(f"{A}.expert_used_count", USED)
w.add_uint32(f"{A}.attention.key_length", HEAD)
w.add_uint32(f"{A}.attention.value_length", HEAD)
w.add_uint32(f"{A}.expert_feed_forward_length", FF)
w.add_uint32(f"{A}.expert_shared_feed_forward_length", FF)
w.add_uint32(f"{A}.ssm.conv_kernel", KERNEL)
w.add_uint32(f"{A}.ssm.state_size", SD)
w.add_uint32(f"{A}.ssm.group_count", KH)
w.add_uint32(f"{A}.ssm.time_step_rank", VH)
w.add_uint32(f"{A}.ssm.inner_size", VH * SD)
w.add_array(f"{A}.attention.recurrent_layers", [True, True, True, False])
w.add_uint32(f"{A}.full_attention_interval", 4)
w.add_uint32(f"{A}.rope.dimension_count", 8)
w.add_uint32(f"{A}.hyper_connection.count", HC)
w.add_uint32(f"{A}.hyper_connection.low_rank", RANK)
w.add_uint32(f"{A}.attention.indexer.head_count", IH)
w.add_uint32(f"{A}.attention.indexer.key_length", ID)
w.add_uint32(f"{A}.attention.indexer.top_k", top_k)
w.add_array(f"{A}.attention.compress_ratios", [0, 0, 0, 4])
w.add_array(f"{A}.ple.layers", [1])
w.add_uint32(f"{A}.ple.ngram_size", NG)
w.add_uint32(f"{A}.ple.heads_per_ngram", PER)
w.add_uint32(f"{A}.ple.conv_kernel", PK)
w.add_uint32(f"{A}.ple.eos_token_id", EOT)
w.add_uint32(f"{A}.ple.image_token_id", IMG)
w.add_uint32(f"{A}.embedding_length_per_layer_input", PW)
w.add_key_value(f"{A}.ple.layer_multipliers", [23703573157769, 20109073645365, 8052911324071], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
w.add_key_value(f"{A}.ple.head_offsets", offsets, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
w.add_key_value(f"{A}.ple.head_vocab_sizes", moduli, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)

# One token per letter, so a text is its letters; three markers at the end.
letters = [chr(c) for c in range(ord("a"), ord("z") + 1)] + [chr(c) for c in range(ord("A"), ord("Z") + 1)] + list("012345678")
tokens = letters + ["<|image_pad|>", "<|endoftext|>", "<|im_end|>"]
assert len(tokens) == VOCAB
w.add_tokenizer_model("gpt2")
w.add_tokenizer_pre("qwen4")
w.add_token_list(tokens)
w.add_token_types([1] * (VOCAB - 3) + [3, 3, 3])
w.add_token_merges(["a b"])
w.add_eos_token_id(EOS)
w.add_pad_token_id(EOT)
w.add_add_bos_token(False)

def t(name, *shape, scale=None, base=0.0, dtype=np.float32):
    fan_in = shape[-1] if len(shape) > 1 else 1
    s = scale if scale is not None else 1.0 / np.sqrt(fan_in)
    w.add_tensor(name, (base + s * rng.standard_normal(shape)).astype(dtype))

def gain(name, n): t(name, n, scale=0.1, base=1.0)

t("token_embd.weight", VOCAB, D, scale=1.0)
t("output.weight", VOCAB, D)
gain("output_hc_norm.weight", HC * D)
t("output_hc_down.weight", RANK, HC * D)
t("output_hc_up.weight", HC * D, RANK, scale=1.0)
t("per_layer_token_embd.weight", rows, PW, scale=1.0)
MIXED, VALUE = 2 * KH * SD + VH * SD, VH * SD
for l in range(LAYERS):
    b = f"blk.{l}."
    for part in ("attn", "ffn"):
        gain(b + f"hc_{part}_norm.weight", HC * D)
        t(b + f"hc_{part}_down_inject.weight", RANK + HC, HC * D)
        t(b + f"hc_{part}_up.weight", HC * D, RANK, scale=1.0)
    if l % 4 != 3:
        t(b + "attn_qkv_gate.weight", MIXED + VALUE, D)
        t(b + "ssm_conv1d.weight", MIXED, KERNEL, scale=0.5)
        t(b + "ssm_dt.bias", VH, scale=0.5)
        w.add_tensor(b + "ssm_a", (-np.exp(0.3 * rng.standard_normal(VH))).astype(np.float32))
        t(b + "ssm_beta_alpha.weight", 2 * VH, D)
        gain(b + "ssm_norm.weight", SD)
        t(b + "ssm_out.weight", D, VALUE)
    else:
        t(b + "attn_q.weight", 2 * HEADS * HEAD, D)
        t(b + "attn_k.weight", KV * HEAD, D)
        t(b + "attn_v.weight", KV * HEAD, D)
        t(b + "attn_output.weight", D, HEADS * HEAD)
        gain(b + "attn_q_norm.weight", HEAD)
        gain(b + "attn_k_norm.weight", HEAD)
        t(b + "indexer.q_proj.weight", IH * ID, D)
        t(b + "indexer.k_proj.weight", ID, D)
        gain(b + "indexer.q_norm.weight", ID)
        gain(b + "indexer.k_norm.weight", ID)
    if l == 1:
        t(b + "ple_key.weight", HC * D, D)
        t(b + "ple_value.weight", D, D)
        for n in ("key", "query", "conv"): gain(b + f"ple_norm_{n}.weight", HC * D)
        # 16-bit floats, as the published file stores these taps.
        t(b + "ple_conv1d.weight", HC * D, PK, scale=0.5, dtype=np.float16)
    t(b + "ffn_gate_inp.weight", EXPERTS, D, scale=1.0)
    t(b + "ffn_gate_exps.weight", EXPERTS, FF, D)
    t(b + "ffn_up_exps.weight", EXPERTS, FF, D)
    t(b + "ffn_down_exps.weight", EXPERTS, D, FF)
    t(b + "ffn_gate_inp_shexp.weight", D)
    t(b + "ffn_gate_shexp.weight", FF, D)
    t(b + "ffn_up_shexp.weight", FF, D)
    t(b + "ffn_down_shexp.weight", D, FF)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
