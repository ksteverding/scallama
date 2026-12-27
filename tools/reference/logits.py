#!/usr/bin/env python3
"""Replay the short GGUF checks in docs/model-validation.md with FP64 arithmetic.

Supply raw text token IDs, including any desired BOS. This is a single full
forward pass. No tokenizer, KV cache, packed products or Scallama code.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import gguf
import numpy as np
import torch
import torch.nn.functional as F


class Model:
    """Decode only the current matrix, expert or embedding rows."""

    def __init__(self, path, device):
        file = gguf.GGUFReader(path)
        self.arch = file.get_field("general.architecture").contents()
        if self.arch not in ("qwen35", "qwen35moe", "qwen4exp", "qwen3", "qwen3moe", "gpt-oss", "granite", "mistral3", "lfm2moe"):
            raise ValueError(f"No reference for {self.arch}")
        prefix = self.arch + "."
        self.meta = {k[len(prefix):]: v.contents() for k, v in file.fields.items() if k.startswith(prefix)}
        self.tensors = {t.name: t for t in file.tensors}
        self.device = device
        self.epsilon = self.meta["attention.layer_norm_rms_epsilon"]
        self.query_scale = self._query_scale()

        if self.arch == "lfm2moe":
            if self.meta["expert_gating_func"] != 2 or not self.meta.get("expert_weights_norm", True):
                raise ValueError("LFM2.5 needs normalized sigmoid routing")
            if self.meta.get("expert_shared_count") or self.meta.get("expert_shared_feed_forward_length"):
                raise ValueError("LFM2.5 does not use shared experts")
            if not 0 < self.meta["leading_dense_block_count"] < self.meta["block_count"]:
                raise ValueError("LFM2.5 needs dense blocks followed by experts")
            if not 0 < self.meta["expert_used_count"] <= self.meta["expert_count"]:
                raise ValueError("Invalid LFM2.5 expert count")
            if not 0 < self.meta.get("expert_weights_scale", 1) < math.inf:
                raise ValueError("Invalid LFM2.5 expert scale")

    def _query_scale(self):
        if self.arch != "mistral3":
            return None
        names = ("attention.temperature_scale", "rope.scaling_beta")
        scales = [float(self.meta[name]) for name in names if name in self.meta]
        if len(scales) == 2 and scales[0] != scales[1]:
            raise ValueError("mistral3 attention.temperature_scale and rope.scaling_beta differ")
        scale = scales[0] if scales else 0.0
        if scale == 0:
            return None
        if "rope.scaling.original_context_length" not in self.meta:
            raise ValueError("mistral3 query scale needs rope.scaling.original_context_length")
        return scale, int(self.meta["rope.scaling.original_context_length"])

    def read(self, name, rows=None):
        t = self.tensors[name]
        data = t.data if rows is None else t.data[rows]
        weights = gguf.dequantize(data, t.tensor_type)
        return torch.from_numpy(weights.astype(np.float64)).to(self.device)

    def rms(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.epsilon)

    def logits(self, ids, *, prediction=False, states=None):
        if min(ids) < 0 or max(ids) >= self.tensors["token_embd.weight"].data.shape[0]:
            raise ValueError("Token outside embedding table")
        layers = self.meta.get("nextn_predict_layers", 0)
        if prediction and (self.arch not in ("qwen35", "qwen4exp") or layers != 1 or len(ids) < 2):
            raise ValueError("Prediction needs Qwen3.5 or Qwen4 with one draft block and at least two tokens")
        embeddings = self.read("token_embd.weight", ids) * self.meta.get("embedding_scale", 1)
        x = embeddings[:-1] if prediction else embeddings
        if prediction:
            ids = ids[:-1]
        streams = self.meta.get("hyper_connection.count", 1)
        if streams > 1:
            x = x[:, None, :].expand(-1, streams, -1)
        count = self.meta["block_count"] - layers
        output = "output_hc_"
        norm_name = "output_norm.weight"
        if self.arch == "lfm2moe" and norm_name not in self.tensors:
            norm_name = "token_embd_norm.weight"
        for i in range(count + int(prediction)):
            block = Block(self, i)
            if i == count and streams == 1:
                # One stream: the draft reads the target's normalized final state at t.
                e = self.rms(embeddings[1:]) * block.weight("nextn.enorm")
                h = self.rms(self.rms(x) * self.read(norm_name)) * block.weight("nextn.hnorm")
                x = block.linear(torch.cat((e, h), -1), "nextn.eh_proj")
                norm_name = block.prefix + "nextn.shared_head_norm.weight"
            elif i == count:
                # The draft reads all target streams at t and the known token at t+1.
                # Only the embedding repeats. Each stream has its own projected pair.
                e = self.rms(embeddings[1:]) * block.weight("nextn.enorm")
                h = self.rms(x.flatten(1)) * block.weight("nextn.hnorm")
                pair = torch.cat((e[:, None, :].expand_as(x), h.view_as(x)), -1)
                x = block.linear(pair, "nextn.eh_proj")
                output = block.prefix + "nextn.hc_head_"
            if i in self.meta.get("ple.layers", ()):
                x = block.injection(x, ids)
            if streams > 1:
                for part, operation in (("attn", block.attention), ("ffn", block.feed_forward)):
                    z, gain = self.mix(x, block.prefix + f"hc_{part}_")
                    x = x + gain * operation(z)[:, None, :]
            else:
                scale = self.meta.get("residual_scale", 1)
                x = x + scale * block.attention(self.rms(x) * block.weight("attn_norm"))
                norm = "ffn_norm" if self.arch in ("qwen3", "qwen3moe", "granite", "mistral3", "lfm2moe") else "post_attention_norm"
                x = x + scale * block.feed_forward(self.rms(x) * block.weight(norm))
            if states is not None:
                states.append(x.float().cpu().numpy())
        if streams > 1:
            z, _ = self.mix(x[-1:], output, last=True)
        else:
            z = self.rms(x[-1:]) * self.read(norm_name)
        name = "output.weight" if "output.weight" in self.tensors else "token_embd.weight"
        # Keep the full vocabulary but bound the size of the decoded matrix.
        scores = [F.linear(z, self.read(name, slice(i, i + 8192)))
                  for i in range(0, self.tensors[name].data.shape[0], 8192)]
        return torch.cat(scores, -1)[0] / self.meta.get("logit_scale", 1)

    def mix(self, x, prefix, last=False):
        def weight(key):
            return self.read(prefix + key + ".weight")

        z = self.rms(x).flatten(1) * weight("norm")
        if last:
            down = weight("down")
        elif prefix + "down_inject.weight" in self.tensors:
            down = weight("down_inject")
        else:
            down = torch.cat((weight("down"), weight("inject")))
        low = F.linear(z, down) / x.size(1)
        rank = self.meta["hyper_connection.low_rank"]
        gates = F.linear(F.silu(low[:, :rank]), weight("up")).sigmoid()
        return (z * gates).view_as(x).mean(1), 2 * low[:, rank:, None].sigmoid()


def convolve(x, kernel, dilation=1):
    width = kernel.size(1)
    padded = F.pad(x, (0, 0, (width - 1) * dilation, 0))
    return F.silu(sum(padded[i * dilation:i * dilation + len(x)] * kernel[:, i] for i in range(width)))


class Block:
    def __init__(self, model, layer):
        self.model = model
        self.meta = model.meta
        self.layer = layer
        self.prefix = f"blk.{layer}."

    def weight(self, part):
        return self.model.read(self.prefix + part + ".weight")

    def linear(self, x, part, expert=None):
        name = self.prefix + part
        bias = self.model.read(name + ".bias", expert) if name + ".bias" in self.model.tensors else None
        return F.linear(x, self.model.read(name + ".weight", expert), bias)

    def feed_forward(self, x):
        def dense(suffix="", expert=None, rows=x):
            gate = self.linear(rows, "ffn_gate" + suffix, expert)
            up = self.linear(rows, "ffn_up" + suffix, expert)
            if self.model.arch == "gpt-oss":
                gate = gate.clamp(max=7)
                hidden = gate * (1.702 * gate).sigmoid() * (1 + up.clamp(-7, 7))
            else:
                hidden = F.silu(gate) * up
            return self.linear(hidden, "ffn_down" + suffix, expert)

        lfm = self.model.arch == "lfm2moe"
        if "expert_used_count" not in self.meta or (lfm and self.layer < self.meta["leading_dense_block_count"]):
            return dense()
        scores = self.linear(x, "ffn_gate_inp")
        count = self.meta["expert_used_count"]
        if lfm:
            gates = scores.sigmoid()
            name = self.prefix + "exp_probs_b.bias"
            correction = self.model.read(name).reshape(-1)
            if correction.shape != (self.meta["expert_count"],):
                raise ValueError(f"Invalid choice correction in {name}")
            winners = (gates + correction).argsort(descending=True, stable=True)[:, :count]
            probs = gates.gather(1, winners)
            probs = probs / probs.sum(-1, keepdim=True) * self.meta.get("expert_weights_scale", 1)
        else:
            winners = scores.argsort(descending=True, stable=True)[:, :count]
            probs = scores.gather(1, winners).softmax(-1)
        slots = x.new_empty(len(x), count, x.size(-1))
        chosen = winners.cpu().numpy()
        for expert in np.unique(chosen):
            row, rank = np.where(chosen == expert)
            slots[row, rank] = dense("_exps", expert, x[row])
        out = (slots * probs[:, :, None]).sum(1)
        if not lfm and "expert_shared_feed_forward_length" in self.meta:
            out += dense("_shexp") * (x @ self.weight("ffn_gate_inp_shexp")).sigmoid()[:, None]
        return out

    def injection(self, x, ids):
        m = self.meta
        eos = m["ple.eos_token_id"]
        heads = m["ple.heads_per_ngram"]
        rows = []
        for i in range(len(ids)):
            h = 0
            boundary = False
            for n, multiplier in enumerate(m["ple.layer_multipliers"]):
                token = eos if boundary or n > i else ids[i - n]
                boundary = boundary or (n > 0 and token == eos)
                h ^= (token * multiplier) % (1 << 64)
                if n > 0:
                    for j in range((n - 1) * heads, n * heads):
                        rows.append(m["ple.head_offsets"][j] + h % m["ple.head_vocab_sizes"][j])
        embedded = self.model.read("per_layer_token_embd.weight", rows).reshape(len(x), -1)
        key = self.model.rms(self.linear(embedded, "ple_key").view_as(x)) * self.weight("ple_norm_key").view(x.shape[1:])
        query = self.model.rms(x) * self.weight("ple_norm_query").view(x.shape[1:])
        similarity = (key * query).sum(-1, keepdim=True) / math.sqrt(x.size(-1))
        gate = (similarity.sign() * similarity.abs().clamp_min(1e-6).sqrt()).sigmoid()
        value = self.linear(embedded, "ple_value")[:, None, :] * gate
        z = self.model.rms(value).flatten(1) * self.weight("ple_norm_conv")
        shift = convolve(z, self.weight("ple_conv1d"), m["ple.ngram_size"])
        return x + value + shift.view_as(x)

    def recurrent(self, x):
        m = self.meta
        groups, heads, d = m["ssm.group_count"], m["ssm.time_step_rank"], m["ssm.state_size"]
        if self.prefix + "attn_qkv_gate.weight" in self.model.tensors:
            qkv, gate = self.linear(x, "attn_qkv_gate").split([(2 * groups + heads) * d, heads * d], 1)
            beta, alpha = self.linear(x, "ssm_beta_alpha").chunk(2, 1)
        else:
            qkv, gate = self.linear(x, "attn_qkv"), self.linear(x, "attn_gate")
            beta, alpha = self.linear(x, "ssm_beta"), self.linear(x, "ssm_alpha")
        gate = gate.sigmoid() if self.model.arch == "qwen4exp" else F.silu(gate)
        filtered = convolve(qkv, self.weight("ssm_conv1d"))
        q, k, v = filtered.view(len(x), -1, d).split([groups, groups, heads], 1)
        dt = F.softplus(alpha + self.model.read(self.prefix + "ssm_dt.bias"), threshold=45)
        decay = (self.model.read(self.prefix + "ssm_a") * dt).exp()

        def unit(t):
            # The converter has already reordered the repeated heads in the file.
            norm = t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)
            return norm.repeat(1, heads // groups, 1)

        q, k, beta = unit(q) / math.sqrt(d), unit(k), beta.sigmoid()
        state = x.new_zeros(heads, d, d)
        output = []
        for i in range(len(x)):
            state *= decay[i, :, None, None]
            key = k[i, :, None, :]
            residual = v[i, :, None, :] - key @ state
            state += key.transpose(1, 2) @ (beta[i, :, None, None] * residual)
            output.append(q[i, :, None, :] @ state)
        out = self.model.rms(torch.cat(output).view_as(v)) * self.weight("ssm_norm")
        return self.linear(out.flatten(1) * gate, "ssm_out")

    def short_convolution(self, x):
        first, gate, second = self.linear(x, "shortconv.in_proj").chunk(3, 1)
        kernel = self.weight("shortconv.conv")
        width = self.meta["shortconv.l_cache"]
        padded = F.pad(first * second, (0, 0, width - 1, 0))
        mixed = sum(padded[i:i + len(x)] * kernel[:, i] for i in range(width))
        return self.linear(gate * mixed, "shortconv.out_proj")

    def rotate(self, x, step=1):
        m = self.meta
        width = m.get("rope.dimension_count", x.size(-1))
        base = m["rope.freq_base"]
        j = torch.arange(width // 2, dtype=x.dtype, device=x.device)
        omega = base ** (-2 * j / width)
        gain = 1
        if m.get("rope.scaling.type") == "yarn":
            # YaRN's ramp runs between two rotation counts. GPT-OSS takes its ends as they
            # fall, the other families widen them to whole pairs.
            length = m["rope.scaling.original_context_length"]
            factor = m["rope.scaling.factor"]
            turns = [m.get(f"rope.scaling.yarn_beta_{end}", m.get(f"rope.scaling.beta_{end}", usual)) for end, usual in (("fast", 32), ("slow", 1))]
            lo, hi = [width / 2 * math.log(length / (2 * math.pi * n)) / math.log(base) for n in turns]
            if self.model.arch != "gpt-oss":
                lo, hi = max(math.floor(lo), 0), min(math.ceil(hi), width - 1)
            ramp = ((j - lo) / max(hi - lo, 0.001)).clamp(0, 1)
            omega *= 1 - ramp + ramp / factor
            taken = m.get("rope.scaling.yarn_log_multiplier", m.get("rope.scaling.mscale_all_dim", 0))  # the second name: the Ollama store
            gain = m.get("rope.scaling.attn_factor", 1) * (1 + 0.1 * math.log(factor)) / (1 + 0.1 * taken * math.log(factor))
        pos = torch.arange(len(x), device=x.device, dtype=x.dtype) * step
        angles = torch.outer(pos, omega)[:, None, :]
        c, s = gain * angles.cos(), gain * angles.sin()
        head = x[..., :width]
        if self.model.arch in ("granite", "mistral3"):
            a, b = head[..., ::2], head[..., 1::2]
            rotated = torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)
        else:
            a, b = head.chunk(2, -1)
            rotated = torch.cat((a * c - b * s, a * s + b * c), -1)
        return torch.cat((rotated, x[..., width:]), -1)

    def index_mask(self, x):
        m = self.meta
        step = m["attention.compress_ratios"][self.layer]
        limit = m["attention.indexer.top_k"] // step
        blocks = len(x) // step
        if blocks <= limit:
            return None
        d = m["attention.indexer.key_length"]
        keys = self.linear(x[:blocks * step], "indexer.k_proj").view(blocks, step, d).mean(1)
        keys = self.rotate((self.model.rms(keys) * self.weight("indexer.k_norm"))[:, None, :], step)
        queries = self.linear(x, "indexer.q_proj").view(len(x), -1, d)
        queries = self.rotate(self.model.rms(queries) * self.weight("indexer.q_norm"))
        scores = (queries @ keys[:, 0].T).relu().sum(1)
        seen = (torch.arange(1, len(x) + 1, device=x.device) // step)[:, None]
        scores.masked_fill_(torch.arange(blocks, device=x.device) >= seen, -torch.inf)
        winners = scores.argsort(descending=True, stable=True)[:, :limit]
        selected = torch.zeros((len(x), blocks + 1), device=x.device, dtype=torch.bool)
        selected.scatter_(1, winners, True)
        selected.scatter_(1, seen, True)  # also keep the incomplete block
        return selected.repeat_interleave(step, 1)[:, :len(x)]

    def attention(self, x):
        m = self.meta
        if "ssm.group_count" in m and self.layer < m["block_count"] - m.get("nextn_predict_layers", 0):
            layers = m.get("attention.recurrent_layers")
            recurrent = layers[self.layer] if layers else (self.layer + 1) % m["full_attention_interval"] != 0
            if recurrent:
                return self.recurrent(x)
        heads = m["attention.head_count"]
        kv = m["attention.head_count_kv"]
        if self.model.arch == "lfm2moe":
            kv = kv[self.layer]
            if kv == 0:
                return self.short_convolution(x)
        d = m.get("attention.key_length", m["embedding_length"] // heads)
        q = self.linear(x, "attn_q").view(len(x), heads, -1)
        k = self.linear(x, "attn_k").view(len(x), kv, d)
        v = self.linear(x, "attn_v").view(len(x), kv, d)
        gate = None
        if q.size(2) == 2 * d:
            q, gate = q.chunk(2, -1)
        if self.prefix + "attn_q_norm.weight" in self.model.tensors:
            q = self.model.rms(q) * self.weight("attn_q_norm")
            k = self.model.rms(k) * self.weight("attn_k_norm")
        q = self.rotate(q)
        if self.model.arch == "mistral3" and self.model.query_scale is not None:
            scale, original = self.model.query_scale
            pos = torch.arange(len(x), device=x.device, dtype=q.dtype)
            q = q * (1 + scale * torch.log1p(torch.floor(pos / original)))[:, None, None]
        q = q.transpose(0, 1)
        k = self.rotate(k).repeat_interleave(heads // kv, 1).transpose(0, 1)
        v = v.repeat_interleave(heads // kv, 1).transpose(0, 1)
        scores = (q @ k.transpose(1, 2)) * m.get("attention.scale", 1 / math.sqrt(d))
        pos = torch.arange(len(x), device=x.device)
        lag = pos[:, None] - pos
        allow = lag >= 0
        if self.model.arch == "qwen4exp":
            selected = self.index_mask(x)
            if selected is not None:
                allow &= selected
        if self.model.arch == "gpt-oss" and self.layer % 2 == 0:
            allow &= lag < m["attention.sliding_window"]
        scores.masked_fill_(~allow, -torch.inf)
        if self.model.arch == "gpt-oss":
            sink = self.weight("attn_sinks")[:, None, None].expand(-1, len(x), 1)
            scores = torch.cat((scores, sink), -1)
        out = (scores.softmax(-1)[:, :, :len(x)] @ v).transpose(0, 1)
        if gate is not None:
            out = out * gate.sigmoid()
        return self.linear(out.flatten(1), "attn_output")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("ids", nargs="+", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--prediction", action="store_true",
                        help="use the draft block of a Qwen3.5 or Qwen4 with the last ID as the known next token")
    parser.add_argument("--save", type=Path, help="save full log probabilities as a NumPy array")
    parser.add_argument("--fixture", type=Path, help="write a new LFM2.5 JSON fixture with the GGUF digest, prefix and top three")
    parser.add_argument("--layers", type=Path, help="write a new LFM2.5 trace for LayerCompare capture cpu-layers")
    args = parser.parse_args()
    with torch.inference_mode():
        model = Model(args.model, args.device)
        if (args.fixture or args.layers) and model.arch != "lfm2moe":
            parser.error("--fixture and --layers need an LFM2.5 mixture of experts")
        states = [] if args.layers else None
        logp = model.logits(args.ids, prediction=args.prediction, states=states).log_softmax(-1).cpu().numpy()
    if not np.isfinite(logp).all():
        raise ValueError("Non-finite log probability")
    if args.save:
        np.save(args.save, logp)
    top = np.argsort(-logp, kind="stable")[:5]
    if args.fixture:
        digest = hashlib.sha256()
        with args.model.open("rb") as source:
            for part in iter(lambda: source.read(1 << 20), b""):
                digest.update(part)
        fixture = {"gguf_sha256": digest.hexdigest(), "ids": args.ids,
                   "top": [[int(i), float(logp[i])] for i in top[:3]]}
        with args.fixture.open("x", encoding="utf-8") as out:
            print(json.dumps(fixture), file=out)
    if args.layers:
        from tiny_layers import write_trace
        write_trace(args.layers, ((pos, token, layer, layer, "layer", "residual", 0, rows[pos])
                                  for pos, token in enumerate(args.ids) for layer, rows in enumerate(states)))
    for index in top:
        print(f"{index:6d} {logp[index]:.9f}")


if __name__ == "__main__":
    main()
