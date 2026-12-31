#!/usr/bin/env python3
"""Independent double-precision reference for Mistral 5 Flash's two NemoChonk operations.

    OPENBLAS_NUM_THREADS=1 python3 tools/reference/nemo_flash.py src/test/resources/nemochonk/flash_math.json

Implements the publisher's formulas directly in NumPy float64:
  1. Log-decay lower bound (`gdp.py:672-681`, Apache-2.0):
       log_decay = -exp(a_log) * softplus(decay + dt_bias)
       if lower_bound is not None: log_decay = maximum(log_decay, lower_bound)
  2. Router bias space (`moe.py:179-188`, Apache-2.0):
       scores = sigmoid(logits)
       keys   = logits + bias  (bias_space == "logit")
              | scores + bias  (bias_space == "score")
       topk_ids     = top-k indices of keys (lower index breaks ties)
       topk_weights = scores[topk_ids] / sum(scores[topk_ids]) * routed_scale
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x: np.ndarray, threshold: float = 20.0) -> np.ndarray:
    # PyTorch F.softplus default beta=1, threshold=20.0.
    return np.where(x > threshold, x, np.log1p(np.exp(np.minimum(x, threshold))))


def compute_log_decay(
    a_log: np.ndarray,
    decay_logits: np.ndarray,
    dt_bias: np.ndarray,
    lower_bound: float | None,
) -> np.ndarray:
    """Publisher's compute_log_decay (gdp.py:672-681) in float64."""
    log_decay = -np.exp(a_log) * softplus(decay_logits + dt_bias)
    if lower_bound is not None:
        log_decay = np.maximum(log_decay, lower_bound)
    return log_decay


def run_gdp_recurrence(
    history: np.ndarray,
    state0: np.ndarray,
    mixed: np.ndarray,
    conv: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    a_log: np.ndarray,
    dt_bias: np.ndarray,
    gate: np.ndarray,
    gain: np.ndarray,
    lower_bound: float | None,
    eps: float = 1e-5,
    qk_eps: float = 1e-6,
) -> dict:
    """Three-update Gated DeltaProduct recurrence from publisher equations."""
    rows, heads = alpha.shape
    _, value_dim, key_dim = state0.shape
    updates = 3
    key_total = heads * key_dim
    val_total = heads * value_dim

    raw = np.concatenate([history, mixed], axis=0)
    state = state0.copy()
    log_decays = compute_log_decay(a_log[None, :], alpha, dt_bias[None, :], lower_bound)
    decays = np.exp(log_decays)
    outputs = np.zeros((rows, heads, value_dim), dtype=np.float64)

    for t in range(rows):
        window = raw[t : t + 4]  # [4, mixed_dim]
        c = (window.T * conv).sum(axis=1)
        m = c * sigmoid(c)

        q = m[:key_total].reshape(heads, key_dim)
        k = m[key_total : key_total * (1 + updates)].reshape(updates, heads, key_dim)
        v = m[key_total * (1 + updates) :].reshape(updates, heads, value_dim)

        q = q / np.sqrt((q**2).sum(axis=-1, keepdims=True) + qk_eps)
        k = k / np.sqrt((k**2).sum(axis=-1, keepdims=True) + qk_eps)

        state *= decays[t, :, None, None]
        b = sigmoid(beta[t])  # [updates, heads]
        for step in range(updates):
            pred = np.einsum("hvk,hk->hv", state, k[step])
            delta = b[step, :, None] * (v[step] - pred)
            state += delta[:, :, None] * k[step, :, None, :]

        read = np.einsum("hvk,hk->hv", state, q) / math.sqrt(key_dim)
        g = gate[t]
        gated = read * (g * sigmoid(g))
        rms = np.sqrt((gated**2).mean(axis=-1, keepdims=True) + eps)
        outputs[t] = gated / rms * gain

    return {
        "log_decay": log_decays,
        "decay": decays,
        "state": state,
        "out": outputs.reshape(rows, val_total),
    }


def route_publisher(
    logits: np.ndarray,
    bias: np.ndarray,
    topk: int,
    scale: float,
    bias_space: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Publisher's sigmoid_bias_routing (moe.py:179-188) in float64."""
    scores = sigmoid(logits)
    if bias_space == "logit":
        keys = logits + bias[None, :]
    elif bias_space == "score":
        keys = scores + bias[None, :]
    else:
        raise ValueError(f"unknown bias_space {bias_space}")

    rows = logits.shape[0]
    ids = np.empty((rows, topk), dtype=np.int64)
    weights = np.empty((rows, topk), dtype=np.float64)
    for r in range(rows):
        order = np.argsort(-keys[r], kind="stable")[:topk]
        ids[r] = order
        selected = scores[r, order]
        weights[r] = selected / selected.sum() * scale
    return ids, weights


def f32(x: np.ndarray) -> np.ndarray:
    """Round input tensors to exact IEEE-754 float32 values stored in float64."""
    return np.asarray(x, dtype=np.float32).astype(np.float64)


def build_decay_case() -> dict:
    rng = np.random.default_rng(20260801)
    heads, key_dim, value_dim, kernel, updates, rows = 3, 4, 2, 4, 3, 4
    mixed_dim = heads * (4 * key_dim + 3 * value_dim)

    # Exact float32 ssm_a = -exp(a_log); recover exact float64 a_log = log(-ssm_a).
    ssm_a = f32([-2.0, -1.0, -0.5])
    a_log = np.log(-ssm_a)
    dt_bias = f32([0.5, -0.25, 0.0])

    # Row/head alpha logits engineered so:
    # - head 0: floor -20 bites on rows 0, 1, 2 (log_decay ~ -35, -21, -60 with softplus linear threshold > 20)
    #           and does NOT bite on row 3 (log_decay ~ -1.4).
    # - head 1: straddles -20 closely (-20.25 bites on row 0, -19.75 does not bite on row 1),
    #           strong negative logit on row 2 (softplus ~ 0), and deeply clipped (-40) on row 3.
    # - head 2: never hits -20 on any row (bounded == unbounded).
    alpha = f32([
        [17.0, 20.5, 1.0],
        [10.0, 20.0, -2.0],
        [29.5, -8.0, 4.0],
        [-0.5, 40.25, 0.25],
    ])
    beta = f32(rng.normal(0.0, 0.8, size=(rows, updates, heads)))
    # Large initial state on heads 0 and 1 makes exp(-20)*state (~2e-3) clearly distinct
    # from exp(-35)*state (~6e-10) in float32, while keeping values well in range.
    state0 = f32(rng.normal(0.0, 1.0, size=(heads, value_dim, key_dim)))
    state0[0] *= 1e6
    state0[1] *= 1e6

    history = f32(rng.normal(0.0, 0.3, size=(kernel - 1, mixed_dim)))
    mixed = f32(rng.normal(0.0, 0.2, size=(rows, mixed_dim)))
    # Keep values tiny on row 0 so the decayed initial state dominates row 0's output.
    val_start = heads * 4 * key_dim
    mixed[0, val_start:] *= 1e-4
    conv = f32(rng.normal(0.0, 0.4, size=(mixed_dim, kernel)))
    gate = f32(rng.normal(0.5, 0.6, size=(rows, heads, value_dim)))
    gain = f32(rng.uniform(0.75, 1.25, size=(heads, value_dim)))

    unbounded = run_gdp_recurrence(
        history, state0, mixed, conv, alpha, beta, a_log, dt_bias, gate, gain, lower_bound=None
    )
    bounded = run_gdp_recurrence(
        history, state0, mixed, conv, alpha, beta, a_log, dt_bias, gate, gain, lower_bound=-20.0
    )

    # Sanity checks: floor bites where intended and does not bite elsewhere.
    bites = unbounded["log_decay"] < -20.0
    assert bites.any() and (~bites).any(), "decay case must have both clipped and unclipped entries"
    assert not bites[:, 2].any(), "head 2 must stay above -20"
    assert np.allclose(bounded["out"][:, 4:6], unbounded["out"][:, 4:6], atol=0.0, rtol=0.0)
    assert np.max(np.abs(bounded["out"] - unbounded["out"])) > 1e-2

    return {
        "heads": heads,
        "key_dim": key_dim,
        "value_dim": value_dim,
        "kernel": kernel,
        "updates": updates,
        "rows": rows,
        "decay_min": -20.0,
        "eps": 1e-5,
        "history": history,
        "state0": state0,
        "mixed": mixed,
        "conv": conv,
        "alpha": alpha,
        "beta": beta,
        "ssm_a": ssm_a,
        "dt_bias": dt_bias,
        "gate": gate,
        "gain": gain,
        "unbounded": unbounded,
        "bounded": bounded,
    }


def check_distinct_cutoffs(logits: np.ndarray, bias: np.ndarray, topk: int, exact_tie_rows: set[int]) -> None:
    scores = sigmoid(logits)
    for space, keys in [("logit", logits + bias[None, :]), ("score", scores + bias[None, :])]:
        for r in range(logits.shape[0]):
            if r in exact_tie_rows and space == "logit":
                continue
            s = np.sort(keys[r])[::-1]
            gap = float(s[topk - 1] - s[topk])
            assert gap > 1e-3, f"{space} row {r} cutoff gap too small: {gap}"


def build_routing_cases() -> list[dict]:
    cases = []

    # Case 1: small hand-crafted matrix exercising divergence in both directions,
    # an exact tie in logit space (lower ID wins), and small-probability unbiased weights.
    logits_small = f32([
        # Row 0: e0 (0.0 + 0.6) beats e1 (2.0 + 0.0) in score space (1.10 vs 0.881),
        #        but loses in logit space (0.6 vs 2.0).
        [0.0, 2.0, 1.5, -1.0, 0.25, -2.0, 0.5, -0.5],
        # Row 1: e2 (4.0 - 0.3 = 3.7) beats e3 (2.5 + 0.0 = 2.5) in logit space,
        #        but loses in score space (0.682 vs 0.924).
        [-1.0, 1.0, 4.0, 2.5, 2.0, -0.5, -0.75, 0.0],
        # Row 2: exact tie at rank 2/3 in logit space between e1 (1.5 + 0.5 = 2.0) and
        #        e4 (2.0 + 0.0 = 2.0); lower index e1 must win the third slot.
        [3.0, 1.5, 2.5, -1.0, 2.0, -1.5, 0.0, -2.5],
        # Row 3: negative logits with large positive bias on e5 and e7;
        #        weights still come from unbiased sigmoid(logits), scaled to sum to 3.16.
        [-3.0, -4.0, -2.5, -5.0, -3.5, -4.5, -2.0, -6.0],
    ])
    bias_small = f32([0.6, 0.5, -0.3, 0.0, 0.0, 2.0, -0.25, 3.0])
    scale = 3.16
    check_distinct_cutoffs(logits_small, bias_small, 3, exact_tie_rows={2})
    ids_score, w_score = route_publisher(logits_small, bias_small, 3, scale, "score")
    ids_logit, w_logit = route_publisher(logits_small, bias_small, 3, scale, "logit")
    for r in range(4):
        assert list(ids_score[r]) != list(ids_logit[r]), f"row {r} did not diverge: {ids_score[r]} vs {ids_logit[r]}"
    assert list(ids_logit[2]) == [0, 2, 1], f"tie break failed: {ids_logit[2]}"
    cases.append({
        "name": "divergent_small",
        "rows": 4,
        "count": 8,
        "used": 3,
        "scale": scale,
        "logits": logits_small,
        "bias": bias_small,
        "score": {"experts": ids_score, "weights": w_score},
        "logit": {"experts": ids_logit, "weights": w_logit},
    })

    # Case 2: Flash width (512 experts, top 10, scale 3.16).
    for seed in range(100):
        rng = np.random.default_rng(20260802 + seed)
        logits_wide = f32(rng.normal(0.0, 2.0, size=(3, 512)))
        bias_wide = f32(rng.normal(0.0, 0.5, size=(512,)))
        try:
            check_distinct_cutoffs(logits_wide, bias_wide, 10, exact_tie_rows=set())
        except AssertionError:
            continue
        ids_score_w, w_score_w = route_publisher(logits_wide, bias_wide, 10, scale, "score")
        ids_logit_w, w_logit_w = route_publisher(logits_wide, bias_wide, 10, scale, "logit")
        if all(set(ids_score_w[r].tolist()) != set(ids_logit_w[r].tolist()) for r in range(3)):
            break
    else:
        raise ValueError("no seed gave distinct divergent cutoffs")
    cases.append({
        "name": "flash_width",
        "rows": 3,
        "count": 512,
        "used": 10,
        "scale": scale,
        "logits": logits_wide,
        "bias": bias_wide,
        "score": {"experts": ids_score_w, "weights": w_score_w},
        "logit": {"experts": ids_logit_w, "weights": w_logit_w},
    })
    return cases


def encode(obj):
    if isinstance(obj, np.ndarray):
        if np.issubdtype(obj.dtype, np.integer):
            return obj.ravel().tolist()
        return [float(f"{v:.9g}") for v in obj.ravel()]
    raise TypeError(type(obj))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = {
        "decay": build_decay_case(),
        "routing": build_routing_cases(),
    }
    args.output.write_text(json.dumps(result, default=encode, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
