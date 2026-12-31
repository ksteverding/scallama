#!/usr/bin/env python3
"""Read the Jacobian and logit lenses on saved Qwen3.5-0.8B processor states."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def project(states, matrices, gain, head, epsilon):
    """Return logits by prompt and block. Only the logit lens includes the target."""
    # The saved rows are block outputs, before the final RMS normalization.
    source = states[:, :-1].transpose(1, 0, 2)
    mapped = source @ matrices.astype(np.float32).transpose(0, 2, 1)
    rows = np.concatenate((mapped.transpose(1, 0, 2), states), axis=1)
    rms = np.sqrt(np.mean(rows * rows, axis=-1, keepdims=True) + epsilon)
    normalized = (rows / rms) * gain
    scores = normalized.reshape(-1, head.shape[1]) @ head.T
    scores = scores.reshape(*rows.shape[:2], head.shape[0])
    return scores[:, :len(matrices)], scores[:, len(matrices):]


def top_ids(scores, k):
    """Break ties by token ID, including ties across the cutoff."""
    if not 0 < k <= scores.shape[-1] or not np.isfinite(scores).all():
        raise ValueError("invalid top count or nonfinite logit")

    def best(row):
        cutoff = np.partition(row, -k)[-k]
        ids = np.flatnonzero(row >= cutoff)
        return ids[np.argsort(-row[ids], kind="stable")[:k]]

    return np.apply_along_axis(best, -1, scores)


def published(path):
    # Compare against the original fitted rows independently of the GGUF writer.
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != (
            "aa26b68ed73cf903280dbd8d1806f4ed8580aad205f396a5c997ee19259c9b48"
        ):
            raise ValueError("expected the published Qwen3.5-0.8B Jacobian lens")
        with ZipFile(file) as archive:
            rows = [np.frombuffer(archive.read(f"Qwen3.5-0.8B_jacobian_lens/data/{i}"), "<f2")
                    for i in range(23)]
    return np.stack(rows).reshape(23, 1024, 1024)


def readout(lens, capture):
    ids = json.loads((capture / "ids.json").read_text())
    n = len(ids)
    head = np.memmap(capture / "head.f32", dtype="<f4", mode="r").reshape(248320, 1024)
    gain = np.fromfile(capture / "gain.f32", "<f4").reshape(1024)
    states = np.fromfile(capture / "states.f32", "<f4").reshape(n, 24, 1024)
    own = np.fromfile(capture / "logits.f32", "<f4").reshape(n, 248320)
    jacobian, logit = project(states, published(lens), gain, head, 1e-6)
    error = float(np.max(np.abs(logit[:, -1] - own)))
    print(f"{capture}: maximum absolute error over {own.size} final logits = {error:.8g}")
    np.testing.assert_allclose(logit[:, -1], own, rtol=1e-5, atol=1e-4)
    np.testing.assert_array_equal(top_ids(logit[:, -1], 10), top_ids(own, 10))

    def ranking(scores):
        tokens = top_ids(scores, 10)
        values = np.take_along_axis(scores, tokens, axis=-1)
        return {"tokens": tokens.tolist(), "logits": values.tolist()}

    result = {"ids": ids, "max_error": error,
              "jacobian": ranking(jacobian), "logit": ranking(logit)}
    with (capture / "top.json").open("x") as out:
        json.dump(result, out, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lens", type=Path, help="published .pt file")
    parser.add_argument("capture", type=Path, help="directory written by JacobianCapture")
    args = parser.parse_args()
    readout(args.lens, args.capture)
