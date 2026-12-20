#!/usr/bin/env python3
"""Paired greedy Gemma 4 measurements through the packaged Scallama HTTP server.

  python3 tools/measure/gemma_assistant.py gemma4:e2b --assistant auto > bench.jsonl
  python3 tools/measure/gemma_assistant.py gemma4:12b --assistant assistant.gguf --oracle > exact.jsonl

A trial starts one JVM per arm, in AB/BA order on successive trials. Each JVM
warms on disjoint requests before serving the same raw and chat cases. Natural
EOS is enabled with the same token cap in a pair. Wall latency covers the HTTP
completion only. TTFT is the server's time to its first generated token.

--exact repeats the same warmups and timed workloads with batch-independent target arithmetic.
--oracle uses one --exact pair with a short budget. It decodes across the
target's sliding-window boundary, primes each slot with a different long
history, and replays a probe. It checks the observable HTTP output, generated
length and finish reason. All samples including warmups go to stdout as JSONL.
A mismatch, insufficient counter evidence or incomplete run exits nonzero.
"""
import argparse
from collections import defaultdict
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time

from kv_cache_ab import digest, emit, request, server


ARMS = ("target", "assistant")
COUNTERS = ("drafted", "drafts_accepted", "verify_passes", "draft_seconds", "verify_seconds")
GGUF_QUANTS = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
               10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
               16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 32: "BF16"}
HERE = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def shipped(args, *argv):
    cmd = [args.java, "--enable-native-access=ALL-UNNAMED", "-cp", args.classpath, "scallama.Main", *argv]
    return subprocess.run(cmd, stdout=subprocess.PIPE, check=True, text=True, timeout=args.timeout).stdout


def weight_info(args, ref):
    lines = shipped(args, "inspect", "--model", ref).splitlines()
    path = Path(lines[0]).absolute()
    meta = dict(line.strip().split(" = ", 1) for line in lines if line.startswith("  ") and " = " in line)
    arch = json.loads(meta["general.architecture"])
    types = next(line.removeprefix("tensors by type: ") for line in lines if line.startswith("tensors by type: "))
    file_type = int(meta["general.file_type"]) if "general.file_type" in meta else None
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha256(path), architecture=arch,
                gguf_file_type=file_type, quantization=GGUF_QUANTS.get(file_type),
                tensor_counts={k: int(v) for k, v in re.findall(r"(\w+) -> (\d+)", types)},
                sliding_window=int(meta.get(arch + ".attention.sliding_window", 0)))


def packaged_assistant(ref, target):
    # inspect already chose the store. Use its manifest, including when several stores contain the same tag.
    if Path(ref).is_file():
        raise ValueError("--assistant auto needs a packaged model name; pass --assistant FILE with a GGUF path")
    repo, _, last = ref.rpartition("/")
    name, _, version = last.partition(":")
    if not repo:
        repo = "registry.ollama.ai/library"
    elif "/" not in repo:
        repo = "registry.ollama.ai/" + repo
    root = Path(target["path"]).parent.parent
    manifest = root / "manifests" / repo / name / (version or "latest")
    layers = json.loads(manifest.read_bytes())["layers"]
    def layer_digest(kind):
        return next((layer["digest"] for layer in layers if layer["mediaType"] == "application/vnd.ollama.image." + kind), None)
    if layer_digest("model") != "sha256:" + target["sha256"]:
        raise ValueError(f"target digest differs from {manifest}")
    draft = layer_digest("draft")
    if not draft:
        raise ValueError(f"{manifest} has no application/vnd.ollama.image.draft layer; use --assistant FILE")
    if not re.fullmatch("sha256:[a-f0-9]{64}", draft):
        raise ValueError(f"invalid draft digest in {manifest}")
    return str(root / "blobs" / draft.replace(":", "-")), draft[7:], sha256(manifest)


def workload(key):
    rng = random.Random("gemma-assistant-v1/" + key)
    marker = rng.randrange(100000, 1000000)
    start = rng.randrange(100, 800)
    word = rng.choice(("copper", "cedar", "quartz", "linen", "clay", "maple"))
    raw = (f"{marker} Inventory log. Continue the pattern for the next 200 bins.\n"
           + "\n".join(f"Bin {n}: {word}" for n in range(start, start + 6)) + "\nBin")
    task = rng.choice(("organizing a seed library", "planning a walking tour", "building a sundial",
                       "binding a notebook", "maintaining a bicycle", "designing a board game"))
    chat = f"Notebook {marker}. Write ten detailed, numbered steps for {task}."
    return {"raw": raw, "chat": chat}


def boundary_prompt(args, positions):
    # The shipped tokenize command omits the raw Gemma prompt's BOS. Calibrate
    # against that tokenizer and check the actual prompt count from HTTP, too.
    def prompt(n):
        return "Index" + " red" * n + "\nContinue counting: 1001, 1002, 1003,"
    def length(n):
        ids = json.loads(shipped(args, "tokenize", "--model", args.model, "--prompt", prompt(n)).splitlines()[0])
        return 1 + len(ids)
    count = positions - length(0)
    if count < 1 or length(count) != positions:
        raise ValueError(f"cannot place raw fixture at {positions} tokens with this tokenizer")
    return prompt(count)


def measured_request(args, origin, arm, trial, phase, case, prompt, chat, cap, before):
    body = dict(model=args.model, temperature=0, seed=2321, max_tokens=cap)
    if chat:
        body.update(messages=[dict(role="user", content=prompt)], think=False)
    else:
        body["prompt"] = prompt
    route = "/v1/chat/completions" if chat else "/v1/completions"
    start = time.monotonic()
    reply = request(origin + route, body, args.timeout)
    elapsed = time.monotonic() - start
    after = request(origin + "/stats", timeout=args.timeout)
    choice, = reply["choices"]
    output = choice["message"] if chat else choice["text"]
    usage, timing = reply["usage"], reply["timings"]
    generated = usage["completion_tokens"]
    def delta(key):
        return after["tokens"][key] - before["tokens"][key]
    # Older target-only servers expose just the original two draft counters.
    counters = {k: delta(k) if k in after["tokens"] or arm == "assistant" or k in COUNTERS[:2] else None
                for k in COUNTERS}
    row = dict(arm=arm, trial=trial, phase=phase, case=case, route=route, request=body,
               request_sha256=digest(json.dumps(body, sort_keys=True)), output=output,
               finish=choice["finish_reason"], usage=usage, timings=timing, wall_ms=1000 * elapsed,
               wall_output_tps=generated / elapsed, **counters)
    emit("sample", **row)
    if after["requests"]["completed"] - before["requests"]["completed"] != 1 or delta("completion") != generated:
        raise ValueError("usage and per-request /stats deltas disagree")
    if generated > cap or row["finish"] not in ("length", "stop") or (row["finish"] == "length" and generated != cap):
        raise ValueError(f"{case}: unexpected finish or context truncated the requested work")
    if (any(v < 0 or not math.isfinite(v) for v in counters.values() if v is not None)
            or counters["drafts_accepted"] > counters["drafted"]):
        raise ValueError(f"{case}: invalid draft counters {counters}")
    if arm == "target" and any(counters.values()):
        raise ValueError("target-only request did speculative work")
    return row, after


def arm_run(args, arm, trial, fixtures, window, boundary):
    flags = ["--exact"] if args.oracle or args.exact else []
    if arm == "assistant":
        flags += ["--assistant", args.assistant]
        if args.draft_length is not None:
            flags += ["--draft-length", str(args.draft_length)]
        if args.draft_min_confidence is not None:
            flags += ["--draft-min-confidence", str(args.draft_min_confidence)]
    emit("starting", trial=trial, arm=arm)
    with server(args, "auto", extra_args=flags, backend=args.backend) as origin:
        stats = request(origin + "/stats", timeout=args.timeout)
        slots = stats["slots"]
        mode = stats.get("assistant_mode", "none")
        emit("configuration", arm=arm, trial=trial, stats=stats)
        if mode != ("gemma4-assistant" if arm == "assistant" else "none"):
            raise ValueError(f"unexpected assistant_mode {mode!r} for {arm}")
        if not stats["backend"].lower().startswith(args.backend):
            raise ValueError(f"unexpected backend {stats['backend']}")
        if slots["configured"] != 1 or slots["context_positions"] < args.context:
            raise ValueError("server did not provide the requested slot/context")
        if (args.oracle or args.exact) and slots["cache_type"] != "fp32":
            raise ValueError("exact comparison requires FP32 KV")
        def run(phase, case, prompt, cap, chat=False):
            nonlocal stats
            row, stats = measured_request(args, origin, arm, trial, phase, case, prompt, chat, cap, stats)
            return row

        for case, prompt in workload(f"warm/{trial}").items():
            run("warmup", case, prompt, args.tokens if not args.oracle else 4, case == "chat")
        samples = {}
        for case, prompt in fixtures.items():
            samples[case] = run("measured", case, prompt, args.tokens, case == "chat")
        if args.oracle:
            row = run("measured", "wrap", boundary, args.tokens)
            positions = row["usage"]["prompt_tokens"]
            if not (positions == window - 2 and positions + row["usage"]["completion_tokens"] - 1 > window):
                raise ValueError(f"generation did not cross the {window}-position window")
            samples["wrap"] = row
            # Different preceding histories overwrite the wrapped slot before we replay the same probe.
            label, word = ("Harbor", " blue") if arm == "target" else ("Garden", " green")
            history = label + word * (window + 4) + "\nContinue: A, B, C,"
            row = run("history", "prime", history, 2)
            if row["usage"]["prompt_tokens"] <= window:
                raise ValueError("history fixture did not wrap the sliding cache")
            samples["replay"] = run("measured", "replay", fixtures["raw"], args.tokens)
        return samples


def outcome(row):
    return (row["output"], row["finish"], row["usage"]["prompt_tokens"], row["usage"]["completion_tokens"])


def compare(trial, case, base, native):
    same = outcome(base) == outcome(native)
    if base["request_sha256"] != native["request_sha256"]:
        raise ValueError("the paired arms received different requests")
    enough = (base["usage"]["completion_tokens"] > 0 and native["usage"]["completion_tokens"] > 0
              and native["drafted"] > 0 and native["verify_passes"] > 0)
    def ratio(num, denom):
        return num / denom if denom > 0 else None
    rates = dict(decode_tps_ratio=ratio(native["timings"]["tokens_per_second"], base["timings"]["tokens_per_second"]),
                 wall_tps_ratio=ratio(native["wall_output_tps"], base["wall_output_tps"]),
                 wall_speedup=ratio(base["wall_ms"], native["wall_ms"]),
                 ttft_speedup=ratio(base["timings"]["first_token_ms"], native["timings"]["first_token_ms"]))
    emit("pair", trial=trial, case=case, matched=same, draft_evidence=enough, **rates)
    return same, enough, rates


def main(args):
    target = weight_info(args, args.model)
    ref, expected, manifest_hash = (packaged_assistant(args.model, target) if args.assistant == "auto"
                                    else (args.assistant, None, None))
    assistant = weight_info(args, ref)
    if expected and expected != assistant["sha256"]:
        raise ValueError("assistant SHA256 differs from the packaged reference")
    if (target["architecture"], assistant["architecture"]) != ("gemma4", "gemma4-assistant"):
        raise ValueError("need Gemma 4 target and gemma4-assistant GGUF")
    jars = [Path(p) for entry in args.classpath.split(os.pathsep) for p in sorted(glob.glob(entry))]
    emit("run", options=vars(args), target=target, assistant=assistant, manifest_sha256=manifest_hash,
         script_sha256=sha256(Path(__file__)), helper_sha256=sha256(HERE / "kv_cache_ab.py"),
         jars=[dict(name=p.name, sha256=sha256(p)) for p in jars if p.is_file() and p.suffix == ".jar"])
    window = target["sliding_window"]
    boundary = None
    if args.oracle:
        if window <= 0 or args.context < window + max(32, args.tokens):
            raise ValueError(f"oracle needs a sliding window and context >= window + max(32, tokens); window={window}")
        boundary = boundary_prompt(args, window - 2)
    ok = True
    paired = defaultdict(list)
    arms = defaultdict(list)
    for trial in range(1, args.trials + 1):
        fixtures = workload(f"measured/{trial}")
        order = ARMS if trial % 2 else ARMS[::-1]
        results = {arm: arm_run(args, arm, trial, fixtures, window, boundary) for arm in order}
        for case, base in results["target"].items():
            native = results["assistant"][case]
            same, enough, rates = compare(trial, case, base, native)
            ok = ok and same and enough
            paired[case].append((same, enough, rates))
            for arm in ARMS:
                arms[case, arm].append(results[arm][case])
        if args.oracle:
            stable = all(outcome(rows["raw"]) == outcome(rows["replay"]) for rows in results.values())
            emit("replay_check", stable_after_different_histories=stable)
            ok = ok and stable
    for (case, arm), rows in arms.items():
        emit("arm_summary", case=case, arm=arm, n=len(rows), drafted=sum(r["drafted"] for r in rows),
             accepted=sum(r["drafts_accepted"] for r in rows), median_wall_ms=statistics.median(r["wall_ms"] for r in rows),
             median_wall_output_tps=statistics.median(r["wall_output_tps"] for r in rows),
             median_decode_tps=statistics.median(r["timings"]["tokens_per_second"] for r in rows),
             median_ttft_ms=statistics.median(r["timings"]["first_token_ms"] for r in rows))
    for case, pairs in paired.items():
        matched = [rates for same, enough, rates in pairs if same and enough]
        for group, rates in (("all_requests", [r for _, _, r in pairs]), ("matching_outputs", matched)):
            if rates:
                emit("paired_medians", case=case, group=group, n=len(rates), matched=len(matched),
                     **{k: statistics.median(r[k] for r in rates) for k in rates[0] if all(r[k] is not None for r in rates)})
    emit("result", ok=ok, trials=args.trials)
    return int(not ok)


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="target GGUF file or local Ollama name")
    p.add_argument("--assistant", required=True, metavar="FILE|auto")
    p.add_argument("--exact", action="store_true", help="use exact arithmetic on the ordinary workload")
    p.add_argument("--oracle", action="store_true")
    p.add_argument("--java", default="java")
    p.add_argument("--classpath", help="packaged runtime (default: target/classpath)")
    p.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--parallel", type=int, choices=[1], default=1, dest="slots")
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--tokens", type=int, help="max generated tokens (default: 64, oracle: 8)")
    p.add_argument("--trials", type=int, help="measured pairs (default: 5, oracle: 1)")
    p.add_argument("--timeout", type=int, default=300, help="startup or request timeout in seconds")
    p.add_argument("--draft-length", type=int)
    p.add_argument("--draft-min-confidence", type=float)
    args = p.parse_args()
    if args.tokens is None:
        args.tokens = 8 if args.oracle else 64
    if args.trials is None:
        args.trials = 1 if args.oracle else 5
    if args.trials < (1 if args.oracle else 5) or not (4 <= args.tokens < args.context) or args.timeout < 1:
        p.error("need >=5 pairs (>=1 for oracle), 4 <= tokens < context and timeout >= 1")
    if args.draft_length is not None and args.draft_length < 1:
        p.error("draft length must be positive")
    if args.draft_min_confidence is not None and not 0 <= args.draft_min_confidence <= 1:
        p.error("draft min confidence must be in [0, 1]")
    if not args.classpath:
        args.classpath = (HERE.parents[1] / "target/classpath").read_text().strip()
    return args


if __name__ == "__main__":
    try:
        sys.exit(main(arguments()))
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        emit("error", detail=str(exc))
        sys.exit(1)
