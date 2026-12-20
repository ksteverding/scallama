#!/usr/bin/env python3
"""Compare forced gather and direct paged attention over the packaged CUDA HTTP server.

  python3 tools/measure/paged_attention.py qwen3:0.6b > paged-06b.jsonl
  python3 tools/measure/paged_attention.py qwen3:14b --kv-cache fp16 > paged-14b.jsonl
  python3 tools/measure/paged_attention.py qwen3:0.6b --default-smoke --clients 4 > routes.jsonl
  python3 tools/measure/paged_attention.py qwen3:0.6b --kv-cache q8 --auto-q8 direct > tuned.jsonl

Each pair starts two fresh --prefix-sharing servers. Arm order alternates.
Each server warms all configured slots, then handles 1 and 4 simultaneous
clients on cold unrelated registers and on a shared, previously seeded register.
Each lane requests the same fixed-length greedy transcription in both arms.
JSONL includes full replies, request hashes, actual route counters, and idle
memory snapshots. Wall TPS covers the whole wave; decode TPS and TTFT come
from individual requests. Cell summaries include all complete paired workloads,
and report how many outputs matched. Any mismatch or invalid wave exits 1
after the comparisons. A startup, HTTP or stats-contract error exits early.
--auto-q8 adds a fresh automatic arm to each Q8 pair and asserts the saved route
at the widest client count. Use fixtures in the tuned history band. It is for a model
with heads of 32, the only ones with a route to tune: Q8 pages of heads of 64 to 512
are read through their tables in the default arm, which --default-smoke checks.
--default-smoke runs one primed shared-prefix wave per selected format.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, wait
import glob
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from gemma_assistant import sha256, weight_info
from kv_cache_ab import batch, emit, server
from prefix_sharing import Client, fixtures, outcome


ARMS = ("gather", "direct")
PATH_COUNTERS = ("direct_rows", "gathered_rows", "batches")
CASES = ("cold_unrelated", "warm_shared")
HERE = Path(__file__).resolve().parent


def transcriptions(n, trial, case, lines):
    shared = case == "warm_shared"
    jobs, seed = fixtures(n, trial, "shared" if shared else "independent", case, lines)
    # The original retrieval question often stops after six digits. Transcribing
    # the whole register gives enough decode steps to measure sustained attention.
    jobs = [(system, f"Ticket {lane}. Copy the entire register in order, one drawer per line. "
             "Begin with Drawer 000 and include every drawer and code verbatim.", None)
            for lane, (system, _, _) in enumerate(jobs)]
    return jobs, seed


def idle(client):
    deadline = time.monotonic() + client.timeout
    while True:
        stats = client.stats()
        if stats["slots"]["busy"] == 0 and stats["requests"]["waiting"] == 0:
            return stats
        if time.monotonic() >= deadline:
            raise TimeoutError("scheduler did not publish an idle snapshot")
        time.sleep(.01)


def concurrent_wave(client, jobs, tokens):
    if len(jobs) == 1:
        return dict(**batch(client, jobs, tokens), peak_busy_sampled=1)
    # batch clocks the workers internally, so the occupancy polling interval
    # does not get added to the measured wall time after the last HTTP reply.
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(batch, client, jobs, tokens)
        peak = 0
        while not job.done():
            peak = max(peak, client.stats()["slots"]["busy"])
            wait([job], timeout=.025)
        return dict(**job.result(), peak_busy_sampled=peak)


def path_counts(stats):
    counts = stats["slots"]["paged_attention"]
    return {k: counts[k] for k in PATH_COUNTERS}


def wave(client, args, trial, arm, cache, n, case):
    jobs, seed = transcriptions(n, trial, case, args.lines)
    label = dict(trial=trial, arm=arm, kv_cache=cache, clients=n, case=case)
    if case == "warm_shared":
        emit("seed", **label, sample=client.complete(seed, 1))
    before = idle(client)
    measured = concurrent_wave(client, jobs, args.tokens)
    after = idle(client)
    start, end = path_counts(before), path_counts(after)
    counts = {k: end[k] - start[k] for k in start}
    samples = measured["samples"]
    generated = sum(s["usage"]["completion_tokens"] for s in samples)
    cached = [s["usage"]["prompt_tokens_details"]["cached_tokens"] for s in samples]
    prompt = sum(s["usage"]["prompt_tokens"] for s in samples)
    issues = []
    if any(s["finish"] != "length" or s["usage"]["completion_tokens"] != args.tokens for s in samples):
        issues.append("incomplete fixed-length decode")
    totals = dict(prompt=prompt, prompt_cached=sum(cached), completion=generated)
    if (after["requests"]["completed"] - before["requests"]["completed"] != n
            or any(after["tokens"][k] - before["tokens"][k] != v for k, v in totals.items())):
        issues.append("HTTP usage differs from /stats delta")
    if case == "warm_shared" and min(cached) < 64:
        issues.append("a primed lane reused less than one shared page")
    if case == "cold_unrelated" and max(cached) >= 64:
        issues.append("a cold lane reused a full page")
    if measured["peak_busy_sampled"] < n or after["slots"]["configured"] < args.slots:
        issues.append("requested concurrency was not observed")
    if any(value < 0 for value in counts.values()):
        issues.append("a cumulative route counter decreased")
    expected = arm
    if arm == "default":
        # FP16 pages are read through their tables by one slot as by several, and so are Q8 pages
        # of heads of 64 to 512. Heads of 32 (--auto-q8: what their tune kept) gather for one slot.
        if cache == "fp16" or not args.auto_q8:
            expected = "direct"
        elif n == 1:
            expected = "gather"
        elif n == args.slots and args.auto_q8:
            expected = args.auto_q8
        else:
            expected = "direct" if counts["direct_rows"] else "gather"
    if expected == "gather" and (counts["gathered_rows"] <= 0 or counts["direct_rows"] or counts["batches"]):
        issues.append("expected gather work exclusively")
    if expected == "direct" and (counts["direct_rows"] <= 0 or (n > 1 and counts["batches"] <= 0)):
        issues.append("expected direct work and multi-slot batches when concurrent")
    memory = after["device_memory"]
    metrics = dict(wall_tps=measured["aggregate_tps"], wall_ms=1000 * measured["wall_seconds"],
                   request_decode_tps=median(s["timings"]["tokens_per_second"] for s in samples),
                   ttft_ms=median(s["timings"]["first_token_ms"] for s in samples),
                   cached_fraction=sum(cached) / prompt, persistent_kv_bytes=after["slots"]["cache_bytes"],
                   device_used_bytes=memory["total_bytes"] - memory["free_bytes"])
    emit("wave", **label, **measured, stats_before=before, stats_after=after,
         path_delta=counts, metrics=metrics, issues=issues)
    return dict(samples=samples, metrics=metrics, counts=counts, issues=issues)


def run_arm(args, cache, arm, trial):
    key = "SCALLAMA_PAGED_ATTENTION"
    overrides = {key: None, "SCALLAMA_ATTENTION": None} if arm == "default" else {key: arm}
    emit("starting", trial=trial, kv_cache=cache, arm=arm, child_environment=overrides)
    with server(args, "auto" if cache == "fp16" else "q8", extra_args=["--prefix-sharing"],
                env_overrides=overrides) as origin:
        client = Client(origin, args.model, args.timeout)
        stats = idle(client)
        slots = stats["slots"]
        emit("configuration", trial=trial, arm=arm, kv_cache=cache, stats=stats)
        if (not stats["backend"].startswith("cuda") or slots["cache_type"] != cache or slots["prefix_sharing"] is not True
                or (slots["configured"], slots["context_positions"]) != (args.slots, args.context)):
            raise ValueError(f"unexpected backend or slot configuration: {stats['backend']} {slots}")
        path_counts(stats)
        warm, _ = transcriptions(args.slots, trial, "warmup", args.lines)
        warmup = batch(client, warm, min(args.tokens, 32))
        emit("warmup", trial=trial, arm=arm, kv_cache=cache, **warmup)
        cells = [(n, case) for n in args.clients for case in CASES]
        if args.default_smoke:
            cells = [(args.slots, "warm_shared")]
        offset = (trial - 1) % len(cells)
        return {(n, case): wave(client, args, trial, arm, cache, n, case)
                for n, case in cells[offset:] + cells[:offset]}


def compare(cache, trial, n, case, gather, compared, arm):
    left, right = gather["samples"], compared["samples"]
    identities = [a["request_sha256"] == b["request_sha256"]
                  and a["usage"]["prompt_tokens"] == b["usage"]["prompt_tokens"] for a, b in zip(left, right)]
    matches = [same and outcome(a) == outcome(b) for same, a, b in zip(identities, left, right)]
    usable = len(matches) == n and all(identities) and not (gather["issues"] or compared["issues"])
    ratio = compared["metrics"]["wall_tps"] / gather["metrics"]["wall_tps"] if usable else None
    emit("pair", trial=trial, kv_cache=cache, clients=n, case=case, compared_arm=arm, fixtures_match=all(identities),
         matched_by_lane=matches, valid_workload=usable, **{f"{arm}_over_gather_wall_tps": ratio})
    return dict(arms={"gather": gather, arm: compared}, valid=usable, matched=sum(matches), ratio=ratio)


def summarize(cache, n, case, pairs, compared):
    output = {}
    for arm in ("gather", compared):
        waves = [p["arms"][arm] for p in pairs]
        metrics = {k: median(w["metrics"][k] for w in waves) for k in waves[0]["metrics"]}
        ttfts = sorted(s["timings"]["first_token_ms"] for w in waves for s in w["samples"])
        output[arm] = dict(median_wave=metrics, p95_request_ttft_ms=ttfts[math.ceil(.95 * len(ttfts)) - 1],
                           total_path_counts={k: sum(w["counts"][k] for w in waves) for k in PATH_COUNTERS})
    valid = [p for p in pairs if p["valid"]]
    emit("summary", kv_cache=cache, clients=n, case=case, compared_arm=compared, pairs=len(pairs), valid_pairs=len(valid),
         matched_outputs=sum(p["matched"] for p in pairs), requests_per_arm=n * len(pairs), **output,
         median_paired_wall_tps_ratio=median(p["ratio"] for p in valid) if len(valid) == len(pairs) else None)


def main(args):
    caches = ("fp16", "q8") if args.kv_cache == "both" else (args.kv_cache,)
    jars = [Path(p) for entry in args.classpath.split(os.pathsep) for p in sorted(glob.glob(entry))]
    emit("run", options=vars(args), target=weight_info(args, args.model),
         jars=[dict(name=p.name, sha256=sha256(p)) for p in jars if p.is_file() and p.suffix == ".jar"],
         sources={p: sha256(HERE / p) for p in ("paged_attention.py", "prefix_sharing.py", "kv_cache_ab.py", "gemma_assistant.py")})
    ok = True
    for index, cache in enumerate(caches):
        if args.default_smoke:
            results = run_arm(args, cache, "default", 1)
            measured = results[args.slots, "warm_shared"]
            ok = ok and not measured["issues"]
            emit("default_smoke", kv_cache=cache, clients=args.slots, path_delta=measured["counts"],
                 metrics=measured["metrics"], issues=measured["issues"])
            continue
        groups = defaultdict(list)
        for trial in range(1, args.rounds + 1):
            order = ARMS if (trial + index) % 2 else ARMS[::-1]
            if cache == "q8" and args.auto_q8:
                arms = (*ARMS, "default")
                offset = (trial - 1) % len(arms)
                order = arms[offset:] + arms[:offset]
            results = {arm: run_arm(args, cache, arm, trial) for arm in order}
            for (n, case), gather in results["gather"].items():
                for arm, other in results.items():
                    if arm == "gather":
                        continue
                    paired = compare(cache, trial, n, case, gather, other[n, case], arm)
                    groups[n, case, arm].append(paired)
                    ok = ok and paired["valid"] and paired["matched"] == n
        for (n, case, arm), pairs in groups.items():
            summarize(cache, n, case, pairs, arm)
    emit("result", ok=ok, rounds=1 if args.default_smoke else args.rounds)
    return int(not ok)


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--classpath", help="packaged runtime classpath (default: target/classpath)")
    p.add_argument("--java", default="java")
    p.add_argument("--kv-cache", choices=("fp16", "q8", "both"), default="both")
    p.add_argument("--clients", nargs="+", type=int, default=[1, 4], help="wave widths; server slots equal maximum")
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--lines", type=int, default=24, help="drawer entries in each register")
    p.add_argument("--tokens", type=int, default=64, help="fixed output budget per measured lane")
    p.add_argument("--rounds", type=int, default=3, help="fresh server pairs per KV format")
    p.add_argument("--default-smoke", action="store_true", help="check default routing once at the largest client width")
    p.add_argument("--auto-q8", choices=ARMS, help="verify automatic Q8 routing for the widest wave, after tune (heads of 32)")
    p.add_argument("--timeout", type=int, default=300)
    a = p.parse_args()
    if a.rounds < 3 or not 64 <= a.tokens < a.context or min(a.lines, a.timeout) < 1:
        p.error("need >=3 rounds, 64 <= tokens < context and positive lines/timeout")
    if len(set(a.clients)) != len(a.clients) or not all(1 <= n <= 32 for n in a.clients):
        p.error("clients must be distinct widths in 1..32")
    if not a.classpath:
        a.classpath = (HERE.parents[1] / "target/classpath").read_text().strip()
    a.slots = max(a.clients)
    return a


if __name__ == "__main__":
    try:
        sys.exit(main(arguments()))
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        emit("error", detail=str(exc))
        sys.exit(1)
