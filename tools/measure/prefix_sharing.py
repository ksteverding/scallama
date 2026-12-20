"""Measure chat system-prefix reuse on a dedicated Scallama server. JSONL goes to stdout.

python3 tools/measure/prefix_sharing.py MODEL --classpath 'lib/*' --prefix-sharing off > baseline.jsonl
Use --base-url http://127.0.0.1:PORT for an existing server (no concurrent external requests).
Use --baseline-jsonl baseline.jsonl for like-for-like concurrent and serial comparisons with a previous build.
"""

import argparse
from collections import defaultdict
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

from kv_cache_ab import batch, digest, emit, request, server


def register(key, lines):
    rng = random.Random(key)
    codes = rng.sample(range(100000, 1000000), lines)
    entries = "\n".join(f"Drawer {i:03}: {code}" for i, code in enumerate(codes))
    return f"Register {rng.randrange(10000000, 100000000)}. Use this register for access-code requests.\n{entries}", codes


def fixtures(n, trial, layout, phase, lines):
    key = f"prefix-sharing-v1/{n}/{trial}/{layout}/{phase}"
    shared = register(key, lines)
    jobs = []
    for lane in range(n):
        prefix, codes = shared if layout == "shared" else register(f"{key}/{lane}", lines)
        row = (lines // 2 + 13 * lane + 7 * trial) % lines
        jobs.append((prefix, f"Ticket {lane:02}. Give only the six-digit access code for drawer {row:03}.", str(codes[row])))
    seed_prefix = shared[0] if layout == "shared" else register(key + "/unrelated-seed", lines)[0]
    return jobs, (seed_prefix, "Acknowledge receipt of the register.", None)


class Client:
    def __init__(self, origin, model, timeout):
        self.origin, self.model, self.timeout = origin, model, timeout

    def stats(self):
        return request(self.origin + "/stats", timeout=self.timeout)

    def complete(self, job, tokens):
        system, user, expected = job
        body = dict(messages=[dict(role="system", content=system), dict(role="user", content=user)],
                    temperature=0, seed=419, think=False, max_tokens=tokens)
        fingerprint = digest(json.dumps(body, ensure_ascii=False, sort_keys=True))
        start = time.monotonic()
        reply = request(self.origin + "/v1/chat/completions", dict(body, model=self.model), self.timeout)
        choice, = reply["choices"]
        return dict(request_sha256=fingerprint, system_sha256=digest(system), expected=expected, message=choice["message"],
                    finish=choice["finish_reason"], timings=reply["timings"], usage=reply["usage"], wall_seconds=time.monotonic() - start)


def outcome(sample):
    return sample["message"], sample["finish"], sample["usage"]["completion_tokens"]


def summary(waves):
    samples = [s for w in waves for s in w["samples"]]
    ttft = sorted(s["timings"]["first_token_ms"] for s in samples)
    def percentile(p):
        return ttft[math.ceil(len(ttft) * p) - 1]
    prompt = sum(s["usage"]["prompt_tokens"] for s in samples)
    cached = sum(s["usage"]["prompt_tokens_details"]["cached_tokens"] for s in samples)
    output = sum(s["usage"]["completion_tokens"] for s in samples)
    wall = sum(w["wall_seconds"] for w in waves)
    return dict(requests=len(samples), prompt_tokens=prompt, cached_tokens=cached, cache_hit_fraction=cached/prompt,
                completion_tokens=output, wall_seconds=wall, wall_output_tps=output/wall,
                server_ttft_p50_ms=percentile(.5), server_ttft_p95_ms=percentile(.95),
                persistent_cache_bytes_after=[w["stats_after"]["slots"]["cache_bytes"] for w in waves])


def bench(client, args, reference):
    initial = client.stats()
    emit("initial_stats", stats=initial)
    if initial["slots"]["configured"] < max(args.clients):
        raise ValueError("server has fewer configured slots than requested clients")
    slots = initial["slots"]
    actual_sharing = slots.get("prefix_sharing")
    expected_sharing = None if args.base_url and args.prefix_sharing is None else args.prefix_sharing == "on"
    actual_exact = initial["backend"].startswith("cuda") and slots["cache_type"] == "fp32"
    emit("mode", backend=initial["backend"], cache_type=slots["cache_type"], prefix_sharing=actual_sharing,
         cuda_exact_inferred_from_format=actual_exact, requested_sharing=expected_sharing,
         requested_cache=args.kv_cache, requested_exact=args.exact)
    if expected_sharing is not None and actual_sharing is not expected_sharing:
        raise ValueError(f"expected prefix sharing {expected_sharing}, server reported {actual_sharing}")
    if not initial["backend"].startswith("cuda"):
        raise ValueError(f"unexpected backend: {initial['backend']}")
    if args.exact or args.kv_cache or not args.base_url:
        expected = "fp32" if args.exact else "q8" if args.kv_cache == "q8" else "fp16"
        if slots["cache_type"] != expected:
            raise ValueError(f"expected {expected}, server reported {slots['cache_type']}")
    # Warm code paths without seeding any measured system prefix.
    warm, _ = fixtures(max(args.clients), -1, "independent", "startup", args.lines)
    batch(client, warm, args.tokens)
    pending = []
    groups = defaultdict(list)
    valid = True
    for n in args.clients:
        for trial in range(args.rounds):
            cases = [(layout, phase) for layout in ("independent", "shared") for phase in ("cold", "warm")]
            # Rotate the order; every cell uses a fresh namespace and distinct user suffixes.
            rotation = trial % len(cases)
            for layout, phase in cases[rotation:] + cases[:rotation]:
                cell = dict(clients=n, trial=trial, layout=layout, phase=phase)
                jobs, seed = fixtures(n, trial, layout, phase, args.lines)
                if phase == "warm":
                    emit("seed", **cell, matching_clients=n if layout == "shared" else 0, sample=client.complete(seed, 1))
                before = client.stats()
                w = batch(client, jobs, args.tokens)
                after = client.stats()
                cached = sum(s["usage"]["prompt_tokens_details"]["cached_tokens"] for s in w["samples"])
                delta = after["tokens"]["prompt_cached"] - before["tokens"]["prompt_cached"]
                prompt = sum(s["usage"]["prompt_tokens"] for s in w["samples"])
                accounting = cached == delta and prompt == after["tokens"]["prompt"] - before["tokens"]["prompt"]
                valid &= accounting
                w.update(stats_before=before, stats_after=after, cached_usage=cached, cached_stats_delta=delta, accounting_ok=accounting)
                emit("wave", **cell, **w)
                groups[n,layout,phase].append(w)
                pending.extend((cell, job, s) for job,s in zip(jobs,w["samples"]))
    for (n, layout, phase), waves in groups.items():
        emit("summary", clients=n, layout=layout, phase=phase, **summary(waves))
    # Replay only after all timed samples. These checks cannot warm a timed request.
    mismatches = baseline_mismatches = baseline_serial_mismatches = 0
    for cell, job, measured in pending:
        solo = client.complete(job, args.tokens)
        match = outcome(measured) == outcome(solo)
        mismatches += not match
        comparisons = {}
        if reference is not None:
            key = measured["request_sha256"]
            old_concurrent, old_serial = reference
            if key not in old_concurrent or key not in old_serial:
                raise ValueError(f"baseline lacks concurrent or serial evidence for request {key}")
            comparisons = dict(concurrent_matches_baseline_concurrent=outcome(old_concurrent[key]) == outcome(measured),
                               serial_matches_baseline_serial=outcome(old_serial[key]) == outcome(solo))
            baseline_mismatches += not comparisons["concurrent_matches_baseline_concurrent"]
            baseline_serial_mismatches += not comparisons["serial_matches_baseline_serial"]
        emit("serial", **cell, sample=solo, matches_concurrent=match, **comparisons)
    emit("checks", requests=len(pending), prompt_accounting_ok=valid, greedy_serial_mismatches=mismatches,
         baseline_concurrent_mismatches=baseline_mismatches if reference is not None else None,
         baseline_serial_mismatches=baseline_serial_mismatches if reference is not None else None)
    return int(not valid or mismatches > 0 or baseline_mismatches > 0 or baseline_serial_mismatches > 0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--base-url", help="existing server origin or /v1 URL (default: launch a fresh local server)")
    p.add_argument("--classpath", help="packaged Scallama runtime classpath")
    p.add_argument("--java", default="java")
    p.add_argument("--prefix-sharing", choices=["off", "on"], nargs="?", const="on",
                   help="set sharing on launch or check it on an attached server (default on launch: off)")
    p.add_argument("--kv-cache", choices=["auto", "q8"], help="CUDA KV format (default on launch: auto)")
    p.add_argument("--exact", action="store_true", help="use the exact CUDA path and verify FP32 KV")
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--clients", nargs="+", type=int, default=[1,2,4,8])
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--lines", type=int, default=48)
    p.add_argument("--tokens", type=int, default=20)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--baseline-jsonl", type=Path)
    args = p.parse_args()
    if args.exact and args.kv_cache == "q8":
        p.error("exact CUDA requires native KV precision")
    if (not all(1 <= n <= 32 for n in args.clients) or len(set(args.clients)) != len(args.clients)
            or min(args.rounds,args.lines,args.tokens,args.context,args.timeout) < 1):
        p.error("specify distinct client widths from 1 to 32 and positive workload sizes")
    if args.base_url:
        location = nullcontext(args.base_url.rstrip("/").removesuffix("/v1"))
    else:
        if not args.classpath:
            args.classpath = (Path(__file__).resolve().parents[2] / "target/classpath").read_text().strip()
        args.slots = max(args.clients)
        extra = ["--prefix-sharing", args.prefix_sharing or "off"] + (["--exact"] if args.exact else [])
        location = server(args, args.kv_cache or "auto", extra_args=extra)
    reference = None
    if args.baseline_jsonl:
        concurrent, serial = {}, {}
        with args.baseline_jsonl.open() as f:
            for r in map(json.loads, f):
                if r["event"] == "wave":
                    concurrent.update((s["request_sha256"], s) for s in r["samples"])
                elif r["event"] == "serial":
                    serial[r["sample"]["request_sha256"]] = r["sample"]
        reference = concurrent, serial
    emit("fixture", version=1, clients=args.clients, rounds=args.rounds, lines=args.lines, tokens=args.tokens,
         model=args.model, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with location as origin:
        return bench(Client(origin, args.model, args.timeout), args, reference)


if __name__ == "__main__":
    sys.exit(main())
