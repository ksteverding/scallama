"""A/B CUDA KV storage with fresh Scallama servers. Python stdlib, packaged runtime, no build.

python3 tools/measure/kv_cache_ab.py MODEL --classpath 'lib/*' --java ./jre/bin/java > kv-ab.jsonl
The JSONL retains raw answers, timings and counters. Retrieval misses are quality observations.
Incomplete fixed-work samples or missing counter evidence make the run exit nonzero.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import queue
import random
import re
import statistics
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def emit(kind, **fields):
    print(json.dumps(dict(event=kind, **fields), ensure_ascii=False, allow_nan=False), flush=True)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def request(url, body=None, timeout=300):
    data = None if body is None else json.dumps(body).encode()
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"{url}: HTTP {exc.code}: {exc.read(2048).decode(errors='replace')}") from exc


class StartupOOM(RuntimeError):
    pass


@contextmanager
def server(args, mode, *, diagnose_startup=False, extra_args=(), backend="cuda", env_overrides=None):
    cmd = [args.java, "--enable-native-access=ALL-UNNAMED", "-XX:+UseParallelGC", "-Xmx" + os.getenv("SCALLAMA_HEAP", "6g"),
           "-cp", args.classpath, "scallama.Main", "serve", "--backend", backend, "--kv-cache", mode, "--model", args.model,
           "--context", str(args.context), "--parallel", str(args.slots), "--host", "127.0.0.1", "--port", "0", *extra_args]
    ready = queue.Queue()
    start = time.monotonic()
    fatal = ""
    env = None if env_overrides is None else {k: v for k, v in {**os.environ, **env_overrides}.items() if v is not None}
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=sys.stderr, stderr=subprocess.PIPE, text=True, env=env) as proc:
        def logs():
            nonlocal fatal
            for line in proc.stderr:
                sys.stderr.write(line)
                if diagnose_startup and line.startswith("error:"):
                    fatal = line.strip()
                match = re.search(r"serving .* at (http://127\.0\.0\.1:\d+)/v1", line)
                if match:
                    ready.put(match[1])
            ready.put(None)

        reader = threading.Thread(target=logs, daemon=True)
        reader.start()
        try:
            try:
                origin = ready.get(timeout=args.timeout)
            except queue.Empty as exc:
                raise TimeoutError(f"{mode} server did not start in {args.timeout}s") from exc
            if origin is None:
                if diagnose_startup and fatal:
                    if re.search(r"^error: out of GPU memory\b|\bCUDA_ERROR_OUT_OF_MEMORY\b", fatal, re.I):
                        raise StartupOOM(fatal)
                    raise RuntimeError(fatal)
                raise RuntimeError(f"{mode} server exited during startup (see stderr)")
            emit("server_ready", mode=mode, argv=cmd, startup_seconds=time.monotonic() - start)
            yield origin
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            reader.join()


def fixtures(records, slots):
    # Every binder and every six-digit code is unique across the three retrieval requests.
    rng = random.Random(91371)
    binders = rng.sample(range(10000, 100000), records * 3)
    codes = rng.sample(range(100000, 1000000), records * 3)
    retrieval = []
    for case, depth in enumerate((0.1, 0.5, 0.9)):
        start = case * records
        row = round((records - 1) * depth)
        ledger = "\n".join(f"Binder {b}: {c}" for b, c in zip(binders[start:start + records], codes[start:start + records]))
        binder = binders[start + row]
        prompt = (f"Read this archive register. Each binder has its own six-digit passcode.\n{ledger}\n"
                  f"What is the passcode for binder {binder}? Reply with only its six digits.")
        retrieval.append((row, prompt, str(codes[start + row])))
    prefix = "Archive entries from the night shift:\n" + "\n".join(f"Cabinet {b} is sealed." for b in binders[:records])
    lanes = [f"Ledger lane {i}.\n{prefix}\nNumber the inventory items consecutively through 9999, one per line.\n"
             + "\n".join(str(n) for n in range(1000, 1016)) + "\n" for i in range(slots)]
    return retrieval, prefix, lanes


class Client:
    def __init__(self, origin, model, timeout):
        self.origin, self.model, self.timeout = origin, model, timeout

    def stats(self):
        return request(self.origin + "/stats", timeout=self.timeout)

    def complete(self, prompt, tokens, chat=False, *, seed=914, think=False):
        body = dict(model=self.model, temperature=0, seed=seed, max_tokens=tokens)
        if chat:
            body.update(messages=[dict(role="user", content=prompt)])
            if think is not None:
                body["think"] = think
        else:
            body.update(prompt=prompt)
        url = self.origin + ("/v1/chat/completions" if chat else "/v1/completions")
        start = time.monotonic()
        reply = request(url, body, self.timeout)
        choice, = reply["choices"]
        return dict(prompt_sha256=digest(prompt), text=choice["message"]["content"] if chat else choice["text"],
                    finish=choice["finish_reason"], usage=reply["usage"], timings=reply["timings"],
                    wall_seconds=time.monotonic() - start)


def batch(client, prompts, tokens, observe=False, *, capture_errors=False, poll_interval=0.025, **options):
    gate = threading.Barrier(len(prompts) + 1)

    def worker(prompt):
        gate.wait(timeout=client.timeout)
        try:
            return client.complete(prompt, tokens, **options)
        except Exception as exc:
            if not capture_errors:
                raise
            return dict(prompt_sha256=digest(prompt), error=type(exc).__name__, detail=str(exc))

    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        jobs = [pool.submit(worker, p) for p in prompts]
        start = time.monotonic()
        gate.wait(timeout=client.timeout)
        peak = 0
        monitor_error = None
        if observe:
            while not all(job.done() for job in jobs):
                try:
                    peak = max(peak, client.stats()["slots"]["busy"])
                except Exception as exc:
                    if not capture_errors:
                        raise
                    monitor_error = str(exc)
                    break
                time.sleep(poll_interval)
        samples = [job.result() for job in jobs]
        wall = time.monotonic() - start
    rate = None if any("error" in x for x in samples) else sum(x["usage"]["completion_tokens"] for x in samples) / wall
    return dict(samples=samples, wall_seconds=wall, aggregate_tps=rate, **({"peak_busy_sampled": peak} if observe else {}),
                **({"monitor_error": monitor_error} if monitor_error is not None else {}))


def run_mode(args, mode, client, workload):
    initial = client.stats()
    slots = initial["slots"]
    emit("initial_stats", mode=mode, stats=initial)
    allowed = {"q8"} if mode == "q8" else {"fp16", "fp32"}
    if (slots["cache_type"] not in allowed or not initial["backend"].startswith("cuda")
            or (slots["context_positions"], slots["configured"]) != (args.context, args.slots)):
        raise ValueError(f"unexpected backend or cache configuration: {initial['backend']} {slots}")
    retrieval, prefix, lanes = workload
    hits, exact_hits, responses, issues = [], [], [], []
    for row, prompt, expected in retrieval:
        result = client.complete(prompt, 40, chat=True)
        answer = result["text"] or ""
        correct = re.findall(r"(?<!\d)\d{6}(?!\d)", answer) == [expected]
        exact = answer.strip() == expected
        hits.append(correct)
        exact_hits.append(exact)
        emit("retrieval", mode=mode, row=row, records=args.records, depth=row / (args.records - 1),
             expected=expected, correct=correct, exact=exact, **result)

    before = client.stats()["tokens"]
    for suffix in ("\nAudit entry: check the latch", "\nAudit entry: check the label"):
        result = client.complete(prefix + suffix, 1)
        after = client.stats()["tokens"]
        cached = after["prompt_cached"] - before["prompt_cached"]
        prompt_tokens = after["prompt"] - before["prompt"]
        emit("prefix", mode=mode, suffix=suffix, stats_before=before, stats_after=after,
             delta_prompt=prompt_tokens, delta_cached=cached, **result)
        if (prompt_tokens, cached) != (result["usage"]["prompt_tokens"], result["usage"]["prompt_tokens_details"]["cached_tokens"]):
            issues.append("prefix usage differs from /stats delta")
        before = after
    prefix_reuse = dict(prompt_tokens=prompt_tokens, cached_tokens=cached)
    if cached * 2 < prompt_tokens or cached == 0:
        issues.append("second prefix request reused less than half of its nearly identical prompt")

    medians = {}
    peak_busy = 0
    for stage, prompts in (("solo", lanes[:1]), ("concurrent", lanes)):
        speeds = []
        decode_speeds = []
        for trial in range(args.repeats + 1):
            warm = trial == 0
            run = batch(client, prompts, args.tokens, observe=warm and stage == "concurrent")
            peak_busy = max(peak_busy, run.get("peak_busy_sampled", 0))
            fixed = all(s["finish"] == "length" and s["usage"]["completion_tokens"] == args.tokens for s in run["samples"])
            emit("decode", mode=mode, stage=stage, trial=trial, warmup=warm, fixed_work=fixed, **run)
            if not fixed:
                issues.append(f"{stage} trial {trial} ended early")
            if not warm and fixed:
                speeds.append(run["aggregate_tps"])
                decode_speeds.extend(s["timings"]["tokens_per_second"] for s in run["samples"])
                responses.extend(digest(s["text"]) for s in run["samples"])
        if len(speeds) == args.repeats:
            medians[stage] = dict(aggregate_tps=statistics.median(speeds), request_decode_tps=statistics.median(decode_speeds))
        snapshot = client.stats()
        emit("stage_stats", mode=mode, stage=stage, stats=snapshot)
    if snapshot["slots"]["allocated"] != args.slots:
        issues.append("configured slots were not all allocated")
    if peak_busy < args.slots:
        issues.append(f"observed only {peak_busy} of {args.slots} slots busy together")
    return dict(cache_type=slots["cache_type"], slots=snapshot["slots"]["allocated"], cache_bytes=snapshot["slots"]["cache_bytes"],
                peak_busy=peak_busy, prefix_reuse=prefix_reuse, retrieval_hits=hits, retrieval_exact_hits=exact_hits, warm_medians=medians,
                generation_sha256=responses, issues=issues)


def pressure_prompt(load, lane, context):
    if load == "short":
        return (f"Sheet {lane}. Continue writing consecutive numbers on new lines to 99999.\n"
                + "\n".join(map(str, range(1001, 1060))) + "\n")
    repeats = context - 160
    return (f"Register {lane}. Remember the confirmation code.\n" + " item" * (repeats // 3)
            + "\nThe confirmation code is R4792.\n" + " item" * (repeats - repeats // 3)
            + "\nWhat is the confirmation code? Reply with the code only.")


def pressure(args, modes):
    long = args.pressure == "long"
    budget = 20 if long else 96
    prompts = [pressure_prompt(args.pressure, i, args.context) for i in range(args.slots)]
    ok = True
    for mode in modes:
        record = dict(model=args.model, mode=mode, context=args.context, requested_slots=args.slots, load=args.pressure,
                      seed=42, max_tokens=budget)
        stage = "startup"
        try:
            with server(args, mode, diagnose_startup=True) as origin:
                stage = "configuration"
                served = request(origin + "/v1/models", timeout=args.timeout)["data"][0]["id"]
                client = Client(origin, served, args.timeout)
                initial = client.stats()
                record.update(served=served, initial_stats=initial)
                slots = initial["slots"]
                formats = {"q8"} if mode == "q8" else {"fp16", "fp32"}
                if (not initial["backend"].startswith("cuda") or slots["cache_type"] not in formats
                        or slots["context_positions"] != args.context or not 1 <= slots["configured"] <= args.slots):
                    raise ValueError(f"unexpected backend or cache configuration: {initial['backend']} {slots}")
                stage = "inference"
                run = batch(client, prompts, budget, observe=True, capture_errors=True, poll_interval=0.04,
                            chat=long, seed=42, think=None)
                record.update(run)
                for sample in run["samples"]:
                    if "error" in sample:
                        continue
                    if long:
                        sample["prompt_context_fraction"] = sample["usage"]["prompt_tokens"] / args.context
                        sample["held_code_found"] = bool(re.search(r"\bR4792\b", sample["text"] or ""))
                    else:
                        sample["fixed_work"] = sample["finish"] == "length" and sample["usage"]["completion_tokens"] == budget
                stage = "final_stats"
                final = client.stats()
                # Scheduler lowers configured when a slot allocation fails. Low sampled
                # occupancy alone does not establish that the requested slots could not fit.
                reduced = final["slots"]["configured"] < args.slots
                record.update(final_stats=final, slots_reduced=reduced)
                if any("error" in s for s in run["samples"]):
                    status = "inference_error"
                elif "monitor_error" in run:
                    status = "stats_error"
                elif not long and not all(s["fixed_work"] for s in run["samples"]):
                    status = "incomplete_work"
                else:
                    status = "reduced_slots" if reduced else "completed"
        except StartupOOM as exc:
            status = "startup_oom"
            record.update(detail=str(exc))
        except Exception as exc:
            status = stage + "_error"
            record.update(error=type(exc).__name__, detail=str(exc))
        emit("pressure_result", status=status, **record)
        ok = ok and status in ("completed", "startup_oom", "reduced_slots")
    return int(not ok)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--classpath", help="packaged runtime classpath (defaults to the repo's target/classpath)")
    parser.add_argument("--java", default="java")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--records", type=int, default=96, help="binder entries per retrieval prompt")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--q8-first", action="store_true", help="reverse fresh server order")
    parser.add_argument("--pressure", choices=["short", "long"], help="run only the slot-capacity or near-context fixture")
    parser.add_argument("--kv-cache", choices=["auto", "q8"], help="run a single cache mode with --pressure (default: both)")
    args = parser.parse_args()
    if args.pressure:
        if not (1 <= args.slots <= 32 and args.context > (160 if args.pressure == "long" else 0) and args.timeout >= 1):
            parser.error("pressure needs 1..32 slots, a positive timeout/context, and context > 160 for long")
    elif args.kv_cache:
        parser.error("--kv-cache selects a single mode only with --pressure")
    elif not (2 <= args.slots <= 32 and 3 <= args.records <= 30000 and 1 <= args.tokens < args.context
              and args.repeats >= 1 and args.timeout >= 1):
        parser.error("need 2..32 slots, 3..30000 records, positive repeats/timeout and 0 < tokens < context")
    if not args.classpath:
        path = Path(__file__).resolve().parent / "../../target/classpath"
        if not path.is_file():
            parser.error("pass --classpath for the packaged runtime")
        args.classpath = path.read_text().strip()
    modes = ("q8", "auto") if args.q8_first else ("auto", "q8")
    if args.pressure:
        return pressure(args, [args.kv_cache] if args.kv_cache else modes)
    workload = fixtures(args.records, args.slots)
    emit("fixture", model=args.model, context=args.context, slots=args.slots, repeats=args.repeats,
         tokens=args.tokens, records=args.records, modes=modes, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    results = {}
    for mode in modes:
        try:
            with server(args, mode) as origin:
                results[mode] = run_mode(args, mode, Client(origin, args.model, args.timeout), workload)
            emit("mode_summary", mode=mode, **results[mode])
        except Exception as exc:
            emit("error", mode=mode, error=type(exc).__name__, detail=str(exc))
    if len(results) != 2:
        return 1
    auto, q8 = results["auto"], results["q8"]
    valid = not (auto["issues"] or q8["issues"])
    ratios = {stage: q8["warm_medians"][stage]["aggregate_tps"] / auto["warm_medians"][stage]["aggregate_tps"]
              for stage in ("solo", "concurrent")} if valid else None
    emit("comparison", measurement_ok=valid, cache_bytes_saved=auto["cache_bytes"] - q8["cache_bytes"] if auto["slots"] == q8["slots"] else None,
         q8_over_auto_aggregate_tps=ratios, auto=auto, q8=q8,
         identical_greedy_decode=auto["generation_sha256"] == q8["generation_sha256"] if valid else None)
    return int(not valid)


if __name__ == "__main__":
    sys.exit(main())
