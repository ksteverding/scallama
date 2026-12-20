#!/usr/bin/env python3
"""One request at a time, with fresh and warmed rates when only some experts fit."""
import argparse
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
READY = re.compile(r"^serving .* at (http://[^\s/]+)/v1$", re.MULTILINE)

TASK = ("Design a five-day walking tour of a fictional lakeside city for visitors who "
        "enjoy architecture, public gardens and railways. Explain how you arranged the "
        "stops. Write at least 1,200 words, with a detailed itinerary for every day.")


def prompt(channel):
    return (f"<|start|>user<|message|>{TASK}<|end|>"
            f"<|start|>assistant<|channel|>{channel}<|message|>")


def post(url, data):
    req = Request(url, json.dumps(data).encode(), {"Content-Type": "application/json"})
    with urlopen(req, timeout=3600) as response:
        return json.load(response)


def request(engine, url, model, channel, tokens, context):
    text = prompt(channel)
    if engine == "scallama":
        path = "/v1/completions"
        data = dict(model=model, prompt=text, temperature=0, seed=1, max_tokens=tokens)
    else:
        path = "/api/generate"
        data = dict(model=model, prompt=text, raw=True, stream=False, keep_alive="10m",
                    options=dict(temperature=0, seed=1, repeat_penalty=1,
                                 num_predict=tokens, num_ctx=context))
    result = post(url.rstrip("/") + path, data)
    if engine == "ollama":
        return result["eval_count"], result["eval_count"] * 1e9 / result["eval_duration"]
    return result["usage"]["completion_tokens"], result["timings"]["tokens_per_second"]


def wait_card_idle():
    subprocess.run(["bash", "-c", 'source "$1" && wait_card_idle', "gpt_oss_speed", HERE / "common.sh"],
                   check=True, stdout=sys.stderr)


def partial_pool(url):
    with urlopen(url.rstrip("/") + "/stats", timeout=30) as response:
        pool = json.load(response)["expert_cache"]
    return pool is not None and pool["cached_bytes"] < pool["total_bytes"]


@contextmanager
def server(model, context, log, timeout):
    with log.open("w") as output:
        proc = subprocess.Popen([ROOT / "bin/scallama", "--rebuild", "serve", "--backend", "cuda",
                                 "--model", model, "--context", str(context), "--parallel", "1", "--port", "0"],
                                cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        ready = False
        try:
            deadline = time.monotonic() + timeout
            while True:
                lines = log.read_text(errors="replace")
                match = READY.search(lines)
                if proc.poll() is not None or time.monotonic() >= deadline:
                    raise SystemExit("Scallama failed to start.\n" + "\n".join(lines.splitlines()[-25:]))
                if match:
                    ready = True
                    break
                time.sleep(0.5)
            yield match[1]
        finally:
            # The launcher forwards TERM to Java while recording its JVM cache. Keep its
            # stderr filter alive to drain the shutdown profile. A failed build or a stuck
            # shutdown can be cleaned up using the private process group.
            try:
                if ready:
                    proc.terminate()
                else:
                    os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()


def measure(engine, url, args, modes, warmup):
    def sample(mode, tokens):
        channel = "analysis" if mode == "reasoning" else "final"
        return request(engine, url, args.model, channel, tokens, args.context)

    def run(mode, tokens):
        count, rate = sample(mode, tokens)
        if count != tokens:
            raise SystemExit(f"{engine} {mode} sampled {count}/{tokens}. Use a common shorter --tokens.")
        return rate

    if warmup is None:
        for mode in modes:
            run(mode, min(64, args.tokens))
    else:
        # Only the first channel gets the first request of the process. An attached
        # server can already have served work before this client connected.
        for i, mode in enumerate(modes):
            phase = "fresh" if i == 0 and not args.url else "before warm-up"
            rate = run(mode, args.tokens)
            print(f"{engine} {args.model} {mode} {phase}: {args.tokens} tokens, {rate:.2f} tokens/s", flush=True)
        for mode in modes:
            # Read a longer continuation even for a short timed run. If it ends
            # early or the context is small, count only tokens actually produced.
            remaining = warmup
            while remaining:
                limit = remaining if remaining < args.context else args.tokens
                count, _ = sample(mode, limit)
                if not 0 < count <= limit:
                    raise SystemExit(f"{engine} {mode} warm-up produced {count}/{limit} tokens.")
                remaining -= count
    # Reverse the order on the same warm process so both channels run early and late.
    rates = {mode: [] for mode in modes}
    for order in (modes, modes[::-1]):
        for mode in order:
            rates[mode].append(run(mode, args.tokens))
    for mode, (first, second) in rates.items():
        phase = "" if warmup is None else f" warmed ({warmup} warm-up tokens/channel)"
        print(f"{engine} {args.model} {mode}{phase}: {args.tokens} tokens/run, "
              f"{first:.2f} and {second:.2f} tokens/s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", nargs="?", default="both", choices=("both", "scallama", "ollama"))
    p.add_argument("--model", default="gpt-oss:20b")
    p.add_argument("--url", help="use an existing server for a single-engine run")
    p.add_argument("--server-log", type=Path, help="keep the launched Scallama server's output")
    p.add_argument("--start-timeout", type=int, default=1800, metavar="SECONDS")
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--warmup-tokens", type=int, metavar="N",
                   help="print a pre-warm rate, then generate N untimed tokens per channel (automatic for a partial pool: 300)")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--mode", choices=("both", "reasoning", "final"), default="both")
    args = p.parse_args()
    if args.url and args.engine == "both":
        p.error("--url needs one engine")
    if not 0 < args.tokens < args.context or args.start_timeout <= 0:
        p.error("need positive --tokens below --context and a positive --start-timeout")
    if args.warmup_tokens is not None and args.warmup_tokens < 1:
        p.error("--warmup-tokens must be positive")
    warmup = args.warmup_tokens
    modes = ("reasoning", "final") if args.mode == "both" else (args.mode,)
    if args.engine in ("both", "scallama"):
        with tempfile.TemporaryDirectory() as tmp:
            if not args.url:
                wait_card_idle()
            log = args.server_log or Path(tmp, "serve.log")
            managed = server(args.model, args.context, log, args.start_timeout)
            with (nullcontext(args.url) if args.url else managed) as url:
                if not args.url:
                    for line in log.read_text(errors="replace").splitlines():
                        if line.startswith(("experts:", "experts at load:", "experts by use:")):
                            print(line, flush=True)
                if warmup is None and partial_pool(url):
                    warmup = 300
                measure("scallama", url, args, modes, warmup)
    if args.engine in ("both", "ollama"):
        wait_card_idle()
        url = args.url or f"http://127.0.0.1:{os.environ.get('OLLAMA_PORT', '11434')}"
        try:
            measure("ollama", url, args, modes, warmup)
        finally:
            post(url.rstrip("/") + "/api/generate", {"model": args.model, "keep_alive": 0, "stream": False})


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
