#!/usr/bin/env python3
"""Measure warm one- and four-reader SSE waves against an already running server.

With --keep-open each reader keeps one connection for all its requests, and the waves
alternate with waves on fresh connections, so first text can be compared both ways.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import http.client
import json
import math
from statistics import median
from threading import Barrier
from time import monotonic
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


@dataclass
class Reading:
    tokens: int
    start: float
    first: float
    end: float
    gaps: list[float]
    text_sha256: str


def read(url, lane, limit, ready, kept=None):
    """One streamed request; `kept` is a connection to reuse, else a fresh one is opened."""
    prompt = f"Chapter {lane + 1}. List the positive integers in order and spell out each number.\n1. One\n2."
    data = dict(prompt=prompt, temperature=0, seed=42, max_tokens=limit,
                stream=True, stream_options={"include_usage": True})
    body = json.dumps(data).encode()
    request = Request(url.rstrip("/") + "/v1/completions", body, {"Content-Type": "application/json"})
    ready.wait()
    start = monotonic()
    times, pieces = [], []
    tokens, finished = None, False
    if kept is not None:
        kept.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        opened = kept.getresponse()
    else:
        opened = urlopen(request, timeout=360)
    with opened as response:
        for line in iter(response.readline, b""):
            if line.startswith(b"data: "):
                payload = line[6:].strip()
                if payload == b"[DONE]":
                    break
                event = json.loads(payload)
                if "usage" in event:
                    tokens = event["usage"]["completion_tokens"]
                for choice in event["choices"]:
                    if choice["text"]:
                        times.append(monotonic())
                        pieces.append(choice["text"])
                    if choice["finish_reason"]:
                        finished = True
        else:
            raise RuntimeError("truncated stream")
        # A kept connection is reused only once the whole chunked body is read.
        response.read()
    end = monotonic()
    if not finished or not times or not tokens:
        raise RuntimeError("stream omitted text, finish reason or usage")
    return Reading(tokens, start, times[0], end, [b-a for a, b in zip(times, times[1:])], hashlib.sha256("".join(pieces).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--widths", default="1,4", help="reader counts of the waves, at most 4")
    parser.add_argument("--keep-open", action="store_true",
                        help="alternate waves on kept connections with waves on fresh ones")
    args = parser.parse_args()
    where = urlsplit(args.url)
    kept = [http.client.HTTPConnection(where.hostname, where.port, timeout=360) for _ in range(4)]
    if min(args.tokens, args.rounds) < 1:
        parser.error("tokens and rounds must be positive")
    with ThreadPoolExecutor(4) as pool:
        def wave(n, keep=False):
            ready = Barrier(n)
            return list(pool.map(lambda lane: read(args.url, lane, args.tokens, ready, kept[lane] if keep else None), range(n)))

        ways = (False, True) if args.keep_open else (False,)
        widths = tuple(int(w) for w in args.widths.split(","))
        for n in widths:
            for keep in ways:
                wave(n, keep)
        for trial in range(args.rounds):
            for n, keep in [(n, k) for n in (widths if trial % 2 == 0 else widths[::-1]) for k in (ways if trial % 2 == 0 else ways[::-1])]:
                rows = wave(n, keep)
                wall = max(r.end for r in rows) - min(r.start for r in rows)
                gaps = sorted(t * 1000 for r in rows for t in r.gaps)
                print(json.dumps(dict(trial=trial + 1, readers=n, kept_open=keep, tokens=[r.tokens for r in rows],
                                      text_sha256=[r.text_sha256 for r in rows],
                                      aggregate_tokens_s=sum(r.tokens for r in rows)/wall,
                                      reader_tokens_s=[r.tokens/(r.end-r.start) for r in rows],
                                      ttft_ms=[1000*(r.first-r.start) for r in rows],
                                      inter_event_p50_ms=median(gaps) if gaps else None,
                                      inter_event_p99_ms=gaps[math.ceil(.99*len(gaps))-1] if gaps else None)),
                      flush=True)


if __name__ == "__main__":
    main()
