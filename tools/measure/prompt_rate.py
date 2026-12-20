#!/usr/bin/env python3
"""Prompt reading of one engine: the same raw text of about TOKENS tokens, one token asked for.

prompt_rate.py ENGINE URL MODEL TOKENS [RUNS]

ENGINE is `scallama` (an OpenAI-compatible server of this engine) or `ollama` (Ollama's own API,
raw mode). Every run begins with a number of its own, so that neither engine finds the text in a
cache. The rate is the prompt tokens the engine counted over the request's whole time on this
side, the same measure for both; Ollama's own figure (prompt_eval_duration) is printed beside.
NUM_CTX sets Ollama's context (default 16384); this engine's server has its own --context.
SALT (default 0) starts the numbering elsewhere, for a second call against the same server.
"""
import json
import os
import sys
import time
import urllib.request

WORDS = ("the river engine forest star harbour signal valley lantern copper winter garden "
         "railway bridge market quiet northern record letter mountain").split()


def text(tokens, run):
    # About 1.2 words to a token for these words in the gpt-oss and Llama vocabularies.
    words = [WORDS[(i * 7 + run) % len(WORDS)] for i in range(int(tokens / 1.2))]
    return f"Note {run * 7919 % 100003}: " + " ".join(words)


def post(url, body):
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    began = time.perf_counter()
    reply = json.load(urllib.request.urlopen(request, timeout=1800))
    return reply, time.perf_counter() - began


def main():
    engine, url, model, tokens = sys.argv[1], sys.argv[2].rstrip("/"), sys.argv[3], int(sys.argv[4])
    runs = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    rates = []
    for run in range(runs + 1):  # the first warms the engine and is not counted
        prompt = text(tokens, run + tokens + 1000 * int(os.environ.get("SALT", "0")))
        if engine == "ollama":
            reply, seconds = post(f"{url}/api/generate", {
                "model": model, "prompt": prompt, "raw": True, "stream": False,
                "options": {"num_predict": 1, "temperature": 0, "num_ctx": int(os.environ.get("NUM_CTX", "16384"))}})
            counted = reply["prompt_eval_count"]
            own = counted / (reply["prompt_eval_duration"] / 1e9)
        else:
            reply, seconds = post(f"{url}/v1/completions", {
                "model": model, "prompt": prompt, "max_tokens": 1, "temperature": 0})
            counted = reply["usage"]["prompt_tokens"]
            own = None
        if run > 0:
            rates.append(counted / seconds)
            print(f"{engine} {model} {counted} tokens: {seconds * 1000:.1f} ms, {counted / seconds:.1f} tokens/s"
                  + (f" (its own {own:.1f})" if own else ""), flush=True)
    rates.sort()
    print(f"{engine} {model} about {tokens} tokens: median {rates[len(rates) // 2]:.1f} tokens/s")


if __name__ == "__main__":
    main()
