#!/usr/bin/env python3
"""Capture the live Ollama /api/embed oracle, or reproduce CPU runner fixtures offline."""
import argparse
import base64
import json
import os
from pathlib import Path
import struct
import subprocess
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
CASES = HERE / "fixtures" / "encoder-inputs.json"
GEMMA = "embeddinggemma-2:740m"
MODELS = ("all-minilm", "mxbai-embed-large", "bge-m3", "nomic-embed-text", GEMMA)


def model_inputs(model, inputs):
    if model != GEMMA:
        return inputs
    # Distinct sections put different keys on either side of the window and batch edges.
    return {"short": inputs["ferry-query"],
            "across-window": " ".join([inputs["frost-note"]] * 22 + [inputs["ferry-note"]] * 35
                                      + [inputs["kiln-note"]] * 27)}


def request(host, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(host + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)


def save(folder, model, fixture):
    target = folder / (model.replace(":", "-") + ".json")
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(fixture, allow_nan=False, ensure_ascii=False) + "\n")
    temporary.replace(target)
    print(f"Wrote {target}", flush=True)


def capture_http(folder, inputs, models, required):
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    if "://" not in host:
        host = "http://" + host
    subprocess.run(["ollama", "list"], check=True)
    tags = {m["name"]: m["digest"] for m in request(host, "/api/tags")["models"]}
    version = request(host, "/api/version")["version"]
    for model in models:
        tag = model if ":" in model else model + ":latest"
        if tag not in tags:
            if required:
                raise ValueError(f"missing {tag}, run ollama pull {tag}")
            print(f"Missing {tag}", flush=True)
            continue
        records = {}
        try:
            for key, text in model_inputs(model, inputs).items():
                try:
                    result = request(host, "/api/embed", {
                        "model": tag, "input": [text], "truncate": False,
                        "options": {"num_gpu": 0, **({"num_ctx": 2048} if model == GEMMA else {})},
                    })
                except urllib.error.HTTPError as error:
                    detail = error.read().decode()
                    if model == GEMMA:
                        raise ValueError(f"{tag} {key} returned HTTP {error.code}: {detail}") from error
                    records[key] = {"text": text, "status": error.code, "error": detail}
                    print(f"{tag} {key} returned HTTP {error.code}", flush=True)
                    continue
                vector, = result["embeddings"]
                records[key] = {"text": text, "vector": vector, "tokens": result.get("prompt_eval_count", 0)}
        finally:
            subprocess.run(["ollama", "stop", tag], check=True)
        save(folder, model, {"source": "Ollama /api/embed", "version": version, "tag": tag,
                             "manifest": tags[tag], "inputs": records})


def capture_runner(args, folder, inputs, models):
    version = subprocess.check_output([args.lib / "llama-server", "--version"],
                                      text=True, stderr=subprocess.STDOUT).strip()
    long_word = "go"
    for model in models:
        name, _, tag = model.partition(":")
        manifest = args.store / "manifests/registry.ollama.ai/library" / name / (tag or "latest")
        if not manifest.is_file():
            if args.model:
                raise ValueError(f"missing manifest {manifest}")
            print(f"Missing {name}:{tag or 'latest'}", flush=True)
            continue
        layers = json.loads(manifest.read_text())["layers"]
        digest = next(t["digest"] for t in layers if t["mediaType"] == "application/vnd.ollama.image.model")
        blob = args.store / "blobs" / digest.replace(":", "-")
        texts = dict(model_inputs(model, inputs))
        if args.full_context and model == "bge-m3":
            texts["full-context"] = " ".join([long_word] * 8190)
        lines = subprocess.check_output([args.runner, args.lib, blob, *texts.values()], text=True).splitlines()
        if len(lines) != 2 * len(texts):
            raise ValueError(f"incomplete runner output for {model}")
        records = {}
        origin = {"source": "Ollama bundled libllama, CPU", "runner": version, "gguf": digest}
        for i, key in enumerate(texts):
            ids = list(map(int, lines[2 * i].split()))
            vector = list(map(float, lines[2 * i + 1].split()))
            packed = base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode()
            if key == "full-context":
                if len(ids) != 8192 or len(set(ids[1:-1])) != 1:
                    raise ValueError("full-context input no longer has the expected shape")
                save(folder, model + "-context", {**origin, "word": long_word, "repetitions": len(ids) - 2,
                                                  "token": ids[1], "f32le": packed})
            else:
                records[key] = {"ids": ids, "f32le": packed}
                if model == GEMMA:
                    records[key]["text"] = texts[key]
                    if key == "across-window" and not 1024 < len(ids) <= 2048:
                        raise ValueError("Gemma fixture must cross the 1024-row batch edge")
        save(folder, model, {**origin, "inputs": records})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", choices=MODELS, help="capture just this tag")
    parser.add_argument("--runner", type=Path, help="compiled tools/measure/encoder-reference.cpp")
    parser.add_argument("--lib", type=Path, default=Path("/usr/local/lib/ollama"))
    parser.add_argument("--store", type=Path, default=Path(os.environ.get("OLLAMA_MODELS", "/var/lib/ollama")))
    parser.add_argument("--full-context", action="store_true", help="also capture the 8192-token BGE runner vector")
    args = parser.parse_args()
    if args.full_context and not args.runner:
        parser.error("--full-context needs --runner")
    folder = args.output or HERE.parents[1] / "target" / ("encoder-runner" if args.runner else "encoder-reference")
    folder.mkdir(parents=True, exist_ok=True)
    inputs = json.loads(CASES.read_text())["inputs"]
    models = (args.model,) if args.model else MODELS
    if args.runner:
        capture_runner(args, folder, inputs, models)
    else:
        capture_http(folder, inputs, models, required=bool(args.model))


if __name__ == "__main__":
    main()
