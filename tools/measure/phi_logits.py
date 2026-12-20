#!/usr/bin/env python3
"""The most likely next tokens after a few texts, by Microsoft's own weights of a Phi checkpoint, on the processor."""
#
# Writes src/test/resources/phi/logits.json, which PhiLogitsSuite holds the engine's files of
# the same checkpoint to (they are quantized, so the values are near, not equal). Fetches the
# checkpoint's weights from Hugging Face (Phi 4 Mini: 7.7 GB) and needs as much memory:
#   python3 -m venv /tmp/phi && /tmp/phi/bin/pip install transformers==4.57.1 accelerate
#   /tmp/phi/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
#   /tmp/phi/bin/python tools/measure/phi_logits.py
import json, os, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

REPOS = {"phi4-mini": "microsoft/Phi-4-mini-instruct"}
TEXTS = [
    "The three primary colors are red,",
    "The capital of France is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "<|user|>What is 17 + 25?<|end|><|assistant|>",
]
out = {}
for name, repo in REPOS.items():
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).eval()
    cases = []
    for text in TEXTS:
        ids = tok(text, add_special_tokens=False, return_tensors="pt")
        with torch.no_grad():
            last = model(**ids).logits[0, -1].float()
        top = torch.topk(torch.log_softmax(last, -1), 5)
        cases.append({"text": text, "ids": ids["input_ids"][0].tolist(),
                      "top": [{"id": int(i), "piece": tok.decode([int(i)]), "logprob": round(float(v), 4)} for v, i in zip(top.values, top.indices)]})
        print(name, repr(text), [(c["piece"], c["logprob"]) for c in cases[-1]["top"]])
    out[name] = {"repo": repo, "precision": "bfloat16", "cases": cases}
target = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "test", "resources", "phi", "logits.json")
json.dump(out, open(target, "w"), ensure_ascii=False, indent=1)
