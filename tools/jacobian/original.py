#!/usr/bin/env python3
"""Compare the readings of scallama with those of the publishers' own code.

  original.py CODE MODEL LENS.pt QUESTIONS.tsv READINGS

CODE is a copy of https://github.com/anthropics/jacobian-lens, MODEL the folder of the original model on Hugging
Face. READINGS holds what JacobianReadings read at the last position with an unquantized file of the same model:
`logit-N.json`, and `jlens-N.json` for the lens converted from LENS.pt. Needs PyTorch and transformers.
"""

import json
from pathlib import Path
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    code, model, lens, questions, readings = sys.argv[1:]
    sys.path.insert(0, code)
    from jlens import JacobianLens, from_hf

    network = from_hf(AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32), AutoTokenizer.from_pretrained(model))
    matrices = JacobianLens.load(lens)
    prompts = [line.split("\t")[1].replace("\\n", "\n") for line in Path(questions).read_text().splitlines()]
    for name, jacobian in (("logit", False), ("jlens", True)):
        lists = same = first = shared = 0
        furthest = 0.0
        for i, prompt in enumerate(prompts):
            reading = json.loads((Path(readings) / f"{name}-{i}.json").read_text())
            theirs, _, ids = matrices.apply(network, prompt, positions=[-1], use_jacobian=jacobian)
            if [token["id"] for token in reading["prompt"]] != ids[0].tolist():
                raise SystemExit(f"the tokens differ in: {prompt}")
            for layer in reading["layers"]:
                logits = theirs[layer["layer"]][0]
                ours = [token["id"] for token in layer["positions"][-1]["top"]]
                top = logits.topk(len(ours)).indices.tolist()
                lists += 1
                same += set(ours) == set(top)
                first += ours[0] == top[0]
                shared += len(set(ours) & set(top))
                furthest = max(furthest, *(abs(token["logit"] - logits[token["id"]].item()) for token in layer["positions"][-1]["top"]))
        print(f"{name}: {lists} lists of ten tokens, {same} with the same tokens, {first} with the same first token, "
              f"{shared / lists:.2f} of ten in common, logits at most {furthest:.4f} apart")


if __name__ == "__main__":
    main()
