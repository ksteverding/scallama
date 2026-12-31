#!/usr/bin/env python3
"""The evaluation that the publishers of the Jacobian lens released, for a lens of scallama.

  published.py choose EVALUATIONS N > questions.tsv   N questions of each set, spread evenly over it
  published.py count READINGS questions.tsv           pass@1 and pass@10 of each lens that JacobianReadings read

EVALUATIONS is the folder data/evaluations of https://github.com/anthropics/jacobian-lens. Its README fixes where
each set is read and the measure: the share of a question's words whose best rank over all layers is at most k,
averaged over the questions. It gives numbers and operations of the arithmetic set as signs or as words.
"""

import json
from pathlib import Path
import sys

NUMBERS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
           "seventeen eighteen nineteen twenty").split()
SIGNS = {
    "addition": "+ plus add added sum",
    "subtraction": "- − minus subtract subtracted difference",
    "multiplication": "* × times multiply multiplied product",
    "division": "/ ÷ divide divided quotient",
    "mod": "% modulo modulus remainder",
    "squared": "^ ** ² square",
}


def cut(group, item):
    """The prompt up to the token that is read."""
    prompt = item["prompt"]
    if group == "poetry":
        return prompt[:prompt.rindex("\n") + 1]  # the end of the couplet's first line
    # The token before the target: a space belongs to the word behind it, but not to a digit.
    return prompt if item.get("target", "")[:1].isdigit() else prompt.rstrip(" ")


def choose(folder, count):
    for path in sorted(folder.glob("lens-eval-*.json")):
        group = path.stem.removeprefix("lens-eval-")
        items = json.loads(path.read_text())["items"]
        for item in (items[i * len(items) // count] for i in range(count)):
            print(group, cut(group, item).replace("\n", "\\n"), "|".join(item["intermediates"]), sep="\t")


def forms(group, word):
    """The texts of a token that count as `word`."""
    more = SIGNS.get(word, "").split() if group == "order-ops" else []
    if group == "order-ops" and word.isdigit() and int(word) < len(NUMBERS):
        more = [NUMBERS[int(word)]]
    return {form.lower() for form in [word, *more]}


def ranks(reading):
    """The best rank over all layers of each text that is listed, from 1."""
    best = {}
    for layer in reading["layers"]:
        for rank, token in enumerate(layer["positions"][-1]["top"], 1):
            text = token["text"].strip().lower()
            best[text] = min(rank, best.get(text, rank))
    return best


def share(seen, group, words, most):
    return sum(any(seen.get(form, most + 1) <= most for form in forms(group, word)) for word in words) / len(words)


def mean(values):
    return sum(values) / len(values)


def count(folder, questions):
    groups = list(dict.fromkeys(group for group, _, _ in questions))
    known = {group: {word for g, _, words in questions if g == group for word in words} for group in groups}
    lenses = sorted({path.name.rsplit("-", 1)[0] for path in folder.glob("*.json")}, key=lambda name: (name != "logit", name))
    first = None
    for lens in lenses:
        passed, listed, others = [], [], []
        for i, (group, _, words) in enumerate(questions):
            seen = ranks(json.loads((folder / f"{lens}-{i}.json").read_text()))
            passed.append(share(seen, group, words, 1))
            listed.append(share(seen, group, words, 10))
            others.append(share(seen, group, sorted(known[group] - set(words)), 10))
        print(f"{lens}: pass@1 {mean(passed):.3f}, pass@10 {mean(listed):.3f}, other words of the set {mean(others):.3f}")
        for group in groups:
            at = [i for i, question in enumerate(questions) if question[0] == group]
            print(f"  {group}: pass@1 {mean([passed[i] for i in at]):.3f}, pass@10 {mean([listed[i] for i in at]):.3f}")
        if first is None:
            first = listed
        else:
            more, less = (sum(sign * (a - b) > 0 for a, b in zip(listed, first)) for sign in (1, -1))
            print(f"  against {lenses[0]}: {mean(listed) - mean(first):+.3f}, more in {more} questions, less in {less}")


def main():
    if sys.argv[1] == "choose":
        choose(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        rows = [line.split("\t") for line in Path(sys.argv[3]).read_text().splitlines()]
        count(Path(sys.argv[2]), [(group, prompt, words.split("|")) for group, prompt, words in rows])


if __name__ == "__main__":
    main()
