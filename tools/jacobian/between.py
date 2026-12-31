#!/usr/bin/env python3
"""Count in how many questions a lens shows the word between the question and its answer.

Reads the folder that JacobianReadings wrote and the list of questions, separated by tabs: group, prompt, last
word of what the prompt describes, the word in between, answer. "The capital of the country containing Milan is"
describes a country by Milan, the word in between is Italy, the answer Rome. Only questions that the model
answers rightly count. A range such as 8-20 as third argument counts in these layers alone.
"""

import json
from pathlib import Path
import sys


def words(top):
    return {token["text"].strip() for token in top}


def shown(reading, described, skip, layers):
    """The first ten tokens of each of `layers`, from `skip` tokens behind the end of the description to the
    end of the prompt."""
    read, first = "", None
    for position, token in enumerate(reading["prompt"]):
        read += token["text"]
        if first is None and read.endswith(described):
            first = position + skip
    if first is None:
        raise ValueError(f"{described} does not end at a token in: {read}")
    return set().union(*(words(cell["top"]) for layer in reading["layers"] if layer["layer"] in layers
                         for cell in layer["positions"] if cell["position"] >= first))


def answered(reading, answer):
    """Whether the answer, or at least its first three letters, is among the model's first five tokens."""
    return any(answer.startswith(word) for word in words(reading["output"]["top"][:5]) if len(word) >= 3)


def count(folder, questions, lens, skip, layers):
    """The questions with a hit, and the average share of the group's other words that were shown."""
    hits, false = set(), []
    for i, (group, _, described, between, answer) in enumerate(questions):
        reading = json.loads((folder / f"{lens}-{i}.json").read_text())
        if answered(reading, answer):
            seen = shown(reading, described, skip, layers)
            others = [q[3] for q in questions if q[0] == group and q[3] != between]
            false.append(sum(other in seen for other in others) / len(others))
            if between in seen:
                hits.add(i)
    return hits, false


def main():
    folder = Path(sys.argv[1])
    questions = [line.split("\t") for line in Path(sys.argv[2]).read_text().splitlines()]
    first, last = map(int, sys.argv[3].split("-")) if len(sys.argv) > 3 else (0, 1000)
    layers = range(first, last + 1)
    lenses = sorted({path.name.rsplit("-", 1)[0] for path in folder.glob("*.json")}, key=lambda name: (name != "logit", name))
    for skip, where in ((0, "from the end of the description on"), (1, "behind it alone")):
        print(f"{where}:")
        found = {}
        for lens in lenses:
            hits, false = count(folder, questions, lens, skip, layers)
            found[lens] = hits
            wrong = sum(false) / len(false)
            groups = ", ".join(f"{group} {sum(questions[i][0] == group for i in hits)}" for group in dict.fromkeys(q[0] for q in questions))
            more = "" if lens == "logit" else f"; {len(hits - found['logit'])} that the logit lens has not, {len(found['logit'] - hits)} that it alone has"
            print(f"  {lens}: {len(hits)} of {len(false)} questions ({groups}), other words {wrong:.3f}, difference {len(hits) / len(false) - wrong:.2f}{more}")


if __name__ == "__main__":
    main()
