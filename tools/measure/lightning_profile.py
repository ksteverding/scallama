#!/usr/bin/env python3
"""Compare three passes of one long Nemotron 3.5 Lightning 30B prompt.

    tools/measure/lightning_profile.py MODEL

Run alone on an idle card. Use the store name or the path to the GGUF.
The first pass warms the engine. By default the KV cache grows on demand
within a context of 131072 tokens.
For the long reservation, add --capacity 1048576. This asks for more memory
at load and can change the cache format, leave fewer experts on the card or
fail to fit. The prompt stays the same.

SCALLAMA_PROFILE waits for each operation to finish, so these times include
launch and synchronization costs. Use a separate ordinary run to measure speed.
"""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys

SCALLAMA = Path(__file__).resolve().parents[2] / "bin/scallama"
POSITIONS = (8192, 40960, 98304)
TOKENS = POSITIONS[-1] + 8192
HEADER = re.compile(r"Prompt profile at (\d+) for (\d+) rows in (\d+) ns, (\d+) ns outside operations, "
                    r"(\d+) positions, (\w+) KV")
OPERATION = re.compile(r"\s*(\S+)\s+(\d+) calls\s+(\d+[.,]\d+) ms\b")


def prompt_arguments(model):
    # Single digits separated by punctuation fit in one command-line argument.
    # Check the model's own tokenizer before committing the card to a long run.
    rng = random.Random(69)
    text = "".join(",".join(rng.choices("0123456789", k=16)) + "\n" for _ in range(TOKENS // 32))
    args = ["--model", model, "--prompt", text]
    result = subprocess.run([SCALLAMA, "--rebuild", "tokenize", *args], stdout=subprocess.PIPE, text=True)
    if result.returncode:
        raise SystemExit("Could not build scallama or tokenize the prompt.")
    count = len(json.loads(result.stdout.partition("\n")[0]))
    if count != TOKENS:
        raise SystemExit(f"Expected {TOKENS} tokens before any start token. The tokenizer counted {count}.")
    return args


@dataclass
class Profile:
    rows: int
    wall_ns: int
    outside_ns: int
    capacity: int
    format: str
    operations: dict


def read_profiles(lines):
    profiles = {}
    expected = 0
    stream = iter(lines)
    for line in stream:
        header = HEADER.fullmatch(line.strip())
        if not header:
            # Keep the engine's diagnostics but omit the lifetime totals at shutdown.
            if not OPERATION.match(line):
                print(line.rstrip(), file=sys.stderr)
            continue
        position, rows, wall, outside, capacity = map(int, header.groups()[:5])
        if position != expected or rows == 0 or outside > wall:
            raise SystemExit(f"Expected a valid pass at {expected}, got {line.strip()}")
        operations = {}
        for entry in stream:
            if entry.strip() == "End prompt profile":
                break
            match = OPERATION.match(entry)
            if not match or match[1] in operations:
                raise SystemExit(f"Unexpected operation at {position}: {entry.strip()}")
            operations[match[1]] = int(match[2]), float(match[3].replace(",", "."))
        else:
            raise SystemExit(f"Incomplete prompt profile at {position}.")
        if not operations:
            raise SystemExit(f"No timed operations at {position}.")
        profiles[position] = Profile(rows, wall, outside, capacity, header[6], operations)
        expected += rows
        print(f"Pass at {position} read {rows} tokens in {wall / 1e6:.1f} ms.", file=sys.stderr)
    return profiles


def report(profiles):
    covered = sum(p.rows for p in profiles.values())
    if covered < TOKENS:
        raise SystemExit(f"Prompt profiles cover {covered} tokens, expected at least {TOKENS}.")
    for position in POSITIONS:
        if position not in profiles or profiles[position].rows != profiles[0].rows:
            raise SystemExit(f"Missing a full pass at position {position}.")
    samples = [profiles[position] for position in POSITIONS]
    names = set().union(*(p.operations for p in samples))
    width = max(22, max(map(len, names)))

    def row(label, cells):
        print(f"{label:<{width}}" + "".join(f"{cell:>19}" for cell in cells))

    print(f"Each pass reads {samples[0].rows} tokens. Times are in milliseconds.")
    row("Starting position", POSITIONS)
    row("Reserved positions", (p.capacity for p in samples))
    row("KV format", (p.format for p in samples))
    row("Wall time", (f"{p.wall_ns / 1e6:.1f}" for p in samples))
    row("Host and other work", (f"{p.outside_ns / 1e6:.1f}" for p in samples))
    row("Timed operations", (f"{(p.wall_ns - p.outside_ns) / 1e6:.1f}" for p in samples))
    print()
    row("Operation", ["calls         ms"] * len(samples))
    for name in sorted(names, key=lambda name: (-samples[-1].operations.get(name, (0, 0))[1], name)):
        row(name, (f"{p.operations[name][0]:7d}{p.operations[name][1]:11.1f}" if name in p.operations
                   else "-" for p in samples))
    print("\nHost and other work includes copies, waits and profiler overhead outside timed operations.")
    print("Operation times include launch and synchronization. A dash means no calls in that pass.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", metavar="MODEL")
    parser.add_argument("--capacity", type=int, metavar="N",
                        help="reserve N positions from the start and set the context to N")
    args = parser.parse_args()
    if args.capacity is not None and args.capacity < TOKENS + 2:
        parser.error(f"allow at least {TOKENS + 2} positions for the prompt, a possible start token and one answer token")
    capacity = str(args.capacity or 131072)
    prompt = prompt_arguments(args.model)
    print(f"Requested a context of {capacity} positions.", flush=True)
    command = [SCALLAMA, "generate", "--raw", "--backend", "cuda", "--draft", "off", "--context", capacity,
               "--at-context-end", "stop", "--max-tokens", "1", "--temp", "0", *prompt]
    env = dict(os.environ, SCALLAMA_PROFILE="passes")
    if args.capacity is not None:
        env["SCALLAMA_FIRST_POSITIONS"] = capacity
    with subprocess.Popen(command, env=env,
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True) as proc:
        try:
            profiles = read_profiles(proc.stderr)
        except BaseException:
            proc.terminate()
            raise
    if proc.returncode:
        raise SystemExit(f"Generation failed with exit status {proc.returncode}.")
    report(profiles)


if __name__ == "__main__":
    main()
