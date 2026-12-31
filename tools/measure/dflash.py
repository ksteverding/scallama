#!/usr/bin/env python3
"""Estimate the gain from a block drafter on the local models, using one test build.

Run alone on the card. Repeat the command with the same output directory to finish
an interrupted run. --plan prints the estimate without building or using a card.
The measured times exclude model loading, warmup and reading the prompt.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from typing import NamedTuple


ROOT = Path(__file__).resolve().parents[2]
PREDICTION = {"qwen3.8:27b": 2, "qwen4:35b-a3b": 1}
MODELS = [*PREDICTION, "muse-glimmer-1.5:30b", "inkling-2-mini"]
WIDTHS = (1, 2, 4)

# Seven proposals. Each scalar length includes the target's own token.
QWEN38 = "https://huggingface.co/incoai/Qwen3.8-27B-DFlash2#acceptance-length"
MUSE = "https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-2x-RTX3090/blob/bb68521eb709f5ac7927dd6e42b35ef3c6d5a8eb/README.md#L174-L178"
LIMIT = ("These are proxies. Eight proposals exceed the seven available from "
         "the Qwen DFlash2 files and Inkling's bundled DSpark. "
         "A pass does not establish that a drafter supports a target or proposal count.")


def sources(model):
    data = {
        "DFlash": (4.704, "Qwen3.5 4B MT-Bench", "https://huggingface.co/z-lab/Qwen3.5-4B-DFlash#accept-length"),
        "DFlash2": (4.10, "Qwen3.8 27B MT-Bench", QWEN38),
        "DSpark": (3.01, "Qwen3.8 27B MT-Bench", QWEN38),
    }
    if model == "qwen4:35b-a3b":
        data["DFlash2"] = (3.008, "Qwen4 35B-A3B MT-Bench",
                           "https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2#evaluation-results")
    if model == "inkling-2-mini":
        data["DSpark"] = (3.81, "Inkling 2 Mini bundled drafter, eight-task mean",
                          "https://huggingface.co/intuit/Inkling-2-Mini-dspark#benchmarks")
    if model == "muse-glimmer-1.5:30b":
        data["DFlash2"] = ((.75, .57, .44, .35, .29, .08), "Muse Glimmer mixed traffic, positions 1–5 and 15", MUSE)
    return data


def means(length):
    if isinstance(length, tuple):
        # Treat the reported rates as prefix survival. Interpolate geometrically
        # between the fifth and fifteenth positions to estimate positions 6–8.
        p = (length[-1] / length[4]) ** (1 / 10)
        survival = length[:5] + tuple(length[4] * p ** i for i in (1, 2, 3))
        return {n: round(sum(survival[:n]), 6) for n in (2, 4, 8)}
    # Assume a constant chance of matching the next token given all earlier matches.
    # Then P(accept at least i) = p**i. Fit the seven-proposal observation by bisection.
    def accepted(p, n):
        return sum(p ** i for i in range(1, n + 1))

    low, high = 0.0, 1.0
    for _ in range(52):
        mid = (low + high) / 2
        if accepted(mid, 7) < length - 1:
            low = mid
        else:
            high = mid
    return {n: round(accepted(mid, n), 6) for n in (2, 4, 8)}


def settings(model):
    for name, (length, _, _) in sources(model).items():
        for n, mean in means(length).items():
            yield name, n, mean


class Step(NamedTuple):
    model: str
    trial: int
    requests: int
    kind: str
    proposals: int = 0
    mean: float = 0

    def tag(self):
        return f"{self.requests}:{self.kind}:{self.proposals}:{self.mean}"


def schedule(model, trials):
    for width in WIDTHS:
        arms = [("plain", 0, 0)]
        if width == 1 and model in PREDICTION:
            arms.append(("prediction", PREDICTION[model], 0))
        arms.extend(("synthetic", n, mean) for _, n, mean in settings(model))
        for trial in range(1, trials + 1):
            for arm in arms if trial % 2 else reversed(arms):
                yield Step(model, trial, width, *arm)


def estimate(args, pending):
    # One full warmup per distinct case in the JVM, including a plain reference.
    warmups = {step._replace(trial=0) for step in pending}
    warmups.update(Step(s.model, 0, s.requests, "plain") for s in pending)
    tokens = args.tokens * sum(step.requests for step in [*pending, *warmups])
    loads = len({s.model for s in pending})
    seconds = tokens / 50 + 60 * loads + (120 if pending else 0)
    print(f"About {seconds / 60:.1f} minutes for {len(pending)} remaining steps. "
          "Planning assumptions are 2 minutes to build, 1 minute per model and "
          "50 total tokens/s including warmups. Models must be installed.")
    print(f"One build, warm runs in alternating order, {args.trials} trials, "
          f"{args.tokens} tokens per request. Add {args.draft_us} us per synthetic batch pass.")
    print("Subtract one target token from each seven-proposal length and fit a constant conditional "
          "match probability. For Muse DFlash2 sum prefix rates, interpolating positions 6–8. "
          "Reuse these estimates at every request count.")
    print(LIMIT)
    for model in args.models:
        print(f"{model}  proposals and estimated mean accepted")
        for name, (length, task, source) in sources(model).items():
            print(f"  {name} {means(length)} from {task} {length}  {source}", flush=True)


def source_id():
    digest = hashlib.sha256()
    paths = [Path(__file__).resolve(), ROOT / "build.sbt", ROOT / "project/build.properties",
             *ROOT.glob("strict.sbt"), *(ROOT / "src/main").rglob("*"),
             *(ROOT / "src/test/scala").rglob("*.scala")]
    for path in sorted(paths):
        if path.is_file():
            digest.update(str(path.relative_to(ROOT)).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def command():
    # Reuse the incremental build but always refresh its full test classpath.
    subprocess.run(["sbt", "-batch", "cpuExpertClasspath"], cwd=ROOT, check=True)
    path = ROOT / "target/cpu-expert-classpath"
    return ["java", "--add-modules=jdk.incubator.vector", "--enable-native-access=ALL-UNNAMED",
            "-Xmx6g", "-XX:+UseParallelGC", "-XX:PerMethodRecompilationCutoff=-1",
            "-cp", path.read_text().strip()]


def model_ids(java, models):
    # The store names its weight files by digest. Record no local paths.
    listing = subprocess.check_output([*java, "scallama.Main", "list", "--json"], cwd=ROOT, text=True)
    selected = {name if ":" in name else name + ":latest" for name in models}
    return {m["name"]: dict(blob=Path(m["file"]).name, size=m["bytes"])
            for m in json.loads(listing) if m["name"] in selected}


def result(step, tokens, fields):
    if len(fields) == 2 and fields[0] in ("skip", "fail") and fields[1].strip():
        return {fields[0]: fields[1]}
    count, nanos, passes, accepted, drafts, proposed, target_passes = map(int, fields)
    if (count != (tokens - 1) * step.requests or nanos <= 0 or target_passes <= 0 or
            not 0 <= passes <= drafts <= passes * step.requests or
            not 0 <= accepted <= min(count - drafts, proposed) or
            not drafts <= proposed <= drafts * step.proposals or
            (step.kind != "plain") != (passes > 0)):
        raise ValueError(f"Invalid counters for {step}: {fields}")
    return dict(tokens=count, measured_ns=nanos, batch_passes=passes, accepted=accepted,
                drafts=drafts, proposed=proposed, target_passes=target_passes,
                mean_accepted=accepted / drafts if drafts else None)


def measure(java, steps, tokens, record):
    cmd = [*java, "scallama.DFlashTrial", steps[0].model, str(tokens), *(step.tag() for step in steps)]
    env = dict(os.environ, SCALLAMA_CACHE_DIR=str(ROOT / "target/kept"))
    done = 0
    with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for line in proc.stdout:
                if not line.startswith("DFLASH\t"):
                    print(line, end="", flush=True)
                    continue
                _, tag, *fields = line.rstrip("\n").split("\t")
                if done >= len(steps) or steps[done].tag() != tag:
                    raise ValueError(f"Unexpected result: {line.strip()}")
                record(steps[done], result(steps[done], tokens, fields))
                done += 1
        finally:
            if proc.poll() is None and done != len(steps):
                proc.terminate()
        if proc.wait():
            raise RuntimeError(f"Trial for {steps[0].model} exited with {proc.returncode}")
        if done != len(steps):
            raise RuntimeError(f"Missing result for {steps[done]}")


def rate(step, row, draft_us):
    elapsed = row["measured_ns"]
    if step.kind == "synthetic":
        elapsed += draft_us * 1000 * row["batch_passes"]
    return Fraction(row["tokens"] * 10**9, elapsed)


def verdict(args, records):
    lines = ["Median total decode tokens/s at 1, 2 and 4 requests. "
             f"Synthetic estimates include {args.draft_us} us per batch pass.",
             LIMIT,
             "N is the proposal count. Mean is the assumed number accepted per request and round.",
             "Need at least 1.10 times each baseline at one request and no loss at four.",
             "Prediction runs only on one request. Plain steps are the baseline at two and four."]
    winners = []
    for model in args.models:
        def median(width, kind, n=0, mean=0):
            steps = [Step(model, trial, width, kind, n, mean) for trial in range(1, args.trials + 1)]
            if all("measured_ns" in records.get(step, {}) for step in steps):
                return statistics.median(rate(s, records[s], args.draft_us) for s in steps)

        def show(values):
            return "  ".join(f"{float(v):7.2f}" if v else "      -" for v in values)

        def ratio(speed, baseline):
            return f"{float(speed / baseline):7.3f}x" if speed and baseline else "       -"

        lines.append(model)
        if model == "inkling-2-mini":
            lines.append("  DSpark uses the bundled drafter's eight-task mean of 3.81 including the target token.")
        issues = {f"{key} {row[key]}" for step, row in records.items() if step.model == model
                  for key in ("skip", "fail") if key in row}
        lines.extend(f"  {issue}" for issue in sorted(issues))
        plain = [median(w, "plain") for w in WIDTHS]
        if not any(plain) and issues:
            continue
        lines.append("  Proxy   N      Mean         1        2        4   1/plain    1/pred   4/plain")
        lines.append(f"  Plain                 {show(plain)}")
        required = [plain[0]]
        prediction = None
        if model in PREDICTION:
            prediction = median(1, "prediction", PREDICTION[model])
            lines.append(f"  Prediction            {show([prediction])}")
            required.append(prediction)
        for name, n, mean in settings(model):
            speeds = [median(w, "synthetic", n, mean) for w in WIDTHS]
            outcome = "incomplete"
            if all(plain + required + speeds):
                passed = 10 * speeds[0] >= 11 * max(required) and speeds[2] >= plain[2]
                outcome = "pass" if passed else "stop"
                if passed:
                    winners.append(f"{model} ({name} {n} proposals, mean {mean:.6f})")
            ratios = (ratio(speeds[0], plain[0]), ratio(speeds[0], prediction), ratio(speeds[2], plain[2]))
            lines.append(f"  {name:7} {n}  {mean:.6f}   {show(speeds)}  {'  '.join(ratios)}  {outcome}")
    lines.append("Proceed with " + ", ".join(winners) if winners else "Stop. No complete setting passed.")
    return "\n".join(lines)


def save(path, text):
    temp = path.with_suffix(".tmp")
    temp.write_text(text + "\n")
    temp.replace(path)


def run(args):
    path = args.out / "results.json"
    setup = dict(source=source_id(), models=args.models, tokens=args.tokens,
                 trials=args.trials, draft_us=args.draft_us)
    state = json.loads(path.read_text()) if path.exists() else {"setup": setup, "rows": []}
    plan = [step for model in args.models for step in schedule(model, args.trials)]
    rows = state["rows"]
    if state["setup"] != setup or len(rows) > len(plan):
        raise ValueError("Sources or options changed. Use a new output directory.")
    for step, row in zip(plan, rows):
        if step._asdict() != row["step"]:
            raise ValueError(f"Unexpected saved step for {step}")
    pending = plan[len(rows):]
    estimate(args, pending)
    if args.plan:
        return
    card = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,power.limit",
                                    "--format=csv,noheader"], text=True).strip()
    print("Card, memory, driver and power limit:", card, flush=True)
    if state.setdefault("card", card) != card:
        raise ValueError("Card changed. Use a new output directory.")
    args.out.mkdir(parents=True, exist_ok=True)

    def record(step, sample):
        rows.append(dict(step=step._asdict(), result=sample))
        save(path, json.dumps(state, indent=2))
        print(f"{len(rows)}/{len(plan)} {step.model} trial {step.trial} {step.tag()} {sample}", flush=True)

    if pending:
        java = command()
        weights = model_ids(java, args.models)
        if state.setdefault("weights", weights) != weights:
            raise ValueError("Model weights changed. Use a new output directory.")
        state["sources"] = {model: sources(model) for model in args.models}
        for model in args.models:
            steps = [step for step in pending if step.model == model]
            if steps:
                measure(java, steps, args.tokens, record)
    report = verdict(args, {step: row["result"] for step, row in zip(plan, rows)})
    save(args.out / "verdict.txt", report)
    print(report)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", metavar="OUT", type=Path)
    parser.add_argument("--draft-us", type=int, required=True,
                        help="assumed microseconds for one drafter pass across the whole batch")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--model", dest="models", choices=MODELS, action="append", help="repeat to select models")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    args.models = args.models or MODELS
    if not 16 <= args.tokens <= 1024 or args.trials < 2 or args.draft_us <= 0:
        parser.error("need 16 to 1024 tokens, at least two trials and positive --draft-us")
    if len(set(args.models)) != len(args.models):
        parser.error("each model may be selected once")
    return args


if __name__ == "__main__":
    try:
        run(arguments())
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
