"""HTTP workload and table for embed.sh. Times include delivery of the whole response body."""
import argparse
import csv
from ipaddress import ip_address
from collections import defaultdict
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPSConnection
import json
import os
from pathlib import Path
import re
import socket
from statistics import median
import subprocess
import sys
from time import perf_counter, sleep
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
MODELS = ("all-minilm", "mxbai-embed-large", "bge-m3", "nomic-embed-text")
COLORS = ("red", "blue", "green", "black", "white", "pink", "gold", "gray")
PLACES = ("lake", "hill", "park", "road", "farm", "river", "field", "town")
ITEMS = ("bag", "coat", "book", "box", "hat", "key", "cup", "map")


def inputs(size, count, sample):
    # Different texts in a batch, with the same words on both engines. About
    # 16 framed tokens for one sentence and 400 for the longer passage.
    def sentence(i):
        return (f"The {COLORS[i % 8]} {ITEMS[(i // 64) % 8]} was on the "
                f"bench by the {PLACES[(i // 8) % 8]} when we left.")

    lines = 1 if size == "short" else 28
    return [" ".join(sentence(i + 137 * sample + 17 * j) for j in range(lines)) for i in range(count)]


@contextmanager
def connection(url):
    base = urlsplit(url)
    client = {"http": HTTPConnection, "https": HTTPSConnection}[base.scheme](base.hostname, base.port, timeout=1800)
    try:
        client.connect()
        sock = client.sock

        def request(path, body=None):
            if client.sock is not sock:
                raise RuntimeError("server closed the cell's keep-alive connection")
            data = None if body is None else json.dumps(body, separators=(",", ":")).encode()
            start = perf_counter()
            client.request("GET" if body is None else "POST", base.path.rstrip("/") + path,
                           body=data, headers={"Content-Type": "application/json"})
            with client.getresponse() as response:
                raw = response.read()
            seconds = perf_counter() - start
            if response.status != 200:
                raise ValueError(f"{path} returned {response.status}: {raw[:500]!r}")
            return json.loads(raw), seconds

        yield request
    finally:
        client.close()


def embed(args, request, texts):
    data = dict(model=args.model, input=texts, truncate=False)
    if args.engine == "ollama":
        # MiniLM's named default is 256. Both engines run the long text intact at 512.
        data.update(options={"num_ctx": 512}, keep_alive=-1)
    answer, seconds = request("/api/embed", data)
    tokens = answer["prompt_eval_count"]
    if len(answer["embeddings"]) != len(texts) or tokens <= 0:
        raise ValueError(f"{args.model} incomplete batch of {len(texts)}")
    return {"tokens": tokens, "seconds": seconds}


def local_ollama(url):
    host = urlsplit(url if "://" in url else "//" + url).hostname
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def endpoint_processes(url, proc=Path("/proc")):
    """Linux listener and its descendants. Ambiguous/reused listeners provide no evidence."""
    endpoint = urlsplit(url if "://" in url else "//" + url)
    port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
    addresses = {ip_address(a[4][0]) for a in socket.getaddrinfo(endpoint.hostname, port, type=socket.SOCK_STREAM)}
    inodes = set()
    for table in ("tcp", "tcp6"):
        path = proc / "net" / table
        if not path.exists():
            continue
        for line in path.read_text().splitlines()[1:]:
            fields = line.split()
            addr, local_port = fields[1].split(":")
            if fields[3] != "0A" or int(local_port, 16) != port:
                continue
            raw = bytes.fromhex(addr)
            address = ip_address(b"".join(int.from_bytes(raw[i:i+4], sys.byteorder).to_bytes(4, "big")
                                          for i in range(0, len(raw), 4)))
            if address in addresses or address.is_unspecified or getattr(address, "ipv4_mapped", None) in addresses:
                inodes.add(fields[9])
    if len(inodes) != 1:
        return set()
    target = f"socket:[{inodes.pop()}]"
    owners = set()
    children = defaultdict(list)
    for process in proc.glob("[0-9]*"):
        try:
            pid = int(process.name)
            stat = (process / "stat").read_text().rsplit(")", 1)[1].split()
            children[int(stat[1])].append(pid)
            for fd in (process / "fd").iterdir():
                try:
                    if os.readlink(fd) == target:
                        owners.add(pid)
                        break
                except FileNotFoundError:
                    continue
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    if len(owners) != 1:
        return set()
    pending = list(owners)
    while pending:
        for child in children[pending.pop()]:
            if child not in owners:
                owners.add(child)
                pending.append(child)
    return owners


def runner_on_device(runner, proc=Path("/proc")):
    """Also require the local executable and an open file on the reported GPU."""
    process = proc / str(runner["pid"])
    try:
        if (process / "exe").resolve(strict=True).name != Path(runner["process"]).name:
            return False
        for info in (proc / "driver/nvidia/gpus").glob("*/information"):
            fields = dict(line.split(":", 1) for line in info.read_text().splitlines() if ":" in line)
            if fields.get("GPU UUID", "").strip() != runner["uuid"]:
                continue
            device = f"/dev/nvidia{int(fields['Device Minor'])}"
            for fd in (process / "fd").iterdir():
                try:
                    if os.readlink(fd) == device:
                        return True
                except FileNotFoundError:
                    continue
    except (OSError, KeyError, ValueError):
        pass
    return False


def ollama_placement(url):
    snapshot = {"host": url, "measured_uuid": None, "runners": [], "verified": False}
    if not local_ollama(url):
        return snapshot
    try:
        snapshot["measured_uuid"] = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
        apps = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader"], text=True)
        for uuid, pid, name in csv.reader(apps.splitlines(), skipinitialspace=True):
            if Path(name.strip()).name in ("ollama", "ollama_llama_server", "ollama-runner"):
                snapshot["runners"].append({"uuid": uuid.strip(), "pid": int(pid), "process": name.strip()})
        owned = endpoint_processes(url)
        snapshot["endpoint_runners"] = [r for r in snapshot["runners"] if r["pid"] in owned]
        snapshot["verified"] = (snapshot["measured_uuid"].startswith("GPU-") and
                                len({r["pid"] for r in snapshot["endpoint_runners"]}) == 1 and
                                {r["uuid"] for r in snapshot["endpoint_runners"]} == {snapshot["measured_uuid"]} and
                                all(runner_on_device(r) for r in snapshot["endpoint_runners"]))
    except (OSError, subprocess.CalledProcessError, ValueError, csv.Error) as error:
        snapshot["error"] = str(error)
    return snapshot


def card(args, request):
    if args.engine == "scallama":
        info, _ = request("/stats")
        return (info["model"] == args.model and info["backend"].startswith("cuda:")
                and info["encoder_cpu_fallback_texts"] == 0)
    info, _ = request("/api/ps")
    if len(info["models"]) != 1:
        return False
    model = info["models"][0]
    size = model.get("size")
    return (model["name"].removesuffix(":latest") == args.model and isinstance(size, int)
            and size > 0 and model.get("size_vram") == size)


def same_card(snapshots):
    return (len(snapshots) == 2 and all(s["verified"] for s in snapshots)
            and snapshots[0]["measured_uuid"] == snapshots[1]["measured_uuid"]
            and bool(snapshots[0].get("endpoint_runners"))
            and snapshots[0]["endpoint_runners"] == snapshots[1].get("endpoint_runners"))


def warm_count(count):
    # Each short framed length tunes independently. The four checkpoints have at most
    # four product shapes (up to five candidates each) and one attention geometry
    # (up to six candidates), eight passes per candidate: at most 208 trials.
    minimum = {1: 256, 16: 5, 128: 2}[count]
    return max(minimum, timed_count(1) if count == 1 else 0, int(os.getenv("EMBED_WARMUP", "0")))


def timed_count(count):
    return max({1: 40, 16: 12, 128: 3}[count], int(os.getenv("EMBED_RUNS", "0")))


def warm_short(sample, timed, minimum):
    # Visit every timed text before timing. BGE-M3 splits these short sentences
    # into different lengths. Even a rare length needs the full trial allowance.
    rows = [sample(turn) for turn in range(1, timed + 1)]
    by_length = defaultdict(list)
    for turn, row in enumerate(rows, 1):
        by_length[row["tokens"]].append(turn)
    for turns in by_length.values():
        rows.extend(sample(turns[i % len(turns)]) for i in range(max(0, minimum - len(turns))))
    return rows


def latency(rows):
    return median(r["seconds"] for r in rows) * 1000


def measure(args):
    results = {"warmup": {}, "full_gpu": {}, "warm_short_by_length": True}
    if args.engine == "ollama":
        results["placement"] = {}
        if not local_ollama(args.url):
            raise ValueError("OLLAMA_HOST must be a local loopback endpoint to measure GPU placement")
    for size in ("short", "long"):
        for count in (1, 16, 128):
            key = f"{size}/{count}"
            warmups, timed = warm_count(count), timed_count(count)
            print(f"{args.engine} {args.model} {key}, at least {warmups} warm-up then {timed} timed requests on one connection",
                  file=sys.stderr, flush=True)
            subprocess.run(["bash", "-c", 'source "$1" && cool', "embed", HERE / "common.sh"], check=True)
            with connection(args.url) as request:
                def sample(turn):
                    return embed(args, request, inputs(size, count, turn))

                warm = (warm_short(sample, timed, warmups) if key == "short/1"
                        else [sample(turn) for turn in range(-warmups, 0)])
                before = card(args, request)
                if args.engine == "ollama":
                    placement = [ollama_placement(args.url)]
                rows = [sample(turn) for turn in range(1, timed + 1)]
                after = card(args, request)
                results["full_gpu"][key] = before and after
                if args.engine == "ollama":
                    placement.append(ollama_placement(args.url))
                    results["placement"][key] = placement
                    if not same_card(placement):
                        print(f"  ollama {key}: runner placement unverified", file=sys.stderr)
                if not results["full_gpu"][key]:
                    print(f"  {args.engine} {key}: incomplete GPU residency", file=sys.stderr)
            results["warmup"][key] = warm
            results[key] = rows
            args.output.write_text(json.dumps(results, indent=2) + "\n")
            if count == 1:
                halves = len(rows) // 2
                blocks = [warm[-20:-10], warm[-10:], rows[:halves], rows[halves:]]
                print("  last two warm-up tens and timed halves (median ms): " +
                      " / ".join(f"{latency(block):.2f}" for block in blocks), file=sys.stderr, flush=True)


def profile_texts(turn):
    # 360 single-token words plus CLS and SEP, at the shape of the original profile.
    words = COLORS + ITEMS + PLACES
    return [" ".join(words[(turn + i + j) % len(words)] for j in range(360)) for i in range(16)]


def step_means(log, start, requests):
    totals = defaultdict(float)
    with log.open("rb") as stream:
        stream.seek(start)
        data = stream.read()
        # The client can finish reading the last byte just before the server logs that write.
        deadline = perf_counter() + 5
        while data.count(b"encoder http-write count=") < requests:
            if perf_counter() >= deadline:
                raise ValueError(f"missing HTTP write timings for {requests} requests in {log}")
            sleep(0.01)
            data += stream.read()
    for stage, us in re.findall(rb"^encoder (\S+) count=\d+ us=([\d.]+)$", data, re.M):
        totals[stage.decode()] += float(us)
    # A request can split into several passes. Include the time of every pass.
    return {stage: us / (1000 * requests) for stage, us in totals.items()}


def diagnose(args):
    cases = [("short/1", lambda turn: inputs("short", 1, turn))]
    if args.model == "mxbai-embed-large":
        cases.append(("362/16", profile_texts))
    results = {}
    for label, texts in cases:
        count = len(texts(0))
        with connection(args.url) as request:
            def samples(turns):
                start = args.step_log.stat().st_size if args.step_log else 0
                rows = [embed(args, request, texts(turn)) for turn in turns]
                if label == "362/16" and any(r["tokens"] != 5792 for r in rows):
                    raise ValueError(f"{args.model} expected 5,792 framed tokens per request")
                if args.step_log:
                    means = step_means(args.step_log, start, len(rows))
                    print("  mean ms/request  " + "  ".join(f"{stage} {ms:.3f}" for stage, ms in means.items()), flush=True)
                return rows

            warm = warm_count(count)
            print(f"{args.model} {label}, first request at this shape", flush=True)
            first = samples([-warm])
            print(f"  HTTP {latency(first):.2f} ms", flush=True)
            start = args.step_log.stat().st_size if args.step_log else 0
            runs = timed_count(1) if count == 1 else 6
            if count == 1:
                warm = 1 + len(warm_short(lambda t: embed(args, request, texts(t)), runs, warm))
            else:
                for turn in range(1 - warm, 0):
                    embed(args, request, texts(turn))
            if args.step_log:
                step_means(args.step_log, start, warm - 1)
            if not card(args, request):
                raise ValueError(f"{args.model} failed GPU warm-up")
            print(f"{args.model} {label}, {runs} timed requests after {warm} warm-up", flush=True)
            rows = samples(range(1, runs + 1))
            if not card(args, request):
                raise ValueError(f"{args.model} used a processor fallback")
        results[label + "-first"] = first
        results[label] = rows
        print(f"  median HTTP {latency(rows):.2f} ms", flush=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


def table(folder):
    lines = ["| Model | Text | Sentences | Tokens/request¹ | Scallama sent/s | Scallama tok/s | Ollama sent/s | Ollama tok/s |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    protocol = {}
    recorded = None
    for model in MODELS:
        a, b = (json.loads((folder / f"{engine}-{model}.json").read_text()) for engine in ("scallama", "ollama"))
        if ("warmup" in a) != ("warmup" in b) or (recorded is not None and recorded != ("warmup" in a)):
            raise ValueError("cannot mix measurements from different warm-up protocols")
        recorded = "warmup" in a
        for size in ("short", "long"):
            for count in (1, 16, 128):
                samples = [row[f"{size}/{count}"] for row in (a, b)]
                counts, other = ([x["tokens"] for x in rows] for rows in samples)
                if counts != other:
                    raise ValueError(f"{model} {size} x {count}: token counts differ: {counts}, {other}")
                if recorded:
                    warm = [r["warmup"][f"{size}/{count}"] for r in (a, b)]
                    if [x["tokens"] for x in warm[0]] != [x["tokens"] for x in warm[1]]:
                        raise ValueError("warm-up requests differ between engines")
                    lengths = {row["tokens"] for row in warm[0]}
                    per_length = (size == "short" and count == 1 and a.get("warm_short_by_length"))
                    if a.get("warm_short_by_length") != b.get("warm_short_by_length"):
                        raise ValueError("cannot mix measurements from different warm-up protocols")
                    pair = (len(warm[0]) // len(lengths) if per_length else len(warm[0]), len(counts))
                    if protocol.setdefault(count, pair) != pair:
                        raise ValueError("warm-up or timed counts differ between cells of the same size")
                key = f"{size}/{count}"
                cells = []
                for data, rows in zip((a, b), samples):
                    residency = data.get("full_gpu", {}).get(key)
                    if residency is False:
                        cells.extend(("incomplete GPU residency", "—"))
                    elif data is b and not same_card(data.get("placement", {}).get(key, [])):
                        cells.extend(("card unverified", "—"))
                    else:
                        mark = " (residency unverified)" if residency is None else ""
                        cells.extend(f"{v:.1f}{mark}" for v in
                                     (median(count / x["seconds"] for x in rows), median(x["tokens"] / x["seconds"] for x in rows)))
                values = " | ".join(cells)
                lines.append(f"| {model} | {size} | {count} | {median(counts):g} | {values} |")
    print("\n".join(lines))
    print("\n¹ Median framed tokens reported by each engine for the same requests.")
    if protocol:
        counts = ", ".join(f"{w}/{t} at {n} sentence{'s' if n > 1 else ''}" for n, (w, t) in protocol.items())
        warm_note = "Short singleton warm-ups are per framed length. " if a.get("warm_short_by_length") else ""
        print(f"Both engines used one kept-open HTTP connection per cell. Warm-up/timed request counts were {counts}. {warm_note}"
              "Rates are medians through receipt of the complete body.")


def attention_table(folder, ways):
    """Price each default at the same real request shape as its forced alternatives."""
    print("| Model | Text | Sentences | " + " | ".join(f"{way} sent/s" for way in ways) + " | Fastest forced | Auto shortfall |")
    print("|---|---|---:|" + "---:|" * len(ways) + "---|---:|")
    for model in MODELS:
        data = {way: json.loads((folder / f"{way}-{model}.json").read_text()) for way in ways}
        for size in ("short", "long"):
            for count in (1, 16, 128):
                key = f"{size}/{count}"
                rates = {}
                for way, result in data.items():
                    if not result["full_gpu"][key]:
                        raise ValueError(f"{model} {way} {key}: incomplete GPU residency")
                    if [r["tokens"] for r in result[key]] != [r["tokens"] for r in data["auto"][key]]:
                        raise ValueError(f"{model} {way} {key}: different timed workload")
                    rates[way] = median(count / r["seconds"] for r in result[key])
                best = max((w for w in ways if w != "auto"), key=rates.get)
                gap = 100 * max(0, 1 - rates["auto"] / rates[best])
                figures = " | ".join(f"{r:.1f}" for r in rates.values())
                print(f"| {model} | {size} | {count} | {figures} | {best} | {gap:.1f}% |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("measure")
    run.add_argument("engine", choices=("scallama", "ollama"))
    run.add_argument("model", choices=MODELS)
    run.add_argument("url")
    run.add_argument("output", type=Path)
    diag = commands.add_parser("diagnose")
    diag.set_defaults(engine="scallama")
    diag.add_argument("model", choices=MODELS)
    diag.add_argument("url")
    diag.add_argument("output", type=Path)
    diag.add_argument("--step-log", type=Path)
    commands.add_parser("check-host").add_argument("url")
    commands.add_parser("table").add_argument("folder", type=Path)
    attention = commands.add_parser("attention")
    attention.add_argument("folder", type=Path)
    attention.add_argument("ways", nargs="+")
    args = parser.parse_args()
    if args.command == "check-host":
        if not local_ollama(args.url):
            parser.error("OLLAMA_HOST must be a local loopback endpoint")
    elif args.command == "measure":
        measure(args)
    elif args.command == "diagnose":
        diagnose(args)
    elif args.command == "attention":
        attention_table(args.folder, args.ways)
    else:
        table(args.folder)
