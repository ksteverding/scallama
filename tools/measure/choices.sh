#!/usr/bin/env bash
# choices.sh MODEL OUT [--old FILE] [--only NAME[,NAME...]] [--estimate]
# Use built launchers and local models. Give each comparison its own OUT.
# A step is one cooled bench or one warmed server at both widths. Each setting
# gets auto, forced, forced, auto. With --old, the builds alternate at every step.
# With --starts each step is one fresh one-slot server.
# Repeat the same command to resume. A failed step leaves a log and no timing.
exec python3 -B -u - "$0" "$@" <<'PY'
import argparse, base64, concurrent.futures, fcntl, hashlib, http.client
import json, math, os, re, shutil, signal, statistics, subprocess, sys, tempfile, time
from contextlib import closing
from pathlib import Path

script = Path(sys.argv[1]).resolve()
here = script.parent
p = argparse.ArgumentParser(prog=script.name, description="Compare the engine with forced routes on one idle card.")
p.add_argument("model", help="decoder without an assistant (plain dense for forced comparisons)")
p.add_argument("out", type=Path, help="directory for steps, logs, caches and tables")
p.add_argument("--engine", type=Path, default=here.parent.parent / "bin/scallama")
p.add_argument("--old", type=Path, help="also time this previous build")
p.add_argument("--only", help="comma-separated names or NAME=value from --estimate")
p.add_argument("--estimate", action="store_true", help="show the work without starting any engine")
p.add_argument("--seconds-per-run", type=int, default=60, help="planning allowance per step including cooling (default 60)")
p.add_argument("--timeout", type=int, default=1800, help="seconds allowed to an engine (default 1800)")
p.add_argument("--context", type=int, default=2048)
p.add_argument("--tokens", type=int, default=200)
p.add_argument("--encoder", help="text encoder for embedding requests")
p.add_argument("--moe", help="model with 8-bit expert inputs")
p.add_argument("--split", help="dense decoder for a split between CPU and GPU")
p.add_argument("--layers", type=int, default=1, help="CPU layers for split trials")
p.add_argument("--draft", help="compatible draft for --split or the main model")
p.add_argument("--starts", type=int, help="repeat fresh one-slot servers instead of forcing routes")
p.add_argument("--assistant", help="target with a bundled assistant or prediction layer (comma-separated for --starts)")
p.add_argument("--assistant-slots", type=int, choices=[1, 4], default=1, help="use 4 with a multi-slot assistant")
p.add_argument("--vision", help="model with a bundled variable-resolution image encoder")
p.add_argument("--image", type=Path, help="local PNG or JPEG for --vision")
p.add_argument("--video", nargs=2, metavar=("MODEL", "FILE"), help="model and local video for video limits")
p.add_argument("--audio", nargs=2, metavar=("MODEL", "FILE"), help="model and local audio for sample limits")
p.add_argument("--projector", type=Path, help="also require this projector in place of the bundled one")
a = p.parse_args(sys.argv[2:])
if min(a.seconds_per_run, a.timeout, a.context, a.tokens, a.layers) <= 0:
    p.error("times, lengths and layer counts must be positive")
if bool(a.vision) != bool(a.image) or (a.projector and not a.vision):
    p.error("image trials need --vision MODEL and --image FILE")

# Keep prerequisites on both sides. Force one option or variable.
choices = []
def add(name, values, *, model=a.model, kind="bench", slots=4, cli=None, options=None, env=None):
    if model:
        choices.extend(dict(name=name, value=v, model=model, kind=kind, slots=slots, cli=cli,
                            options=options or {}, env=env or {}) for v in values.split())

add("POWER_LIMIT", "throttled free")
add("PRODUCTS", "rows tiles larger-tiles half-tiles float16", kind="prompt", options={"prefix-sharing": "off"})
for name, values in dict(ROW_WARPS=" ".join(map(str, range(1, 17))), ROW_TILES="1 2 3 4 5 6 7 8 9",
                         HALF_ROWS="0 1", FORESIGHT="0", KERNEL_CODE="ptx", SLOT_POOL="1", HEAP="4g", CACHE_DIR="off").items():
    add(name, values)
add("ROW_TILE_WARPS", "1 2 4 8", env={"ROW_TILES": "1"})
add("ATTENTION", "rows products kernel", options={"kv-cache": "native", "prefix-sharing": "off"})
add("PAGED_ATTENTION", "gather direct", kind="shared", options={"prefix-sharing": "on", "kv-cache": "q8"})
add("PAGED_PREPARE", "per-slot batched", kind="shared", options={"prefix-sharing": "on"})
add("Q8_ATTENTION", "positions key-heads", options={"kv-cache": "q8", "prefix-sharing": "off"})
add("KV_CACHE", "native q8", cli="kv-cache", kind="chat")
add("PREFIX_SHARING", "off on", cli="prefix-sharing", kind="shared")
add("FIRST_POSITIONS", "64 512", options={"prefix-sharing": "off"})
add("KV_GROWTH", "host", options={"prefix-sharing": "off", "tokens": str(max(a.tokens, 128))}, env={"FIRST_POSITIONS": "64", "SLOT_POOL": "1"})
# Force a full cache and a continuation before the measured answer ends.
page = {"context": "512", "tokens": str(max(768, a.tokens)), "prefix-sharing": "off", "at-context-end": "go-on"}
add("AT_CONTEXT_END", "forget page", cli="at-context-end", options=page)
# PAGE_ROWS needs multi-row prompts after evicting the first pages.
paging = {"context": "512", "prefix-sharing": "off", "at-context-end": "page", "assistant": "off"}
add("PAGE_HOST_MB", "1 128", kind="page", options=paging)
add("PAGE_ROWS", "8 16 32", kind="page", options=paging)
add("STABLE_BATCHING", "on", cli="stable-batching", options={"prefix-sharing": "off", "kv-cache": "native"})
add("EXACT", "on", cli="exact")
add("GPU", "0", cli="gpu")
add("BACKEND", "cuda cpu", cli="backend", options={"backend": "auto"})
add("VECTOR", "0 1", options={"backend": "cpu"})
add("VECTOR_TTL_MINUTES", "0", options={"backend": "cpu"})
add("AOT", "0", kind="chat")
# A refusal is a failed step, never a zero throughput.
for name, value in dict(POST_PERMITS=4, QUEUED_COMMANDS=8, PREPARATION_BYTES=67108864,
                        RESPONSE_BYTES=67108864, BODY_BYTES=1048576, HANDOVER_BYTES=524288,
                        WORK_SECONDS=600, QUEUE_SECONDS=600, STREAM_WRITE_SECONDS=30,
                        PROMPT_UNITS=65536, JSON_DEPTH=32).items():
    add("SERVE_" + name, str(value), kind="chat")
add("SERVE_PIXELS", "16000000", model=a.vision, kind="image")
if a.video:
    add("FFMPEG_TIMEOUT", "120", model=a.video[0], kind="video")
    add("SERVE_VIDEO_PARTS", "32", model=a.video[0], kind="video")
if a.audio:
    add("SERVE_SAMPLES", "1440000", model=a.audio[0], kind="audio")
add("CONTEXT", str(a.context), cli="context", kind="chat")
add("PARALLEL", "1 4", cli="parallel", kind="chat")
add("LOOKUP", "0 1", kind="chat", options={"assistant": "off"})
add("STABLE_HISTORY", "off on", cli="stable-history", kind="history")
add("PARKED_MB", "0 256", kind="history")
add("PARKED_RETURNS", "1 10", kind="history", env={"PARKED_MB": "256"})
add("EXPERT_CACHE_MIB", "0 256", model=a.moe)
# Forced upload needs room for at least one token of experts.
add("EXPERTS", "cpu upload float q8 q8-32", model=a.moe, env={"EXPERT_CACHE_MIB": "256"})
add("IMAGE_TOKENS", "256 512", cli="image-tokens", model=a.vision, kind="image")
if a.projector:
    add("PROJECTOR", "file", cli="projector", model=a.vision, kind="image")
add("ENCODER_ATTENTION", "portable grouped grouped-1 grouped-2 grouped-4 grouped-8",
    kind="embed", model=a.encoder, options={"context": "512"})
add("ENCODER_PLAN", "calibrated passes", kind="embed", model=a.encoder, options={"context": "512"})
prefix = {"DENSE_CPU_LAYERS": str(a.layers)}
add("DENSE_CPU_LAYERS", f"0 {a.layers}", model=a.split)
add("DENSE_LAYOUT", "float32 q8 prepared", model=a.split, env=prefix)
add("DENSE_BATCH", "cpu stream", model=a.split, env=prefix)
add("DENSE_OVERLAP", "0 1", model=a.split, env=prefix)
if a.draft:
    shared = dict(model=a.split or a.model, kind="chat", slots=1, env=prefix if a.split else {})
    add("DRAFT", "on", cli="draft", **shared)
    add("DRAFT_LENGTH", "1 2 5", cli="draft-length", options={"draft": a.draft}, **shared)
    add("DRAFT_MIN_CONFIDENCE", "0 0.7", cli="draft-min-confidence", options={"draft": a.draft}, **shared)
    if a.split:
        add("DENSE_DRAFT_REMEASURE", "1", options={"draft": a.draft}, **shared)
        add("DENSE_DRAFT_DEVICE", "cpu cuda", options={"draft": a.draft}, **shared)
assistant = dict(model=a.assistant, kind="chat", slots=a.assistant_slots)
add("ASSISTANT", "off auto", cli="assistant", **assistant)
add("ASSISTANT_LENGTH", "1 2 5", cli="draft-length", options={"assistant": "auto"}, **assistant)
add("ASSISTANT_CONFIDENCE", "0 0.7", cli="draft-min-confidence", options={"assistant": "auto"}, **assistant)

def names(c):
    return c["name"], c["name"] + "=" + c["value"]

if a.starts is not None:
    if a.starts < 2 or a.only or a.assistant_slots != 1:
        p.error("--starts needs at least two starts, one slot and no --only")
    choices.clear()
    models = [a.model] + (a.assistant.split(",") if a.assistant else [])
    if not all(models) or len(set(models)) != len(models):
        p.error("use distinct models for --starts")
    for model in models:
        add("START", "off" if model == a.model else "auto", model=model, kind="start", slots=1)
elif a.only:
    selected = set(a.only.split(","))
    missing = selected.difference(name for c in choices for name in names(c))
    if missing:
        p.error(f"unknown choice or missing model for {sorted(missing)} (see --estimate)")
    choices = [c for c in choices if selected.intersection(names(c))]
else:
    defaults = {"POWER_LIMIT", "ATTENTION", "PAGED_ATTENTION", "KV_CACHE", "PREFIX_SHARING", "LOOKUP=1",
                "DENSE_LAYOUT", "DENSE_BATCH", "DENSE_OVERLAP=1", "DENSE_DRAFT_DEVICE", "DRAFT", "ASSISTANT"}
    choices = [c for c in choices if defaults.intersection(names(c))]

builds = {"old": a.old} if a.old else {}
builds["new"] = a.engine
if a.starts:
    steps = [(c, False, build) for _ in range(a.starts) for c in choices for build in builds]
else:
    steps = [(c, forced, build) for c in choices for forced in (False, True, True, False) for build in builds]
out = a.out.resolve()
def estimate(left):
    seconds = left * a.seconds_per_run
    print(f"Estimate {seconds} s ({seconds / 60:.1f} min) for {left} runs at {a.seconds_per_run} s each"
          f" ({len(steps) // len(builds)} processes per build).")

if a.estimate:
    estimate(len(steps))
    for c in choices:
        print(names(c)[1], c["model"], c["kind"], c["slots"], "slots")
    sys.exit()

out.mkdir(parents=True, exist_ok=True)
lock = (out / ".lock").open("a")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit("Another comparison is using this directory.")

def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data)
    tmp.replace(path)

def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def identify(file):
    launcher = file.resolve(strict=True)
    root = launcher.parent.parent
    files = [launcher]
    if launcher.name == "scallama" and launcher.parent.name == "bin":
        cp = root / "target/classpath"
        if (root / "build.sbt").exists() or cp.is_file():
            if not cp.is_file():
                sys.exit(f"Build {launcher} before timing it.")
            files += [cp] + [Path(s) for s in cp.read_text().strip().split(":") if s.endswith(".jar")]
        else:
            files += sorted((root / "lib").glob("*.jar"))
    return [str(launcher), *map(digest, files)]

def device(fields):
    gpu = (os.getenv("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
    return subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=" + fields,
                                    "--format=csv,noheader"], text=True, timeout=15).strip()

card = device("uuid")
media = {name: Path(files[1]) for name, files in (("audio", a.audio), ("video", a.video)) if files}
if a.image:
    media["image"] = a.image
encoded = {name: base64.b64encode(file.read_bytes()).decode() for name, file in media.items()}
local = [Path(c["model"]) for c in choices]
local.extend(Path(path) for path in (a.draft, a.projector) if path)
plan = dict(device=device("name,uuid,memory.total,driver_version,enforced.power.limit"), cores=sorted(os.sched_getaffinity(0)), choices=choices, starts=a.starts, script=digest(script),
            builds={b: identify(f) for b, f in builds.items()}, context=a.context, tokens=a.tokens,
            media={name: digest(file) for name, file in media.items()}, projector=str(a.projector) if a.projector else None,
            files={str(f.resolve()): [f.stat().st_size, f.stat().st_mtime_ns] for f in set(local) if f.is_file()},
            draft=a.draft, cool_to=os.getenv("COOL_TO", "60"))
manifest = out / "plan.json"
if manifest.exists():
    if json.loads(manifest.read_text()) != plan:
        sys.exit("This directory belongs to another comparison. Use the original command, card and builds or another OUT.")
else:
    if any(path.name not in (".lock", "plan.tmp") for path in out.iterdir()):
        sys.exit("Choose an empty directory for a new comparison.")
    write(manifest, json.dumps(plan, indent=2))

# rates.awk checks the token count and keeps the median at each width.
def bench(proc, log, tokens, c):
    if proc.wait(timeout=a.timeout):
        raise ValueError("bench failed")
    row = subprocess.check_output(["awk", "-v", "mode=bench", "-v", "widths=1,4", "-v", "model=choices",
                                   "-v", f"tokens={tokens}", "-f", here / "rates.awk", log], text=True).split("\t")
    return dict(weights=int(row[6]), rates=[float(row[1]), float(row[5])], taken=taken(c, log.read_text(errors="replace"), {}, {}))

# A one-slot draft still sees four clients, with three in the queue.
def serve(proc, log, c):
    deadline = time.monotonic() + a.timeout
    def left():
        seconds = deadline - time.monotonic()
        if seconds <= 0 or proc.poll() is not None:
            raise ValueError("server timed out or stopped")
        return seconds

    while not (address := re.search(r"^serving .* at http://[^ ]+:(\d+)/v1$", log.read_text(errors="replace"), re.M)):
        time.sleep(min(left(), 0.2))

    def request(path, body=None):
        with closing(http.client.HTTPConnection("localhost", int(address[1]), timeout=left())) as client:
            client.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body),
                           {"Content-Type": "application/json"})
            response = client.getresponse()
            data = json.load(response)
            if response.status != 200:
                raise ValueError(f"{path} failed: {data}")
            return data

    kind = c["kind"]
    embedding = kind == "embed"
    if embedding:
        sys.path.insert(0, str(here))
        from embed_bench import inputs, warm_short
    size = "long" if c["name"] == "ENCODER_ATTENTION" else "short"
    history = kind == "history"
    prompt = kind in ("page", "prompt")
    conversations = {}
    def ask(index):
        if embedding:
            batch = request("/api/embed", dict(model=c["model"], input=inputs(size, 1, index), truncate=False))
            if len(batch["embeddings"]) != 1:
                raise ValueError("incomplete embedding")
            return [batch["prompt_eval_count"], 0]
        messages = conversations.setdefault(index, [])
        if kind == "shared":
            messages.append(dict(role="system", content="Consider the river, bridge and forest. " * 48))
        text = f"Topic {index}. Write a long essay about bridges over rivers, rivers through forests and bridges in forests."
        if prompt:
            text = (f"Report {n}/{index}. " + "The valley road crosses the river by the stone bridge. " * 72
                    + "What crosses the river?")
        if kind in encoded:
            key = "image_url" if kind == "image" else "input_" + kind
            text = [{"type": key, key: {"data": encoded[kind]}},
                    dict(type="text", text=f"Study {index}. Describe this {kind} in detail.")]
        messages.append(dict(role="user", content="Continue." if history and messages else text))
        answer = request("/v1/chat/completions", dict(model=c["model"], messages=messages, temperature=0,
                                                       max_tokens=1 if prompt else min(a.tokens, 40) if history else a.tokens))
        if kind == "start":
            if answer["usage"]["completion_tokens"] != a.tokens:
                raise ValueError("incomplete generation during first-start comparison")
            return answer
        if history:
            messages.append(dict(role="assistant", content=answer["choices"][0]["message"]["content"]))
        usage = answer["usage"]
        if prompt and (usage["prompt_tokens"] <= minimum or usage["completion_tokens"] != 1):
            raise ValueError("expected a long prompt and one answer token")
        return [usage["prompt_tokens"], usage["completion_tokens"]]

    if kind == "start":
        ask(-1)
        before = request("/stats")["tokens"]
        replies = [ask(i) for i in range(5)]
        stats = request("/stats")
        mode = stats["assistant_mode"]
        tokens = stats["tokens"]
        drafted = int(tokens["drafted"] - before["drafted"])
        if not stats["backend"].startswith("cuda:") or stats["slots"]["configured"] != 1:
            raise ValueError("expected one CUDA slot")
        if c["value"] == "auto":
            if mode not in ("gemma4-assistant", "qwen4-nextn", "qwen35-nextn") or drafted <= 0:
                raise ValueError("no assistant proposals after warm-up")
        elif mode != "none":
            raise ValueError("unexpected assistant")
        answers = json.dumps([r["choices"] for r in replies], sort_keys=True)
        return dict(rates=[r["timings"]["tokens_per_second"] for r in replies], mode=mode,
                    accepted=int(tokens["drafts_accepted"] - before["drafts_accepted"]), drafted=drafted,
                    output=hashlib.sha256(answers.encode()).hexdigest(), stats=stats, taken=True)

    minimum = int(c["options"]["context"]) + 32 if kind == "page" else 256
    rates, tokens, observed = [], [], True
    if embedding and size == "short":
        warm_short(lambda turn: dict(tokens=ask(turn - 1)[0]), 5 * 4, 256)
    with concurrent.futures.ThreadPoolExecutor(4) as clients:
        for n in (1, 4):
            groups = 1 + 4 // n if history else 1
            samples = []
            conversations.clear()
            for trial in range(-1, 5):
                started = time.monotonic()
                work = []
                for group in range(groups):
                    base = (group if history else trial) * n
                    work.extend(clients.map(ask, range(base, base + n)))
                elapsed = time.monotonic() - started
                tokens.extend(work)
                counts = [p if prompt or embedding else answer for p, answer in work]
                if min(counts) <= 0:
                    raise ValueError("incomplete request")
                if trial < 0:
                    before = request("/stats") if c["name"] in ("LOOKUP", "PAGED_ATTENTION") else {}
                else:
                    samples.append(sum(counts) / elapsed)
                    with log.open("a") as report:
                        print(f"{n} clients, {counts} tokens in {elapsed} s", file=report)
            rates.append(statistics.median(samples))
            stats = request("/stats")
            if not stats["backend"].startswith("cuda:") or (embedding and stats["encoder_cpu_fallback_texts"]):
                raise ValueError("server left the card")
            observed = observed and taken(c, log.read_text(errors="replace"), stats, before)
    return dict(rates=rates, stats=stats, tokens=tokens, taken=observed)

# Check the chosen route, never a trial table or the command we sent.
def taken(c, text, stats, before):
    name, value = c["name"], c["value"]
    slots = stats.get("slots", {})
    if name == "POWER_LIMIT":
        state = "throttled" if value == "throttled" else "not throttled"
        # --old can print the earlier wording.
        return (f"power limit: assuming {state} under load (as asked for)" in text or
                f"power limit: the card is taken as {state} by its limit at work (as asked for)" in text)
    if name == "ATTENTION":
        way = dict(rows="row by row", products="batched products", kernel="one kernel")[value]
        routes = re.findall(r"^attention, .*: (.*)$", text, re.M)
        return set(routes) == {way + " (forced)"}
    if name == "PAGED_ATTENTION":
        pages = slots.get("paged_attention", {})
        prior = before.get("slots", {}).get("paged_attention", {})
        if not slots.get("prefix_sharing") or slots.get("cache_type") != "q8" or "direct_rows" not in prior:
            return False
        direct = pages.get("direct_rows", -1) - prior["direct_rows"]
        # Q8 prompts can gather even when decode reads directly.
        return direct > 0 if value == "direct" else direct == 0 and pages.get("gathered_rows", -1) > prior.get("gathered_rows", math.inf)
    if name == "LOOKUP":
        return value == "1" and stats.get("tokens", {}).get("lookup_drafted", 0) > before.get("tokens", {}).get("lookup_drafted", math.inf)
    if name == "PREFIX_SHARING":
        return slots.get("prefix_sharing_mode") == value and slots.get("prefix_sharing") == (value == "on")
    if name == "KV_CACHE":
        return slots.get("cache_type") == ("fp16" if value == "native" else "q8")
    if name.startswith("SERVE_"):
        field = name[6:].title().replace("_", "")
        return bool(re.search(rf"^Serving limits .*?\b{field[0].lower() + field[1:]}={value}\b", text, re.M))
    if name in ("DRAFT", "ASSISTANT"):
        modes = {"on": ("standalone",), "off": ("none",), "auto": ("gemma4-assistant", "qwen4-nextn", "qwen35-nextn")}
        return stats.get("assistant_mode") in modes[value]
    if name in ("PARALLEL", "CONTEXT"):
        return slots.get("configured" if name == "PARALLEL" else "context_positions") == int(value)
    pattern = {
        "DENSE_LAYOUT": rf"layers on the processor, {value} \(",
        "DENSE_BATCH": "batch streaming forced" if value == "stream" else "processor batches (forced|only)",
        "DENSE_DRAFT_DEVICE": rf"Draft on {value.upper()} \(forced\)",
        "DENSE_CPU_LAYERS": rf"^Dense split uses .*, {value} of \d+ layers on the processor,",
        "DENSE_OVERLAP": "prefetch layers " if value == "1" else None,
        "EXACT": "^products: fixed float32 row reductions$",
        "BACKEND": rf"^.+ on {value}(:.+)?\nModel weights:",
    }.get(name)
    return bool(pattern and re.search(pattern, text, re.M))

def measure(c, forced, build, log):
    options = dict(backend="cuda", model=c["model"], context=str(a.context), parallel=str(c["slots"]))
    cli = c["cli"]
    options.pop(cli, None)
    options.update(c["options"])
    settings = c["env"].copy()
    if forced and cli:
        options[cli] = {"draft": a.draft, "projector": a.projector, "exact": None, "stable-batching": None}.get(cli, c["value"])
    elif forced:
        settings[c["name"]] = "" if c["name"] == "CACHE_DIR" else c["value"]
    timing = c["kind"] == "bench"
    if a.starts:
        options["assistant"] = c["value"]
    if timing:
        options.setdefault("tokens", str(a.tokens))
        options.update(requests="1,4", runs="5")
    else:
        options["port"] = "0"
    command = [builds[build].resolve(), "bench" if timing else "serve"]
    for name, value in options.items():
        command.append("--" + name)
        if value is not None:
            command.append(value)

    # Seed each forced setting from the automatic run of the same build.
    # Only the compiler cache stays shared. Never copy decisions back.
    base = out / "cache" / build
    auto = base / (c["name"] + "=auto-choice")
    cache = base / names(c)[1] if forced else auto
    if a.starts:
        # A killed server can leave valid records. Even a retry needs an empty cache.
        base.mkdir(parents=True, exist_ok=True)
        cache = Path(tempfile.mkdtemp(dir=base, prefix="start-"))
    if forced and not cache.exists():
        copy = cache.with_name(cache.name + ".copy")
        if copy.exists():
            shutil.rmtree(copy)
        shutil.copytree(auto, copy, symlinks=True)
        copy.rename(cache)
    cache.mkdir(parents=True, exist_ok=True)
    (base / "kernels").mkdir(exist_ok=True)
    if not (cache / "kernels").exists():
        (cache / "kernels").symlink_to(base / "kernels")
    env = {k: v for k, v in os.environ.items() if not k.startswith("SCALLAMA_")}
    env.update(CUDA_VISIBLE_DEVICES=card, SCALLAMA_CACHE_DIR=str(cache))
    if c["name"] != "AOT":
        settings["AOT"] = "0"
    env.update({"SCALLAMA_" + k: v for k, v in settings.items()})
    subprocess.run(["bash", "-c", '. "$1" && cool "$2"', "choices", here / "common.sh", card],
                   check=True, timeout=630)
    busy = subprocess.check_output(["nvidia-smi", "-i", card, "--query-compute-apps=pid",
                                    "--format=csv,noheader,nounits"], text=True, timeout=15)
    if busy.strip():
        raise ValueError("another compute process is using this card")
    log.unlink(missing_ok=True)
    with log.open("a") as report:
        began = time.monotonic()
        proc = subprocess.Popen(command, env=env, stdout=report, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            result = bench(proc, log, options["tokens"], c) if timing else serve(proc, log, c)
            if a.starts:
                # Only records containing choices, never raw times or power readings.
                plans = sorted(line for path in (cache / "measured").glob("*") if not path.suffix
                               for line in path.read_text().splitlines()
                               if not line.startswith("product ") or line.partition("\t")[0].endswith(", at work")
                               if line.startswith(("row warps ", "expert batches ", "attention-", "deal ", "product ",
                                                   "float16 tiles from,", "float16 rows from,", "bfloat16 rows from,")))
                result.update(cache=cache.name, plans=hashlib.sha256(str(plans).encode()).hexdigest() if plans else None)
            result["work_seconds"] = time.monotonic() - began
            result["taken"] = not forced or result["taken"]
            return result
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()

def tables(records):
    if a.starts:
        rows = ["build\tmodel\tmode\tstarts\tmedian_tok_s\tspread_pct\tdistinct_plans\tdistinct_outputs\tstart_medians\taccepted/drafted"]
        for (build, model, mode), runs in records.items():
            rates = [statistics.median(r["rates"]) for r in runs]
            spread = 100 * (1 - min(rates) / max(rates))
            plans = len({r["plans"] for r in runs}) if all(r["plans"] for r in runs) else "unknown"
            outputs = len({r["output"] for r in runs})
            samples = ",".join(f"{v:.2f}" for v in rates)
            drafts = ",".join(f"{r['accepted']}/{r['drafted']}" for r in runs)
            rows.append(f"{build}\t{model}\t{mode}\t{len(runs)}\t{statistics.median(rates):.2f}\t{spread:.2f}\t{plans}\t{outputs}\t{samples}\t{drafts}")
        summary = "\n".join(rows) + "\n"
        write(out / "summary.tsv", summary)
        return summary
    elapsed = ["build\tchoice\tvalue\tauto_seconds\tforced_seconds\tshortfall_pct\n"]
    rows = ["build\tchoice\tvalue\trequests\tauto\tforced\tshortfall_pct\n"]
    best, workloads = {}, {}
    for (build, name, value), runs in records.items():
        if len(runs) != 4:
            continue
        label = f"{build}\t{name}\t{value}\t"
        reason = ""
        if not all(run["taken"] for run in runs):
            reason = "not taken"
        elif any(run.get("tokens") != runs[0].get("tokens") for run in runs) or (
                workloads.setdefault((build, name), runs[0].get("tokens")) != runs[0].get("tokens")):
            reason = "unequal tokens"
        if reason:
            elapsed.append(label + f"\t\t{reason}\n")
            rows.extend(label + f"{n}\t\t\t{reason}\n" for n in (1, 4))
            continue
        own, other = runs[::3], runs[1:3]
        auto, forced = (statistics.mean(r["work_seconds"] for r in side) for side in (own, other))
        elapsed.append(label + f"{auto:.3f}\t{forced:.3f}\t{max(0, 100 * (auto - forced) / auto):.2f}\n")
        for i, n in enumerate((1, 4)):
            auto, forced = (statistics.mean(r["rates"][i] for r in side) for side in (own, other))
            row = label + f"{n}\t{auto:.2f}\t{forced:.2f}\t{max(0, 100 * (forced - auto) / forced):.2f}\n"
            rows.append(row)
            group = build, name, n
            if group not in best or forced > best[group][0]:
                best[group] = (forced, row)
    write(out / "elapsed.tsv", "".join(elapsed))
    write(out / "results.tsv", "".join(rows))
    summary = rows[0] + "".join(row for rate, row in best.values())
    write(out / "best.tsv", summary)
    return summary

signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
checkpoints = [out / f"{i:04d}.json" for i in range(len(steps))]
estimate(sum(not path.exists() for path in checkpoints))
print("Card", plan["device"], "   Directory", out)
records, weights = {}, {}
failed = set()
for i, (choice, forced, build) in enumerate(steps):
    saved = checkpoints[i]
    log = saved.with_suffix(".log")
    step = dict(build=build, choice=names(choice)[1], forced=forced)
    if a.starts:
        step["choice"] = choice["model"]
    fresh = not saved.exists()
    if fresh:
        if (build, choice["model"]) in failed:
            continue
        print(f"{i+1}/{len(steps)}", build, step["choice"], "forced" if forced else "auto", log)
        try:
            result = measure(choice, forced, build, log)
        except (ValueError, OSError, KeyError, subprocess.SubprocessError, http.client.HTTPException) as error:
            message = f"Step {i+1} failed: {error}. See {log}. Repeat the command to retry."
            if not a.starts:
                sys.exit(message)
            # A model that does not fit should not cost the other models their runs.
            print(message, file=sys.stderr)
            failed.add((build, choice["model"]))
            continue
        result.update(step)
    else:
        result = json.loads(saved.read_text())
    rates = result["rates"]
    if any(result[k] != v for k, v in step.items()) or len(rates) != (5 if a.starts else 2) or any(not math.isfinite(r) or r <= 0 for r in rates):
        sys.exit(f"Invalid result at {saved}")
    if "weights" in result and weights.setdefault(choice["model"], result["weights"]) != result["weights"]:
        sys.exit(f"Different model weights in {log}")
    key = (choice["model"], result["mode"]) if a.starts else (choice["name"], choice["value"])
    records.setdefault((build, *key), []).append(result)
    if fresh:
        write(saved, json.dumps(result))
        tables(records)
print(tables(records), end="")
if failed:
    sys.exit("Incomplete first starts. Repeat the command to retry failed loads and requests.")
PY
