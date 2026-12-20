# ollama.py generate MODEL FILE [TOKENS] [PORT] : Ollama's generation speed after the
#   prompt in FILE, two runs, as it reports them (the comparison of the README)
# ollama.py expert MODEL FILE TOKENS PORT CONTEXT : matched raw prompt, fresh and second request
# ollama.py dense MODEL FILE TOKENS PORT CONTEXT [DIRECTORY] : also report load, prompt and wall time
# ollama.py together MODEL N [TOKENS] [PORT] : N requests at once, tokens a second in total
#
# For several requests Ollama needs parallel slots. A second instance does it without
# touching the service, on a store of links to the service's models (which is not the
# user's to write):
#   mkdir store && ln -s /var/lib/ollama/{blobs,manifests,manifests-v2} store/
#   OLLAMA_HOST=127.0.0.1:11435 OLLAMA_NUM_PARALLEL=8 OLLAMA_NOPRUNE=1 OLLAMA_MODELS=$PWD/store ollama serve
# and `OLLAMA_HOST=127.0.0.1:11435 ollama stop MODEL` and a kill when done. Stop Ollama's
# models before this engine is measured, and the other way round: both want the card.
#
# In a container that may use only a share of the host's processors (a rented one: `nproc`
# says 64 and /sys/fs/cgroup/cpu.max allows eight), Ollama starts a thread for every second
# processor it sees and is throttled to about half its speed (docs/performance.md, "Against
# Ollama on rented cards, and the processor quota that throttled it"). So `num_thread` is set to the share when Ollama's own number would be
# above it, and to NUM_THREAD when that is set; elsewhere Ollama's own number stands.
import json, os, sys, threading, time, urllib.request
what, model = sys.argv[1], sys.argv[2]
def thread_count():
    """The thread count to ask for, or None to leave it to Ollama."""
    if os.environ.get("NUM_THREAD"): return int(os.environ["NUM_THREAD"])
    share = None
    # The share is in one file where the host has the second version of control groups, in two where it has the first.
    for read in (lambda: open("/sys/fs/cgroup/cpu.max").read().split(),
                 lambda: [open(f"/sys/fs/cgroup/cpu/cpu.cfs_{name}_us").read() for name in ("quota", "period")]):
        try:
            quota, period = (int(x) for x in read())
            if quota > 0: share = quota // period
            break
        except (OSError, ValueError): pass  # no such file, or "max": no share there
    if share is None: return None
    return max(1, share) if share < (os.cpu_count() or 1) // 2 else None
def generate(port, prompt, tokens, context, *, raw=False, keep_alive=60):
    body = {"model": model, "prompt": prompt, "stream": False, "think": False, "keep_alive": keep_alive,
            "options": {"num_predict": tokens, "temperature": 0, "num_ctx": context}}
    if raw: body["raw"] = True
    if thread_count() is not None: body["options"]["num_thread"] = thread_count()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=1800))
if what in ("expert", "dense"):
    text = open(sys.argv[3]).read()
    tokens, port, context = int(sys.argv[4]), sys.argv[5], int(sys.argv[6])
    for label in ("fresh", "second"):
        start = time.monotonic()
        result = generate(port, text, tokens, context, raw=True, keep_alive=0 if label == "second" else "10m")
        elapsed = time.monotonic() - start
        count = result["eval_count"]
        if count != tokens:
            sys.exit(f"Ollama {label} ended after {count}/{tokens} tokens; choose a shorter common length")
        rate = count * 1e9 / result["eval_duration"]
        if what == "dense":
            if len(sys.argv) > 7:
                from pathlib import Path
                directory = Path(sys.argv[7])
                (directory / f"ollama-{label}.json").write_text(json.dumps(result, indent=2))
                if label == "fresh":
                    with urllib.request.urlopen(f"http://localhost:{port}/api/ps", timeout=30) as reply:
                        placement = json.load(reply)
                    (directory / "ollama-placement.json").write_text(json.dumps(placement, indent=2))
            print(f"Ollama {label:7} {count} tokens, {rate:.2f} tokens/s, "
                  f"prompt {result.get('prompt_eval_duration', 0) / 1e6:.0f} ms, "
                  f"load {result.get('load_duration', 0) / 1e6:.0f} ms, wall {elapsed:.2f} s")
        else:
            print(f"Ollama {label:7} {count} tokens, {rate:.1f} tokens/s")
elif what == "generate":
    text = open(sys.argv[3]).read()
    tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 400
    port = sys.argv[5] if len(sys.argv) > 5 else "11434"
    runs = [generate(port, text, tokens, 8192) for _ in range(2)]
    print("; ".join(f"{r['prompt_eval_count']} prompt tokens, {r['eval_count']} tokens, {r['eval_count'] / r['eval_duration'] * 1e9:.1f} tokens/s" for r in runs))
else:
    n = int(sys.argv[3])
    tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    port = sys.argv[5] if len(sys.argv) > 5 else "11435"
    def ask(i, most): return generate(port, f"Write a long essay about topic number {i}: rivers, engines, forests, stars.", most, 512).get("eval_count", 0)
    ask(99, 8)  # loads the model
    made = [0] * n
    def go(i): made[i] = ask(i, tokens)
    began = time.time()
    threads = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    [t.start() for t in threads]; [t.join() for t in threads]
    print(f"{model}, {n} together: {sum(made) / (time.time() - began):.1f} tokens/s total")
