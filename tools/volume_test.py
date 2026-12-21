#!/usr/bin/env python3
"""Volume test for the scallama server.

Starts `bin/scallama serve` for a model, drives it with a mix of request kinds from many
concurrent clients for a fixed time, checks every response, samples memory, and writes a report.

A second OpenAI-compatible endpoint (the "helper") supplies varied prompts and judges a sample
of answers for coherence, so the test content is not hand-written. Without a helper, a small
built-in prompt list is used and nothing is judged.

    tools/volume_test.py --model qwen3:0.6b --parallel 8 --clients 12 --minutes 10 \
        --helper http://host:8000/v1 --report target/volume/qwen3-0.6b.md
"""
import argparse, json, os, random, socket, statistics, subprocess, sys, threading, time, urllib.error, urllib.request
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FALLBACK = ["Explain how a bicycle stays upright.", "Write a haiku about autumn.", "What causes tides?", "Summarise the plot of Hamlet in three sentences.",
            "Give me a recipe for pancakes.", "Why is the sky blue?", "Translate 'good morning' into five languages.", "What is a hash table?"]
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "calculate", "description": "Evaluate an arithmetic expression.",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
]
LEAKS = ["<|im_end|>", "<|im_start|>", "<|eot_id|>", "<turn|>", "<|turn>", "<think>", "</think>", "<|channel>", "<channel|>", "�"]


def post(base, body, timeout=600):
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def post_stream(base, body, timeout=600):
    """Posts a streaming request; returns status, the whole body, and the seconds until the first
    event that carries generated text or reasoning (None if there was none)."""
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0, first, lines = time.time(), None, []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8")
                lines.append(line)
                if first is None and ('"content":"' in line and '"content":""' not in line or '"reasoning_content":"' in line or '"tool_calls"' in line):
                    first = time.time() - t0
            return r.status, "".join(lines), first
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace"), None


class Helper:
    """The assisting endpoint: writes prompts and judges answers."""

    def __init__(self, base):
        self.base = base
        self.model = json.load(urllib.request.urlopen(base + "/models", timeout=20))["data"][0]["id"] if base else None

    def ask(self, prompt, max_tokens=4000):
        status, text = post(self.base, {"model": self.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0.8})
        if status != 200:
            raise RuntimeError(f"helper returned {status}: {text[:200]}")
        return json.loads(text)["choices"][0]["message"]["content"] or ""

    def json_list(self, prompt):
        text = self.ask(prompt + " Reply with a JSON array of strings and nothing else.")
        return [s for s in json.loads(text[text.index("["): text.rindex("]") + 1]) if isinstance(s, str) and s.strip()]

    def corpus(self, path):
        if os.path.exists(path):
            return json.load(open(path))
        if not self.base:
            return {"prompts": FALLBACK, "followups": ["Can you say more?", "Give an example."], "documents": [" ".join(FALLBACK) * 20]}
        topics = ["science and nature", "programming and computing", "history and geography", "cooking, health and everyday life",
                  "creative writing requests", "maths and logic puzzles", "questions in German, French, Spanish, Japanese and Chinese (in those languages)"]
        prompts = []
        for topic in topics:
            for attempt in range(2):
                try:
                    prompts += self.json_list(f"Write 25 varied things a user might ask an AI assistant about {topic}. Mix lengths from five words to three sentences.")
                    break
                except Exception as e:
                    print(f"corpus: {topic}: {e}", file=sys.stderr)
        followups = self.json_list("Write 20 generic follow-up messages a user might send after any assistant answer, like asking for an example or a shorter version.")
        documents = [self.ask(f"Write a detailed, factual article of about 1200 words about {t}.", 6000) for t in ["the history of the printing press", "how vaccines are developed", "the geology of volcanoes"]]
        corpus = {"prompts": prompts or FALLBACK, "followups": followups, "documents": [d for d in documents if len(d) > 2000]}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(corpus, open(path, "w"), ensure_ascii=False)
        return corpus

    def coherent(self, question, answer):
        verdict = self.ask("An AI assistant was asked:\n\n" + question[:1500] + "\n\nIt answered:\n\n" + answer[:2500] +
                           "\n\nIs the answer coherent, readable text that addresses the request (it may be cut off at the end, and need not be correct)? "
                           "Reply with exactly YES or NO, then one short sentence of explanation.", 2000)
        verdict = verdict.strip()
        if not verdict[:3].upper().startswith(("YES", "NO")):
            raise RuntimeError("no verdict")  # the helper ran out of tokens while reasoning
        return verdict.upper().startswith("YES"), verdict[:200]


class Run:
    def __init__(self, base, corpus, think_ok):
        self.base, self.corpus, self.think_ok = base, corpus, think_ok
        self.lock = threading.Lock()
        self.counts, self.failures, self.latency = Counter(), [], defaultdict(list)
        self.tokens = 0
        self.notes = Counter()
        self.first_token = []  # seconds from sending a streamed request to its first text
        self.cached = []  # share of the prompt found in a cache, for later turns of conversations
        self.samples = []

    def fail(self, kind, why, detail=""):
        with self.lock:
            self.counts[kind + ":failed"] += 1
            if len(self.failures) < 60:
                self.failures.append((kind, why, str(detail)[:400]))

    def ok(self, kind, seconds, tokens=0, sample=None):
        with self.lock:
            self.counts[kind + ":ok"] += 1
            self.latency[kind].append(seconds)
            self.tokens += tokens
            if sample and len(self.samples) < 400:
                self.samples.append(sample)

    # --- checks -------------------------------------------------------------------------
    def check(self, kind, status, text, body, question, t0, expect_tools=False):
        """Validates a plain (non-streamed) answer; returns the message or None."""
        if status != 200:
            return self.fail(kind, f"HTTP {status}", text)
        try:
            data = json.loads(text)
            choice, usage = data["choices"][0], data["usage"]
            message, finish = choice["message"], choice["finish_reason"]
        except Exception as e:
            return self.fail(kind, f"malformed response: {e}", text)
        content, calls = message.get("content") or "", message.get("tool_calls") or []
        problems = []
        if finish not in ("stop", "length", "tool_calls"): problems.append(f"finish_reason {finish}")
        if (finish == "tool_calls") != bool(calls): problems.append("finish_reason and tool_calls disagree")
        if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]: problems.append("usage does not add up")
        if usage["completion_tokens"] > body.get("max_tokens", 10**9): problems.append("more tokens than max_tokens")
        if finish == "length" and usage["completion_tokens"] < body.get("max_tokens", 0) and usage["prompt_tokens"] + usage["completion_tokens"] < 4000:
            problems.append("finish length before the limit")
        if any(leak in content for leak in LEAKS): problems.append("marker or broken character in content")
        if not content and not calls and not message.get("reasoning_content") and usage["completion_tokens"] > 3: problems.append("tokens generated but nothing returned")
        for stop in body.get("stop", []):
            if stop in content: problems.append("stop string in content")
        for call in calls:
            try:
                args = json.loads(call["function"]["arguments"])
                if call["function"]["name"] not in [t["function"]["name"] for t in TOOLS] or not isinstance(args, dict): problems.append("call to an unknown tool")
            except Exception:
                problems.append("tool arguments are not JSON")
        if problems:
            return self.fail(kind, "; ".join(problems), text)
        if not calls and not content and finish == "stop": self.notes[kind + ": empty answer"] += 1
        self.ok(kind, time.time() - t0, usage["completion_tokens"], (kind, question, content) if content and finish == "stop" else None)
        return data

    # --- scenarios ----------------------------------------------------------------------
    def prompt(self): return random.choice(self.corpus["prompts"])

    def chat(self):
        q = self.prompt()
        body = {"messages": [{"role": "user", "content": q}], "max_tokens": random.choice([40, 120, 300]), "temperature": random.choice([0, 0.7])}
        if self.think_ok and random.random() < 0.2: body["think"] = True; body["max_tokens"] = 400
        if random.random() < 0.2: body["messages"].insert(0, {"role": "system", "content": "You are a concise assistant."})
        t0 = time.time(); self.check("chat", *post(self.base, body), body, q, t0)

    def conversation(self):
        messages, cached = [], []
        for turn in range(random.choice([2, 3, 4])):
            q = self.prompt() if turn == 0 else random.choice(self.corpus["followups"])
            messages.append({"role": "user", "content": q})
            body = {"messages": messages, "max_tokens": 150, "temperature": 0}
            t0 = time.time(); data = self.check("conversation", *post(self.base, body), body, q, t0)
            if not data: return
            messages.append({"role": "assistant", "content": data["choices"][0]["message"].get("content") or ""})
            if turn > 0: cached.append(data["usage"]["prompt_tokens_details"]["cached_tokens"] / data["usage"]["prompt_tokens"])
        with self.lock:
            self.cached += cached

    def stream(self):
        q = self.prompt()
        body = {"messages": [{"role": "user", "content": q}], "max_tokens": 200, "temperature": 0.7, "stream": True, "stream_options": {"include_usage": True}}
        t0 = time.time(); status, text, first = post_stream(self.base, body)
        if status != 200: return self.fail("stream", f"HTTP {status}", text)
        if first is not None:
            with self.lock: self.first_token.append(first)
        events = [e[6:] for e in text.split("\n\n") if e.startswith("data: ")]
        try:
            parsed = [json.loads(e) for e in events[:-1]]
            content = "".join(c["delta"].get("content") or "" for p in parsed for c in p["choices"] if "delta" in c)
            finishes = [c["finish_reason"] for p in parsed for c in p["choices"] if c.get("finish_reason")]
            usage = [p["usage"] for p in parsed if "usage" in p]
        except Exception as e:
            return self.fail("stream", f"malformed event: {e}", text[-400:])
        problems = []
        if not events or events[-1] != "[DONE]": problems.append("no [DONE]")
        if len(finishes) != 1: problems.append(f"{len(finishes)} finish reasons")
        if len(usage) != 1: problems.append("no usage chunk")
        if any(leak in content for leak in LEAKS): problems.append("marker or broken character in content")
        if problems: return self.fail("stream", "; ".join(problems), text[-400:])
        self.ok("stream", time.time() - t0, usage[0]["completion_tokens"], ("stream", q, content) if finishes == ["stop"] and content else None)

    def tools(self):
        q = random.choice(["What is the weather in %s right now?" % random.choice(["Oslo", "Lima", "Kyoto", "Nairobi", "São Paulo"]),
                           "Use the calculator: what is %d * %d?" % (random.randint(12, 99), random.randint(12, 99)), self.prompt()])
        messages = [{"role": "user", "content": q}]
        body = {"messages": messages, "tools": TOOLS, "max_tokens": 300, "temperature": 0}
        t0 = time.time(); data = self.check("tools", *post(self.base, body), body, q, t0)
        if not data: return
        message = data["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        with self.lock: self.notes["tools: " + ("called a tool" if calls else "answered directly")] += 1
        if not calls: return
        messages.append(message)
        for call in calls:
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps({"result": "18 degrees, cloudy" if call["function"]["name"] == "get_weather" else "4212"})})
        body = {"messages": messages, "tools": TOOLS, "max_tokens": 200, "temperature": 0}
        t0 = time.time(); self.check("tools-result", *post(self.base, body), body, q, t0)

    def long_prompt(self):
        doc = random.choice(self.corpus["documents"])
        q = doc[: random.choice([3000, 6000, 9000])] + "\n\nSummarise the text above in three sentences."
        body = {"messages": [{"role": "user", "content": q}], "max_tokens": 150, "temperature": 0}
        t0 = time.time(); self.check("long-prompt", *post(self.base, body), body, "Summarise an article.", t0)

    def overflow(self):
        body = {"messages": [{"role": "user", "content": "word " * 9000}], "max_tokens": 10}
        t0 = time.time(); status, text = post(self.base, body)
        if status == 400 and "context_length_exceeded" in text: self.ok("overflow", time.time() - t0)
        else: self.fail("overflow", f"expected a 400 context error, got {status}", text)

    def bad_request(self):
        req = urllib.request.Request(self.base + "/chat/completions", random.choice([b"{not json", b'{"messages": []}', b'{"messages":[{"role":"wizard","content":"x"}]}']), {"Content-Type": "application/json"})
        t0 = time.time()
        try:
            urllib.request.urlopen(req, timeout=60); self.fail("bad-request", "accepted an invalid request")
        except urllib.error.HTTPError as e:
            self.ok("bad-request", time.time() - t0) if e.code == 400 else self.fail("bad-request", f"HTTP {e.code}", e.read())

    def limits(self):
        q = "Count from 1 to 40, separated by commas."
        body = {"messages": [{"role": "user", "content": q}], "max_tokens": random.choice([1, 2, 7]), "temperature": 0}
        t0 = time.time(); data = self.check("limits", *post(self.base, body), body, q, t0)
        if data and data["choices"][0]["finish_reason"] != "length": self.fail("limits", "max_tokens did not end the answer", json.dumps(data)[:300])
        body = {"messages": [{"role": "user", "content": q}], "max_tokens": 200, "temperature": 0, "stop": ["9"]}
        t0 = time.time(); self.check("limits", *post(self.base, body), body, q, t0)

    def disconnect(self):
        """Opens a stream and drops the connection after the first data arrives."""
        host, port = self.base.split("//")[1].split("/")[0].split(":")
        body = json.dumps({"messages": [{"role": "user", "content": "Write a very long story about a dragon."}], "max_tokens": 2000, "stream": True}).encode()
        t0 = time.time()
        try:
            with socket.create_connection((host, int(port)), timeout=120) as s:
                s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
                s.recv(4096); time.sleep(random.random())
            self.ok("disconnect", time.time() - t0)
        except Exception as e:
            self.fail("disconnect", str(e))

    MIX = [("chat", 30), ("stream", 20), ("conversation", 12), ("tools", 12), ("long_prompt", 8), ("limits", 6), ("disconnect", 5), ("overflow", 4), ("bad_request", 3)]

    def client(self, deadline):
        names, weights = zip(*self.MIX)
        while time.time() < deadline:
            name = random.choices(names, weights)[0]
            try:
                getattr(self, name)()
            except Exception as e:
                self.fail(name.replace("_", "-"), f"client error: {type(e).__name__}: {e}")


def gpu_memory():
    try: return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).split()[0])
    except Exception: return -1


def rss_mb(pid):
    try: return int(open(f"/proc/{pid}/status").read().split("VmRSS:")[1].split()[0]) // 1024
    except Exception: return -1


def server_pid(launcher):
    """The process whose memory is sampled: the JVM. For `serve`, `bin/scallama` stays beside it as its
    supervisor, so the JVM is a descendant of the process started here. The parents are read from
    `/proc/PID/stat`, which every Linux has."""
    def main_class(pid):
        try: return b"scallama.Main" in open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
        except Exception: return False
    parents = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try: parents[int(entry)] = int(open(f"/proc/{entry}/stat").read().rsplit(")", 1)[1].split()[1])
            except Exception: pass
    def below(pid):
        while pid in parents and pid != launcher: pid = parents[pid]
        return pid == launcher
    found = [pid for pid in sorted(parents) if pid != launcher and below(pid) and main_class(pid)]
    if found: return found[0]
    if not main_class(launcher): print("no JVM found below the launcher: the rss column is the launcher's own memory", flush=True)
    return launcher


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--parallel", type=int, default=4); ap.add_argument("--clients", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=10); ap.add_argument("--port", type=int, default=8200); ap.add_argument("--helper", default="")
    ap.add_argument("--report", default=""); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--judge", type=int, default=40)
    a = ap.parse_args()
    random.seed(a.seed)
    report = a.report or os.path.join(ROOT, "target", "volume", a.model.replace(":", "-").replace("/", "_") + ".md")
    os.makedirs(os.path.dirname(report), exist_ok=True)
    helper = Helper(a.helper.rstrip("/"))
    corpus = helper.corpus(os.path.join(ROOT, "target", "volume", "corpus.json"))
    print(f"corpus: {len(corpus['prompts'])} prompts, {len(corpus['followups'])} follow-ups, {len(corpus['documents'])} documents", flush=True)

    log = open(report + ".server.log", "w")
    server = subprocess.Popen([os.path.join(ROOT, "bin", "scallama"), "serve", "--model", a.model, "--parallel", str(a.parallel), "--port", str(a.port)], stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{a.port}/v1"
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2); break
            except Exception:
                if server.poll() is not None: raise SystemExit("the server did not start; see " + log.name)
                time.sleep(1)
        pid = server_pid(server.pid)
        run = Run(base, corpus, think_ok=True)
        memory, health, stop = [], [], threading.Event()

        def monitor():
            while not stop.wait(10):
                t0 = time.time()
                try: urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=30); health.append(time.time() - t0)
                except Exception: health.append(float("inf"))
                memory.append((time.time(), gpu_memory(), rss_mb(pid)))
        threading.Thread(target=monitor, daemon=True).start()

        started = time.time(); deadline = started + a.minutes * 60
        clients = [threading.Thread(target=run.client, args=(deadline,)) for _ in range(a.clients)]
        [c.start() for c in clients]
        while any(c.is_alive() for c in clients):
            time.sleep(30)
            done = sum(v for k, v in run.counts.items()); bad = sum(v for k, v in run.counts.items() if k.endswith("failed"))
            print(f"{(time.time() - started) / 60:5.1f} min: {done} requests, {bad} failed, gpu {gpu_memory()} MiB, rss {rss_mb(pid)} MiB", flush=True)
            if server.poll() is not None: run.fail("server", "the server process exited"); break
        [c.join(timeout=900) for c in clients]
        elapsed = time.time() - started
        stop.set()
        # After the load: the server must still answer, and alone.
        t0 = time.time(); status, text = post(base, {"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 20, "temperature": 0})
        alive = status == 200

        judged = []
        if a.helper and run.samples:
            for kind, q, answer in random.sample(run.samples, min(a.judge, len(run.samples))):
                try: judged.append((kind, q, answer) + helper.coherent(q, answer))
                except Exception as e: print("judge:", e, file=sys.stderr)

        kinds = sorted({k.split(":")[0] for k in run.counts})
        total = sum(run.counts.values()); failed = sum(v for k, v in run.counts.items() if k.endswith("failed"))
        out = [f"# Volume test: {a.model}", "",
               f"- {a.minutes:g} minutes, {a.clients} clients, server with `--parallel {a.parallel}`, seed {a.seed}",
               f"- {total} requests, **{failed} failed**; {run.tokens} tokens generated, {run.tokens / elapsed:.1f} tokens/s overall",
               f"- server alive and answering after the run: **{'yes' if alive else 'NO'}**",
               (f"- time to first token of streamed requests: median {statistics.median(run.first_token):.2f} s, "
                f"95th percentile {sorted(run.first_token)[int(len(run.first_token) * 0.95) - 1]:.2f} s ({len(run.first_token)} requests)"
                if len(run.first_token) > 1 else "- time to first token: not enough streamed requests"),
               f"- health check during load: median {statistics.median(health) * 1000:.0f} ms, worst {max(health) * 1000:.0f} ms" if health else "- no health samples",
               "", "| Request kind | OK | Failed | Median s | 95th percentile s |", "|---|---|---|---|---|"]
        for k in kinds:
            lat = sorted(run.latency[k])
            out.append(f"| {k} | {run.counts[k + ':ok']} | {run.counts[k + ':failed']} | " + (f"{statistics.median(lat):.2f} | {lat[int(len(lat) * 0.95) - 1 if len(lat) > 1 else 0]:.2f} |" if lat else "- | - |"))
        if memory:
            n = max(1, len(memory) // 5)
            first, last = memory[:n], memory[-n:]
            out += ["", "## Memory", "", "| | GPU MiB | Server RSS MiB |", "|---|---|---|",
                    f"| first fifth of the run (mean) | {statistics.mean(m[1] for m in first):.0f} | {statistics.mean(m[2] for m in first):.0f} |",
                    f"| last fifth of the run (mean) | {statistics.mean(m[1] for m in last):.0f} | {statistics.mean(m[2] for m in last):.0f} |",
                    f"| maximum | {max(m[1] for m in memory)} | {max(m[2] for m in memory)} |"]
        if run.notes or run.cached:
            out += ["", "## Observations", ""] + [f"- {k}: {v}" for k, v in sorted(run.notes.items())]
            if run.cached:
                out.append(f"- later turns of conversations: {statistics.mean(run.cached) * 100:.0f}% of the prompt came from a cache on average ({len(run.cached)} turns)")
        if judged:
            good = sum(1 for j in judged if j[3])
            out += ["", "## Answer quality (judged by the helper model)", "", f"{good} of {len(judged)} sampled answers were judged coherent."]
            for kind, q, answer, verdict, why in [j for j in judged if not j[3]][:10]:
                out += ["", f"- **{kind}** — {q[:150]!r}", f"  - answer: {answer[:300]!r}", f"  - judge: {why}"]
        if run.failures:
            out += ["", "## Failures (first %d)" % len(run.failures), ""]
            for kind, why, detail in run.failures: out += [f"- **{kind}**: {why}", f"  - `{detail[:300]}`"]
        open(report, "w").write("\n".join(out) + "\n")
        print("\n".join(out[:12])); print("report:", report)
    finally:
        server.terminate()
        try: server.wait(20)
        except Exception: server.kill()


if __name__ == "__main__":
    main()
