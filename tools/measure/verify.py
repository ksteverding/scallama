"""Output verification of one model on this card; see verify.sh.

Checks (each named, with pass / fail / skipped and its evidence):
  fast_vs_exact     next-token log-probabilities of the default CUDA engine against --exact, for
                    three fixed prompts (short, ~300 tokens, non-ASCII)
  greedy_repeats    the same prompt at temperature 0 and one seed twice gives the same text (an
                    unseeded greedy request may differ, docs/limitations.md#repeatability-of-answers);
                    skipped when the texts differ while the server's experts are split between card
                    and processor, a documented limit
  known_answers     three one-word questions through `serve`
  json_schema       a reply under response_format json_schema parses and fits the schema
  tool_call         get_weather(city) is called for a question about Paris (skipped when the family
                    has no tool support: the server answers 400 tools_not_supported)
  concurrent        four requests at once all complete with sensible answers
`verified` requires fast_vs_exact and known_answers to pass and no check to fail.

The fast check uses forward KL over the full vocabulary and a fixed reference
logit gap for a changed winner. Both bounds are shared with the model suites.
"""
import concurrent.futures as futures
import datetime
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BIN = os.path.join(ROOT, "bin", "scallama")
with open(os.path.join(ROOT, "tools", "measure", "fixtures", "verify-logprobs.json"), encoding="utf-8") as source:
    COMPARISON = json.load(source)
KL_CEILING = COMPARISON["kl_ceiling"]
# A model of experts: its startup line says where they are (docs/model-validation.md).
EXPERTS_KL_CEILING = COMPARISON["experts_kl_ceiling"]
TIE_GAP = COMPARISON["tie_gap"]
PROMPTS = COMPARISON["prompts"]
# Models checked with one user turn in their chat template: raw text makes their prediction
# swing between routes on every card (docs/model-validation.md).
TEMPLATED = set(COMPARISON["templated"])


results = []


def say(text):
    print(text, flush=True)


def record(name, result, detail, shown=None):
    results.append({"name": name, "result": result, "detail": detail})
    if shown is None:
        shown = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False)
    say(f"[{result.upper():7}] {name}: {shown[:400]}")


def run(args, timeout):
    return subprocess.run([BIN, *args], capture_output=True, text=True, timeout=timeout, errors="replace")


def logprobs(model, prompt, exact):
    """The full-vocabulary log probabilities, and whether the model has experts."""
    args = ["generate", "--model", model, "--backend", "cuda", "--logprobs", "--top", "all", "--json", "--prompt", prompt]
    if model not in TEMPLATED:
        args.append("--raw")
    if exact:
        args.append("--exact")
    out = run(args, 600)
    if out.returncode:
        raise RuntimeError((out.stderr or out.stdout)[-500:])
    experts = any(line.startswith("experts") for line in out.stderr.splitlines())
    return json.loads(out.stdout), experts


def prediction_difference(ref, got, ceiling=KL_CEILING):
    if len(ref) < 2 or len(ref) != len(got):
        raise ValueError("incompatible vocabulary sizes")
    for side, scores in (("reference", ref), ("candidate", got)):
        if not all(map(math.isfinite, scores)):
            raise ValueError(f"{side} has a nonfinite log probability")
        # As in PredictionDifference.scala, equal scores on every token
        # can be two unwritten buffers with matching winners and KL zero.
        if min(scores) == max(scores):
            raise ValueError(f"{side} log probabilities are all equal")
        # The command prints doubles. A shifted distribution can make the
        # apparent KL negative even when all the entries are finite.
        if max(scores) > 0 or not math.isclose(math.fsum(map(math.exp, scores)), 1.0, rel_tol=1e-9):
            raise ValueError(f"{side} log probabilities must have unit mass")
    winner = max(range(len(ref)), key=ref.__getitem__)
    second = max(p for i, p in enumerate(ref) if i != winner)
    candidate = max(range(len(got)), key=got.__getitem__)
    kl = max(0.0, math.fsum(math.exp(p) * (p - q) for p, q in zip(ref, got)))
    same = winner == candidate
    tie = not same and ref[winner] - ref[candidate] <= TIE_GAP
    return {"top1_exact": winner, "top1_fast": candidate, "top1_agree": same, "near_tie_flip": tie,
            "exact_top2_gap": ref[winner] - second, "candidate_gap": ref[winner] - ref[candidate],
            "kl": kl, "ok": kl <= ceiling and (same or tie)}


def check_fast_vs_exact(model):
    per_prompt, ceiling = {}, KL_CEILING
    for name, prompt in PROMPTS.items():
        (ref, _), (got, experts) = logprobs(model, prompt, True), logprobs(model, prompt, False)
        ceiling = EXPERTS_KL_CEILING if experts else KL_CEILING
        per_prompt[name] = prediction_difference(ref, got, ceiling)
    ok = all(v["ok"] for v in per_prompt.values())
    detail = {"max_kl": max(v["kl"] for v in per_prompt.values()), "kl_ceiling": ceiling,
              "tie_gap": TIE_GAP, "prompts": per_prompt}
    shown = ", ".join(f"{name} KL {v['kl']:.5g}, gap {v['exact_top2_gap']:.4f}, "
                      + ("agree" if v["top1_agree"] else "near tie" if v["near_tie_flip"] else "flip")
                      for name, v in per_prompt.items())
    record("fast_vs_exact", "pass" if ok else "fail", detail, shown)


class Server:
    def __init__(self, model, *more):
        self.model = model
        port = int(os.environ.get("VERIFY_PORT", "18181"))
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                with socket.socket() as t:
                    t.bind(("127.0.0.1", 0))
                    port = t.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        # The startup lines are kept: they say where a model's experts are.
        self.log = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            [BIN, "serve", "--model", model, "--port", str(port), "--parallel", "4", *more],
            stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)

    def split_experts(self):
        """The `experts: N of M on the card` startup line where fewer than all are on the card, else None."""
        self.log.flush()
        self.log.seek(0)
        return split_experts(self.log.read())

    def wait(self, limit=600):
        end = time.time() + limit
        while time.time() < end:
            if self.proc.poll() is not None:
                raise RuntimeError("server exited")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except OSError:
                time.sleep(1)
        raise RuntimeError("server did not start")

    def stop(self):
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(timeout=20)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def chat(self, messages, **extra):
        body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": 200, **extra}
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")


def text_of(reply):
    message = reply["choices"][0]["message"]
    return (message.get("content") or ""), (message.get("reasoning_content") or "")


# Questions that 13 chat models checked here (qwen3:0.6b and its q8_0 and fp16 builds, gemma3:1b and
# 4b, llama3.2:1b, qwen3.5:0.8b, lfm3:1.7b, gemma2:2b, phi3:mini, granite4.2:3b, gemma4:e2b,
# mistral:7b) answer right, with every word up to the answer clearly ahead of the next: the least
# such lead was 2.41, 1.00 and 0.97 nats (RTX A4000, 11 December 2026). Japan, the first choice,
# led by only 0.34 nats for qwen3:0.6b after "Japan's capital is", and an RTX 4060 Ti wrote "**"
# there and then "Osaka". A question the model does not clearly know tests nothing (docs/rules.md).
QUESTIONS = [
    ("What planet do we live on? Answer with one word.", "earth"),
    ("What is the capital of Spain? Answer with one word.", "madrid"),
    ("What is the capital of Germany? Answer with one word.", "berlin"),
]


REASONING_BUDGET = 2048


def with_room(ask, budget):
    """`ask(budget)`; where a model that reasons before every answer (qwen3:30b, Muse Glimmer) was cut
    off in its reasoning, it is asked again with room to finish rather than counting as wrong."""
    status, reply = ask(budget)
    if status == 200:
        content, reasoning = text_of(reply)
        choice = reply["choices"][0]
        if reasoning and not content.strip() and not choice["message"].get("tool_calls") and choice.get("finish_reason") == "length":
            return ask(REASONING_BUDGET)
    return status, reply


def answered(server, question, word):
    """Asks `question` greedily and says whether the answer names `word`. A wrong answer counts as a
    near tie when some word of it led the next by no more than TIE_GAP: there the card's rounding
    may choose either, and the model, not the engine, decides what follows."""
    status, reply = with_room(lambda budget: server.chat([{"role": "user", "content": question}], logprobs=True, top_logprobs=2,
                                                         max_tokens=budget), 200)
    content, reasoning = text_of(reply) if status == 200 else ("", "")
    steps = ((reply.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or [] if status == 200 else []
    gaps = [s["top_logprobs"][0]["logprob"] - s["top_logprobs"][1]["logprob"] for s in steps if len(s.get("top_logprobs", [])) > 1]
    hit = status == 200 and word in content.lower()
    return {"answer": content.strip()[:80], "reasoned": bool(reasoning), "ok": hit,
            "near_tie": not hit and any(gap <= TIE_GAP for gap in gaps)}


def judged(rows):
    """All right; or every miss a near tie and no more than one of them."""
    misses = [row for row in rows if not row["ok"]]
    return not misses or (len(misses) == 1 and misses[0]["near_tie"])


SPLIT_LIMIT = "docs/limitations.md#a-mixture-of-experts-split-between-card-and-processor"


def split_experts(log):
    """The startup line of experts of which fewer than all are on the card, or None."""
    for line in log.splitlines():
        found = re.match(r"experts: (\d+) of (\d+) on the card", line)
        if found and int(found.group(1)) < int(found.group(2)):
            return line[:found.end()]
    return None


def greedy_result(texts, split):
    """pass for two equal non-empty texts; skipped where they differ while experts are split (a documented
    limit); fail otherwise."""
    identical = texts[0] == texts[1]
    if identical and texts[0].strip() != "":
        return "pass", {"identical": True, "text": texts[0][:200]}
    if not identical and split:
        return "skipped", {"identical": False, "split": split, "limit": SPLIT_LIMIT, "text": texts[0][:200]}
    return "fail", {"identical": identical, "text": texts[0][:200]}


def check_greedy(server):
    messages = [{"role": "user", "content": "Write two sentences about the sea."}]
    # The whole output: a model that reasons by default may spend the 64 tokens reasoning.
    texts = ["".join(reversed(text_of(server.chat(messages, max_tokens=64, seed=7)[1]))) for _ in range(2)]
    record("greedy_repeats", *greedy_result(texts, server.split_experts()))


def check_known(server):
    rows = [dict(question=question, **answered(server, question, word)) for question, word in QUESTIONS]
    record("known_answers", "pass" if judged(rows) else "fail", rows)


SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}, "country": {"type": "string"},
                                           "population_millions": {"type": "integer"}},
          "required": ["city", "country", "population_millions"], "additionalProperties": False}


def fits(value, schema):
    kinds = {"object": dict, "string": str, "integer": int, "boolean": bool, "array": list}
    t = schema.get("type")
    if t == "integer" and isinstance(value, bool):
        return False
    if t in kinds and not isinstance(value, kinds[t]):
        return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    if t == "object":
        props = schema.get("properties", {})
        return (all(k in value for k in schema.get("required", []))
                and (schema.get("additionalProperties", True) or set(value) <= set(props))
                and all(fits(v, props[k]) for k, v in value.items() if k in props))
    return True


def check_json(server):
    # What a plain client sends: no system message asking for JSON; the schema alone has to hold the reply.
    messages = [
        {"role": "user", "content": "Describe Paris as JSON with city, country and population_millions (an integer)."}]
    fmt = {"type": "json_schema", "json_schema": {"name": "place", "strict": True, "schema": SCHEMA}}
    status, reply = with_room(lambda budget: server.chat(messages, response_format=fmt, max_tokens=budget), 150)
    if status != 200:
        return record("json_schema", "fail", f"HTTP {status}: {json.dumps(reply)[:200]}")
    content = text_of(reply)[0]
    finish = reply["choices"][0]["finish_reason"]
    try:
        value = json.loads(content)
        ok = fits(value, SCHEMA) and finish == "stop"
    except ValueError:
        ok = False
    record("json_schema", "pass" if ok else "fail", {"finish_reason": finish, "reply": content[:200]})


def check_tool(server):
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Current weather in a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    messages = [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}]
    status, reply = with_room(lambda budget: server.chat(messages, tools=tools, max_tokens=budget), 300)
    if status == 400 and reply.get("error", {}).get("code") == "tools_not_supported":
        return record("tool_call", "skipped", reply["error"]["message"])
    if status != 200:
        return record("tool_call", "fail", f"HTTP {status}: {json.dumps(reply)[:200]}")
    message = reply["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    ok = False
    for call in calls:
        try:
            ok |= call["function"]["name"] == "get_weather" and "paris" in json.loads(call["function"]["arguments"]).get("city", "").lower()
        except (ValueError, AttributeError):
            pass
    record("tool_call", "pass" if ok else "fail",
           {"finish_reason": reply["choices"][0]["finish_reason"], "calls": calls[:1], "content": (message.get("content") or "")[:120]})


def check_concurrent(server):
    asks = QUESTIONS + [("What is the capital of Egypt? Answer with one word.", "cairo")]  # least lead 0.70 nats
    with futures.ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(lambda a: answered(server, *a), asks))
    record("concurrent", "pass" if judged(rows) else "fail", rows)


def gpu_info():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.splitlines()[0]
        name, cc, driver = [x.strip() for x in out.split(",")]
        return name, cc, driver
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        return None, None, None


def is_verified(checks):
    passed = {row["name"] for row in checks if row["result"] == "pass"}
    return ({"fast_vs_exact", "known_answers"} <= passed
            and all(row["result"] in ("pass", "skipped") for row in checks))


def main():
    # A SIGTERM (a harness's timeout) ends like an interrupt, so that the server is stopped.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    model = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else None
    started = time.time()
    version = run(["version"], 120).stdout
    commit = (re.search(r"commit ([0-9a-f]+(?:\+\w+)?)", version) or [None, None])[1]
    say(f"verify {model}")
    try:
        check_fast_vs_exact(model)
    except Exception as e:
        record("fast_vs_exact", "fail", f"{type(e).__name__}: {e}")
    server = Server(model)
    try:
        server.wait()
        say("server up; thinking is left at the server's default (off unless the model's own template reasons "
            "by default, as LFM3's) and max_tokens is 200, "
            "so a model that reasons first would show reasoning_content and be judged on content only")
        checks = ((check_greedy, "greedy_repeats"), (check_known, "known_answers"), (check_json, "json_schema"),
                  (check_tool, "tool_call"), (check_concurrent, "concurrent"))
        for check, name in checks:
            try:
                check(server)
            except Exception as e:
                record(name, "fail", f"{type(e).__name__}: {e}")
    except Exception as e:
        for name in ("greedy_repeats", "known_answers", "json_schema", "tool_call", "concurrent"):
            record(name, "fail", f"server: {e}")
    finally:
        server.stop()
    verified = is_verified(results)
    gpu, cc, driver = gpu_info()
    verdict = {"schema": "scallama-verify/1", "model": model, "gpu": gpu, "compute_capability": cc,
               "driver": driver, "commit": commit,
               "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
               "seconds": round(time.time() - started), "checks": results, "verified": verified,
               "known_limits": []}  # Kept for scallama-verify/1 readers.
    if out_path:
        with open(out_path, "w") as f:
            json.dump(verdict, f, indent=2, ensure_ascii=False, allow_nan=False)  # strict JSON: no bare Infinity or NaN
    say(f"verified: {str(verified).lower()} in {verdict['seconds']} s")
    sys.exit(0 if verified else 1)


if __name__ == "__main__":
    main()
