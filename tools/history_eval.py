#!/usr/bin/env python3
"""Does `--stable-history` change answer quality? A paired comparison on questions with a
right answer.

A helper endpoint (any OpenAI-compatible server with a capable model) writes the items and
grades the answers. Each item is a three-turn conversation: a first user message that states
some facts and asks for a short reply, a generic follow-up, and then a question whose answer
follows from the facts in the first message. The model under test answers all three turns
once with the template's own history and once with stable history; only the last answer is
graded. The last answer may run to 300 tokens, so that a model that shows its working still
reaches its result. Because the reference answer depends on the user's first message alone, it is the same
for both renderings.

    tools/history_eval.py --model qwen3:14b --items 200 --helper http://host:8000/v1
"""
import argparse, json, math, os, random, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLLOWUPS = ["Can you say a bit more?", "Thanks. Could you put that more briefly?", "Interesting. Anything else worth knowing?",
             "Can you give an example?", "Could you rephrase that?", "Why is that?"]
DOMAINS = ["family members and their ages", "a shopping trip with prices and quantities", "a travel itinerary with cities, days and times",
           "a small team with names, roles and deadlines", "a recipe with ingredients and amounts", "a sports season with scores and standings",
           "a bookshelf or music collection with titles, authors and years", "a household budget with amounts per category"]


def post(base, body, timeout=900):
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


class Helper:
    def __init__(self, base):
        self.base = base
        self.model = json.load(urllib.request.urlopen(base + "/models", timeout=20))["data"][0]["id"]

    def ask(self, prompt, temperature, max_tokens=8000):
        return post(self.base, {"model": self.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": temperature})["choices"][0]["message"]["content"] or ""

    def items(self, domain, n):
        text = self.ask(
            f"Write {n} test items about {domain}. Each item has three fields.\n"
            '"setup": a message from a user to an AI assistant, two to four sentences, that states several concrete facts (names, numbers, dates) '
            "and ends by asking the assistant for a short comment or tip on the topic. It must not ask the question below.\n"
            '"question": a later question from the same user whose answer follows from the facts in the setup, by lookup or one or two steps of '
            "simple arithmetic or comparison. It must be unanswerable without the setup.\n"
            '"answer": the correct answer, as short as possible (a name, a number with unit, a date).\n'
            "Vary the facts and the kind of question. Double-check each answer. Reply with a JSON array of objects and nothing else.", 0.9)
        found = json.loads(text[text.index("["): text.rindex("]") + 1])
        return [i for i in found if isinstance(i, dict) and all(isinstance(i.get(k), str) and i[k].strip() for k in ("setup", "question", "answer"))]

    def correct(self, item, answer):
        verdict = self.ask(
            f"Facts given by a user:\n{item['setup']}\n\nQuestion: {item['question']}\nReference answer: {item['answer']}\n\n"
            f"An assistant answered:\n{answer[:1500]}\n\nDoes the assistant's answer state the reference answer (same value; wording and extra "
            "explanation do not matter)? Reply with exactly YES or NO.", 0.0, 3000).strip().upper()
        return {"YES": True, "NO": False}.get(verdict[:3].rstrip(".,! "), None)


def run_model(model, stable, items, port, parallel, seed):
    cmd = [os.path.join(ROOT, "bin", "scallama"), "serve", "--model", model, "--parallel", str(parallel), "--port", str(port)] + (["--stable-history"] if stable else [])
    server = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}/v1"
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2); break
            except Exception:
                if server.poll() is not None: raise SystemExit("the server did not start")
                time.sleep(1)

        def conversation(indexed):
            index, item = indexed
            follow = FOLLOWUPS[random.Random(seed * 100003 + index).randrange(len(FOLLOWUPS))]
            messages, last = [], ""
            for text, limit in ((item["setup"], 80), (follow, 80), (item["question"], 300)):
                messages.append({"role": "user", "content": text})
                last = post(base, {"messages": messages, "max_tokens": limit, "temperature": 0})["choices"][0]["message"]["content"] or ""
                messages.append({"role": "assistant", "content": last})
            return last

        with ThreadPoolExecutor(parallel) as pool:
            return list(pool.map(conversation, enumerate(items)))
    finally:
        server.terminate()
        try: server.wait(30)
        except Exception: server.kill()


def binomial_two_sided(b, c):
    """Exact McNemar test: probability of a split at least this uneven among b + c discordant pairs."""
    n, k = b + c, min(b, c)
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--items", type=int, default=200); ap.add_argument("--helper", required=True)
    ap.add_argument("--parallel", type=int, default=3); ap.add_argument("--port", type=int, default=8500); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    out_dir = os.path.join(ROOT, "target", "volume"); os.makedirs(out_dir, exist_ok=True)
    helper = Helper(a.helper.rstrip("/"))

    items_path = os.path.join(out_dir, "history-items.json")
    items = json.load(open(items_path)) if os.path.exists(items_path) else []
    attempts = 0
    while len(items) < a.items and attempts < 40:
        attempts += 1
        try: items += helper.items(DOMAINS[(len(items) // 20 + attempts) % len(DOMAINS)], 20)
        except Exception as e: print("items:", e, file=sys.stderr)
        json.dump(items, open(items_path, "w"), ensure_ascii=False, indent=1)
        print(f"{len(items)} items", flush=True)
    items = items[: a.items]

    answers = {}
    for stable in (False, True):
        answers[stable] = run_model(a.model, stable, items, a.port + int(stable), a.parallel, a.seed)
        print(f"answers with stable={stable} done", flush=True)

    def grade(pair):
        item, answer = pair
        for _ in range(2):
            try:
                verdict = helper.correct(item, answer)
                if verdict is not None: return verdict
            except Exception as e:
                print("grade:", e, file=sys.stderr)
        return None

    with ThreadPoolExecutor(4) as pool:
        grades = {stable: list(pool.map(grade, zip(items, answers[stable]))) for stable in (False, True)}

    pairs = [(g0, g1) for g0, g1 in zip(grades[False], grades[True]) if g0 is not None and g1 is not None]
    n = len(pairs)
    own, stable = sum(p[0] for p in pairs), sum(p[1] for p in pairs)
    b = sum(1 for p in pairs if p[0] and not p[1])  # right with the template's history, wrong with stable history
    c = sum(1 for p in pairs if p[1] and not p[0])
    same_text = sum(x == y for x, y in zip(answers[False], answers[True]))
    name = a.model.replace(":", "-").replace("/", "_")
    report = [f"# Stable history, answer quality: {a.model}", "",
              f"- {len(items)} three-turn items written and graded by `{helper.model}`; {n} graded under both renderings",
              f"- correct with the template's own history: **{own} of {n}** ({own / n * 100:.1f}%)",
              f"- correct with stable history: **{stable} of {n}** ({stable / n * 100:.1f}%)",
              f"- right only with the template's history: {b}; right only with stable history: {c}",
              f"- exact McNemar test on those {b + c} discordant pairs: p = {binomial_two_sided(b, c):.3f}",
              f"- final answers with identical text under both renderings: {same_text} of {len(items)}", ""]
    for i, (item, g0, g1) in enumerate(zip(items, grades[False], grades[True])):
        if g0 is not None and g1 is not None and g0 != g1 and sum(1 for line in report if line.startswith("- **")) < 12:
            report += [f"- **{'template only' if g0 else 'stable only'}** — {item['question']} (reference: {item['answer']})",
                       f"  - template's history: {answers[False][i][:200]!r}", f"  - stable history: {answers[True][i][:200]!r}"]
    open(os.path.join(out_dir, f"history-eval-{name}.md"), "w").write("\n".join(report) + "\n")
    json.dump({"items": items, "answers": {str(k): v for k, v in answers.items()}, "grades": {str(k): v for k, v in grades.items()}},
              open(os.path.join(out_dir, f"history-eval-{name}.json"), "w"), ensure_ascii=False)
    print("\n".join(report[:8]))


if __name__ == "__main__":
    main()
