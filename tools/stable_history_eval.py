#!/usr/bin/env python3
"""Does `--stable-history` change what a model gets right in a conversation? A paired test
whose items have a known right answer, made here and graded by rule: no helper model.

Three kinds of conversation, each harder than the three-turn recall of
`tools/history_eval.py`, because a later answer depends on what the model itself said before:

- running: a total kept over six turns (add, subtract, multiply); each turn the model says
  the total, and the last turn asks for it. Right only if every step was.
- facts: three facts given in turns 1, 3 and 5 with tasks between them that make the model
  write; the last turn asks for all three, two of them with a step of arithmetic.
- tools: a stock lookup tool called twice in two turns, then the sum asked for. The calls and
  their results are in the history the second and third time.

Every conversation runs once with the server started without the flag and once with it, on
the same items, greedy and with sampling seeds. The server's own count of tokens found in the
cache is kept per turn. Writes one JSON line per conversation to --out and prints the
paired table: right in both, only without, only with, McNemar's exact p, and the 95%
interval of the difference, which says what difference the count could have shown.

    tools/stable_history_eval.py --model qwen3:14b --items 100 --out target/she-qwen3_14b.jsonl
"""
import argparse, json, math, os, random, re, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["Mara", "Tobias", "Ingrid", "Kofi", "Lena", "Ravi", "Sofia", "Bruno", "Yuki", "Elena", "Omar", "Greta", "Pavel", "Nadia", "Felix", "Aiko"]
DOGS = ["Biscuit", "Pepper", "Rufus", "Mochi", "Juno", "Ziggy", "Olive", "Bear", "Nala", "Otis"]
TOPICS = ["rain on a window", "a train at night", "autumn leaves", "a quiet library", "the sea in winter", "a bicycle ride", "fresh bread", "a lighthouse"]
FILLERS = ["Name three colours, comma separated.", "Write one sentence about the moon.", "Give two words that rhyme with 'cat'.",
           "Name a fruit that is yellow.", "Write a short greeting for a neighbour."]
ITEMS = ["bolts", "nails", "hinges", "washers", "screws", "brackets", "springs", "rivets"]
TOOLS = [{"type": "function", "function": {"name": "get_stock", "description": "How many of an item are in the warehouse.",
          "parameters": {"type": "object", "properties": {"item": {"type": "string", "description": "the item, plural"}}, "required": ["item"]}}}]


def running(rng):
    total = rng.randint(10, 60)
    turns = [(f"Let's keep a running total. Start at {total}. Reply with the current total only.", None)]
    for _ in range(4):
        op = rng.choice(["add", "sub", "mul"])
        if op == "add":
            n = rng.randint(11, 89); total += n; turns.append((f"Add {n}. Reply with the current total only.", None))
        elif op == "sub":
            n = rng.randint(3, 40); total -= n; turns.append((f"Subtract {n}. Reply with the current total only.", None))
        else:
            n = rng.randint(2, 4); total *= n; turns.append((f"Multiply it by {n}. Reply with the current total only.", None))
    turns.append(("What is the total now? Reply with the number only.", None))
    return {"kind": "running", "turns": turns, "answer": [str(total)]}


def facts(rng):
    name, dog = rng.choice(NAMES), rng.choice(DOGS)
    age, years, locker, plus = rng.randint(2, 12), rng.randint(2, 9), rng.randint(100, 899), rng.randint(11, 99)
    turns = [(f"Please remember this: my sister is called {name}. Just say OK.", None),
             (f"Write two short lines about {rng.choice(TOPICS)}.", None),
             (f"Also remember: my dog {dog} is {age} years old. Just say OK.", None),
             (rng.choice(FILLERS), None),
             (f"One more: my locker number is {locker}. Just say OK.", None),
             (f"What is my sister's name, how old will {dog} be in {years} years, and what is my locker number plus {plus}? "
              "Answer in the form: name; age; number", None)]
    return {"kind": "facts", "turns": turns, "answer": [name, str(age + years), str(locker + plus)]}


def tools(rng):
    a, b = rng.sample(ITEMS, 2)
    qa, qb = rng.randint(12, 480), rng.randint(12, 480)
    turns = [(f"How many {a} are in stock? Use the tool.", {a: qa}),
             (f"And how many {b}? Use the tool.", {b: qb}),
             (f"How many {a} and {b} are there together? Reply with the number only.", None)]
    return {"kind": "tools", "turns": turns, "answer": [str(qa + qb)], "stock": {a: qa, b: qb}}


def make_items(n, seed):
    rng = random.Random(seed)
    return [f(rng) for _ in range(n) for f in (running, facts, tools)]


def post(base, body, timeout=900):
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def converse(base, item, temperature, seed, limit):
    messages, cached, prompts, last = [], [], [], ""
    stock = item.get("stock", {})
    for text, _ in item["turns"]:
        messages.append({"role": "user", "content": text})
        for _ in range(3):  # a turn with a tool call goes on after the tool's answer
            body = {"messages": messages, "max_tokens": limit, "temperature": temperature}
            if seed is not None: body["seed"] = seed
            if item["kind"] == "tools": body["tools"] = TOOLS
            r = post(base, body)
            m = r["choices"][0]["message"]
            usage = r.get("usage", {})
            prompts.append(usage.get("prompt_tokens", 0))
            cached.append(usage.get("prompt_tokens_details", {}).get("cached_tokens", 0))
            calls = m.get("tool_calls") or []
            back = {"role": "assistant", "content": m.get("content") or ""}
            if calls: back["tool_calls"] = calls
            messages.append(back)
            if not calls:
                last = m.get("content") or ""
                break
            for c in calls:
                try: wanted = json.loads(c["function"]["arguments"]).get("item", "")
                except Exception: wanted = ""
                qty = stock.get(str(wanted).strip().lower())
                result = {"item": wanted, "in_stock": qty} if qty is not None else {"error": f"unknown item {wanted}"}
                messages.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": json.dumps(result)})
    return last, prompts, cached


def right(item, answer):
    text = answer.replace(",", "")
    numbers = re.findall(r"-?\d+", text)
    if item["kind"] == "running":
        return bool(numbers) and numbers[-1] == item["answer"][0]
    if item["kind"] == "tools":
        return item["answer"][0] in numbers
    name, age, number = item["answer"]
    return name.lower() in text.lower() and age in numbers and number in numbers


def serve(model, extra, port, parallel):
    cmd = [os.path.join(ROOT, "bin", "scallama"), "serve", "--model", model, "--parallel", str(parallel), "--port", str(port)] + extra
    server = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(600):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            return server
        except Exception:
            if server.poll() is not None: raise SystemExit("the server did not start: " + " ".join(cmd))
            time.sleep(1)
    raise SystemExit("the server did not answer")


def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def table(rows):
    pairs = {}
    for r in rows: pairs.setdefault((r["kind"], r["item"], r["run"]), {})[r["stable"]] = r["right"]
    out = []
    for kind in sorted({k for k, _, _ in pairs} | {"all"}):
        both = [v for (k, _, _), v in pairs.items() if (kind == "all" or k == kind) and len(v) == 2]
        if not both: continue
        n = len(both)
        off = sum(v[False] for v in both); on = sum(v[True] for v in both)
        b = sum(v[False] and not v[True] for v in both); c = sum(v[True] and not v[False] for v in both)
        d = (on - off) / n
        # Interval of a paired difference (Wald, from the discordant pairs).
        se = math.sqrt(max((b + c) / n - d * d, 0) / n)
        out.append(f"{kind:8} n={n:4}  without {off/n:6.1%}  with {on/n:6.1%}  only without {b:3}  only with {c:3}  "
                   f"p={mcnemar(b, c):.3f}  difference {d:+.1%} (95%: {d - 1.96*se:+.1%} to {d + 1.96*se:+.1%})")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", type=int, default=100, help="items of each kind")
    ap.add_argument("--seeds", default="greedy,1,2", help="greedy and sampling seeds (temperature 0.7)")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--port", type=int, default=8391)
    ap.add_argument("--limit", type=int, default=120, help="most tokens of an answer")
    ap.add_argument("--out", required=True)
    ap.add_argument("--on", default="--stable-history", help="the arguments that switch the flag on")
    ap.add_argument("--off", default="", help="the arguments that switch it off (default: none)")
    ap.add_argument("--table", action="store_true", help="only print the table of --out")
    a = ap.parse_args()
    if a.table:
        print(table([json.loads(l) for l in open(a.out)])); return
    items = make_items(a.items, 20261123)
    runs = [(0.0, None) if s == "greedy" else (0.7, int(s)) for s in a.seeds.split(",")]
    with open(a.out, "a") as out:
        for stable in (False, True):
            server = serve(a.model, (a.on if stable else a.off).split(), a.port, a.parallel)
            try:
                base = f"http://127.0.0.1:{a.port}/v1"
                for run, (temperature, seed) in enumerate(runs):
                    def one(indexed):
                        i, item = indexed
                        try:
                            last, prompts, cached = converse(base, item, temperature, None if seed is None else seed * 1000003 + i, a.limit)
                        except Exception as e:
                            last, prompts, cached = f"ERROR {e}", [], []
                        return {"model": a.model, "stable": stable, "run": run, "temperature": temperature, "item": i, "kind": item["kind"],
                                "right": right(item, last), "answer": last[-300:], "expected": item["answer"], "prompts": prompts, "cached": cached}
                    t0 = time.time()
                    with ThreadPoolExecutor(a.parallel) as pool:
                        results = list(pool.map(one, enumerate(items)))
                    for r in results: out.write(json.dumps(r) + "\n")
                    out.flush()
                    print(f"{a.model} stable={stable} run={run}: {sum(r['right'] for r in results)} of {len(results)} right, "
                          f"{time.time() - t0:.0f} s, cached {sum(sum(r['cached']) for r in results)} of {sum(sum(r['prompts']) for r in results)} prompt tokens",
                          flush=True)
            finally:
                server.terminate(); server.wait()
    print(table([json.loads(l) for l in open(a.out) if json.loads(l)["model"] == a.model]))


if __name__ == "__main__":
    main()
