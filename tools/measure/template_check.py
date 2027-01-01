#!/usr/bin/env python3
"""Compare the engine's prompts with the chat templates that come with the models.

template_check.py [--cases N] [--seed S] [--show K] [--classes PATH] [--published] [MODEL...] [FILE.json...]

Makes random conversations, renders each with the model's own Jinja template as Transformers
does, and has scallama.tokenizer.TemplateProbe render the same request as the server does.
A conversation that comes out differently is made smaller until nothing can be left out,
and the smallest ones are printed. --published takes the templates of src/test/resources, as the
hosted workflow does. A FILE.json holds the "architecture", "template", "bos" and
"eos" of a model that is not here. Needs Jinja2 and the class path that `sbt cpuExpertClasspath` writes
(or --classes), and no graphics card.
"""
import argparse, collections, datetime, json, pathlib, random, re, subprocess, sys, tempfile, threading

from jinja2.exceptions import TemplateError, TemplateSyntaxError
from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = pathlib.Path(__file__).resolve().parents[2]
TEXTS = ["Hi", " Hi ", "Hi\n", "\nHi", "a\n\nb", "Zürich 東京 🙂", 'say "x" \\ {y}', "1 < 2 & 3 > 2", "it's", "", " ", "a\tb", "a\r\nb"]
VALUES = ["Bern", "", " a ", "a\nb", "\na\n", 'x "y"', "it's", "'a' \"b\"", "東京", "<b>&</b>", "true", "12", "null", '{"a": 1}', "a\\b",
          3, -1, 0, 12345678901234567890, 2.5, 10.0, 1e-7, 1e20, True, False, None, [], {}, [1, "a"], ["a\nb", None, True], [[1], []],
          {"k": "v"}, {"b": 1, "a": 2}, {"k": [1, {"z": None}]}, {"it's": 'x "y"'}]


RESULTS = TEXTS + ['{"a": 1}', "[1, 2]", "12", "true", "null", '{"b": "x", "a": [1.0]}']
EFFORTS = ["low", "medium", "high"]
# DeepSeek's start token.
START = "<｜begin▁of▁sentence｜>"


def before_call(request, _):
    return any(m.get("tool_calls") and (m["content"] or "").strip() for m in request["messages"])


def undeclared(request, _):
    """Whether a call has a text, a truth value or a null that its tool does not declare as such."""
    names = {str: "string", bool: "boolean", type(None): "null"}
    tools = {t["function"]["name"]: t["function"].get("parameters", {}).get("properties", {}) for t in request.get("tools", [])}
    return any(type(v) in names and tools.get(c["function"]["name"], {}).get(k, {}).get("type") != names[type(v)]
               for m in request["messages"] for c in m.get("tool_calls") or [] for k, v in c["function"]["arguments"].items())


def no_system(request, _):
    return request["messages"][0]["role"] != "system"


def blank_system(request, _):
    first = request["messages"][0]
    return first["role"] == "system" and not first["content"].strip()


def unthinking(request, _):
    return not request.get("enable_thinking")


def spaced(_, template):
    return "[INST] " in template


def listed(request, _):
    return bool(request.get("tools"))


def low_effort(request, _):
    return request.get("reasoning_effort") == "low"


def described_by(request):
    return [json.loads(t) for t in re.findall(r'"description": ("(?:[^"\\]|\\.)*")', json.dumps(request.get("tools", [])))]


def odd_description(request, _):
    """Whether a tool or one of its values is described by blanks or by several lines."""
    return any(not t.strip() or "\n" in t or "\r" in t for t in described_by(request))


def wordless(request, _):
    return any(m["role"] == "assistant" and not (m["content"] or "").strip() and not m.get("tool_calls") for m in request["messages"])


def beside_calls(request, _):
    return any(m.get("tool_calls") and ((m["content"] or "").strip() or len(m["tool_calls"]) > 1) for m in request["messages"])


def nullable(request, _):
    return '"nullable"' in json.dumps(request.get("tools", []))


def called_with(request, _):
    return any(c["function"]["arguments"] for m in request["messages"] for c in m.get("tool_calls") or [])


def questions_in_a_row(request, _):
    roles = [m["role"] for m in request["messages"] if m["role"] != "system"]
    return roles[0] == "assistant" or any(a == b == "user" for a, b in zip(roles, roles[1:]))


def odd_key(value):
    """Whether an object inside a call has a key that is no plain word."""
    if isinstance(value, dict):
        return any(not re.fullmatch(r"[\w.-]+", k) or odd_key(v) for k, v in value.items())
    return isinstance(value, list) and any(map(odd_key, value))


# What the engine does differently on purpose: a pattern for the formats, the reason, a test for the requests
# and templates that it concerns (None for all), and what to replace in the template's text (None to leave
# the request out).
ON_PURPOSE = [
    ("Gemma4", "what the model said before a call stays before it, as it was generated", before_call, None),
    ("Gemma4", "a key that is no plain word is quoted, so that the call can be read back",
     lambda r, _: any(odd_key(c["function"]["arguments"]) for m in r["messages"] for c in m.get("tool_calls") or []), None),
    ("Granite4", "an argument that would be read back as another type is written as JSON", undeclared, None),
    ("Granite3", "this format has no reasoning here", lambda r, _: r.get("enable_thinking"), None),
    ("Qwen35", "a blank system message has its turn, as with the publisher; some repackaged files leave it out", blank_system, None),
    ("Mistral", "no default system message", no_system, None),
    ("Mistral", "questions in a row become one, as Mistral's own library has them", questions_in_a_row, None),
    ("Mistral", "the space after a mark is the tokenizer's", spaced, (r"(\[INST\]) | (\[/INST\])|(\[AVAILABLE_TOOLS\]) |(\[TOOL_RESULTS\]) |(\[TOOL_CALLS\]) ", r"\1\2\3\4\5")),
    ("Mistral", "an answer ends without blanks, as Mistral's own library writes it", None, (r" +</s>", "</s>")),
    ("Granite4", "the engine has no lower effort for this format", low_effort, None),
    ("Harmony", "every line of a description is a comment, and one without a word is left out", odd_description, None),
    ("Harmony", "a past answer without a word is left out", wordless, None),
    ("Granite3", "the default system message has the blanks of an earlier template (GraniteChatSuite)", no_system, None),
    ("Harmony", "every call of a turn is kept, and a text beside it is an answer", beside_calls, None),
    ("Harmony", "a value that may be null says so", nullable, None),
    ("Harmony", "the arguments of a past call have no blanks between them", called_with, None),
    ("ReasonedChatMl.*lfm3-audio", "a closed thought keeps the model from reasoning unasked", unthinking, (r"(assistant\n)$", r"\1<think></think>")),
    ("Turns.*(phi3:medium|Phi-3-medium)", "a system message opens the first question; the template drops it", lambda r, _: not no_system(r, _), None),
    ("Turns.*(phi3|Phi-3|phi-?4-mini)", "these marks take away the blanks that follow them", None, (r"(<\|(?:system|user|assistant|end)\|>)\s+", r"\1")),
    ("Turns.*phi-?4(?!-mini)", "these marks take away the blanks around them", None, (r"\s*(<\|im_(?:start|sep|end)\|>)\s*", r"\1")),
    ("Turns", "every answer has its mark, and only answers have one", questions_in_a_row, None),
]


def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def refuse(message):
    raise TemplateError(message)


def compiled(template):
    """A template with the settings of transformers' apply_chat_template."""
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    env.globals.update(raise_exception=refuse, strftime_now=lambda form: datetime.datetime.now().strftime(form))
    # This tag only marks what a training step learns from.
    return env.from_string(re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", template))


class Maker:
    """Random requests of the chat completion protocol."""

    def __init__(self, seed):
        self.r = random.Random(seed)

    def chance(self, p):
        return self.r.random() < p

    def text(self):
        return self.r.choice(TEXTS)

    def schema(self, depth=0):
        kind = self.r.choice(["string"] * 3 + ["integer", "number", "boolean", "array", "object", "enum", "either", "types"])
        out = {}
        if self.chance(0.5):
            out["description"] = self.text()
        if kind == "enum":
            out.update(type="string", enum=self.r.sample(["a", "b", "it's", 'x "y"', ""], 2))
        elif kind == "either":
            out["anyOf"] = [{"type": "string"}, {"type": self.r.choice(["null", "integer"])}]
        elif kind == "types":
            out["type"] = ["string", "null"]
        elif kind == "array":
            out["type"] = "array"
            if self.chance(0.8):
                out["items"] = self.schema(depth + 1) if depth < 2 else {"type": "string"}
        elif kind == "object":
            out["type"] = "object"
            if self.chance(0.8):
                out["properties"] = {k: self.schema(depth + 1) if depth < 2 else {"type": "integer"} for k in self.r.sample(["b", "a", "type"], self.r.randint(0, 2))}
            if self.chance(0.3):
                out["required"] = list(out.get("properties", {}))[:1]
        else:
            out["type"] = kind
        if self.chance(0.2):
            out["default"] = self.r.choice(["x", 1, 2.0, True, None, []])
        if self.chance(0.1):
            out["nullable"] = True
        if self.chance(0.1):
            out[self.r.choice(["format", "title", "x-unit"])] = "date"
        if self.chance(0.1) and kind in ("integer", "number"):
            out["minimum"] = 0
        return out

    def tool(self, name):
        function = {"name": name}
        if self.chance(0.9):
            function["description"] = self.text()
        if self.chance(0.9):
            names = self.r.sample(["city", "days", "x", "deep"], self.r.randint(0, 3))
            function["parameters"] = {"type": "object", "properties": {n: self.schema() for n in names}}
            if self.chance(0.6):
                function["parameters"]["required"] = names[: self.r.randint(0, len(names))]
            if self.chance(0.1):
                function["parameters"]["additionalProperties"] = False
        if self.chance(0.05):
            function["strict"] = True
        return {"type": "function", "function": function}

    def call(self, name, number):
        keys = self.r.sample(["city", "days", "x", "deep"], self.r.randint(0, 3))
        return {"id": f"call{number:05d}", "type": "function", "function": {"name": name, "arguments": {k: self.r.choice(VALUES) for k in keys}}}

    def request(self, template):
        """One to three questions; the last one is still to be answered, perhaps after some calls."""
        tools = [self.tool(n) for n in self.r.sample(["look", "send", "read"], self.r.choice([0, 0, 1, 1, 2]))]
        names = [t["function"]["name"] for t in tools]
        messages, made = [], 0
        if self.chance(0.4):
            messages.append({"role": "system", "content": self.text()})
        turns = self.r.randint(1, 3)
        for turn in range(turns):
            messages += [{"role": "user", "content": self.text()} for _ in range(self.r.choice([1, 1, 1, 1, 2]))]
            for _ in range(self.r.randint(0, 2) if names else 0):
                calls = [self.call(self.r.choice(names), made + i) for i in range(self.r.choice([1, 1, 2]))]
                made += len(calls)
                said = {"role": "assistant", "content": self.r.choice(["", "", None, self.text()]), "tool_calls": calls}
                messages.append(self.thought(said))
                messages += [{"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"], "content": self.r.choice(RESULTS)} for c in calls]
            if turn < turns - 1:
                messages.append(self.thought({"role": "assistant", "content": self.text()}))
        out = {"messages": messages}
        if tools:
            out["tools"] = tools
        if switchable(template):
            out["enable_thinking"] = self.chance(0.5)
        if "reasoning_effort" in template and out.get("enable_thinking", True):
            out["reasoning_effort"] = self.r.choice(EFFORTS)
        return out

    def thought(self, message):
        return {**message, "reasoning_content": self.text()} if self.chance(0.4) else message


def switchable(template):
    """Whether a request can turn the reasoning on and off."""
    return bool(re.search(r"\benable_thinking\b|\bif thinking\b|\bthinking is\b", template))


def valid(request, template):
    """Whether a client could have sent it, ending where the model has to answer."""
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages or ("enable_thinking" in request) != switchable(template):
        return False
    waiting = []
    for m in messages:
        if not isinstance(m, dict) or "role" not in m or "content" not in m:
            return False
        if m["role"] == "tool":
            if not waiting or m.get("tool_call_id") != waiting.pop(0) or not isinstance(m["content"], str) or not m.get("name"):
                return False
            continue
        if waiting:
            return False
        calls = m.get("tool_calls")
        if m["role"] == "assistant":
            if calls is not None:
                if not isinstance(calls, list) or not calls:
                    return False
                for c in calls:
                    f = c.get("function") if isinstance(c, dict) else None
                    if not isinstance(f, dict) or not f.get("name") or not isinstance(f.get("arguments"), dict) or c.get("type") != "function" or not c.get("id"):
                        return False
                waiting = [c["id"] for c in calls]
            elif not isinstance(m["content"], str):
                return False
        elif calls is not None or not isinstance(m["content"], str) or m["role"] not in ("system", "user"):
            return False
        if not isinstance(m["content"], (str, type(None))) or not isinstance(m.get("reasoning_content", ""), str):
            return False
    if waiting or messages[-1]["role"] not in ("user", "tool") or not any(m["role"] == "user" for m in messages):
        return False
    tools = request.get("tools", [])
    if not isinstance(tools, list) or ("tools" in request and not tools):
        return False
    for t in tools:
        f = t.get("function") if isinstance(t, dict) else None
        if not isinstance(f, dict) or t.get("type") != "function" or not f.get("name"):
            return False
        p = f.get("parameters")
        if "parameters" in f and (not isinstance(p, dict) or p.get("type") != "object" or not isinstance(p.get("properties"), dict)
                                  or not all(sound(s) for s in p["properties"].values()) or not isinstance(p.get("required", []), list)):
            return False
    return not any("tool_calls" in m for m in messages) or bool(tools)


def sound(schema):
    if not isinstance(schema, dict) or not ("type" in schema or schema.get("anyOf")) or schema.get("type", "string") in ("", "a", []):
        return False
    if "enum" in schema and not schema["enum"]:
        return False
    inner = list(schema.get("properties", {}).values()) if isinstance(schema.get("properties", {}), dict) else [None]
    return all(sound(s) for s in inner + ([schema["items"]] if "items" in schema else []) + list(schema.get("anyOf", [])))


def smaller(node):
    """Every version of a JSON value with one thing less in it."""
    if isinstance(node, dict):
        for k in list(node):
            yield {a: b for a, b in node.items() if a != k}
        for k, v in node.items():
            for s in smaller(v):
                yield {**node, k: s}
    elif isinstance(node, list):
        for i in range(len(node)):
            yield node[:i] + node[i + 1:]
        for i, v in enumerate(node):
            for s in smaller(v):
                yield node[:i] + [s] + node[i + 1:]
    elif isinstance(node, str) and node not in ("a", "", "user", "system", "assistant", "tool", "function", "object", *EFFORTS):
        yield "a"
        if len(node) > 1:
            yield node[: len(node) // 2]
            yield node[len(node) // 2:]
            yield node[1:]
            yield node[:-1]
    elif isinstance(node, bool):
        if node:
            yield False
    elif isinstance(node, (int, float)) and node != 1:
        yield 1


def without_message(request):
    """The request without one exchange, or without one call and its result."""
    messages = request["messages"]
    for i in range(len(messages)):
        for j in range(i + 1, min(len(messages), i + 5) + 1):
            yield {**request, "messages": messages[:i] + messages[j:]}
    for i, m in enumerate(messages):
        for c in m.get("tool_calls", []) if len(m.get("tool_calls") or []) > 1 else []:
            fewer = {**m, "tool_calls": [d for d in m["tool_calls"] if d is not c]}
            yield {**request, "messages": [fewer if n is m else n for n in messages if n.get("tool_call_id") != c["id"]]}


class Checker:
    def __init__(self, command, formats):
        self.probe = subprocess.Popen(command + formats, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        self.formats = [json.loads(self.probe.stdout.readline()) for _ in formats]
        self.refused, self.silent = [collections.Counter() for _ in formats], [collections.Counter() for _ in formats]
        for f in self.formats:
            if "problem" in f:
                f["jinja"] = None
                print(f"== {f['name']}: {f['problem']}")
                continue
            f["format"] = re.split(r"[(@]", f["format"])[0].split(".")[-1].rstrip("$")
            try:
                f["jinja"] = compiled(f["template"])
            except TemplateSyntaxError as problem:
                f["jinja"] = None
                print(f"== {f['name']}: no Jinja template ({problem})")

    def published(self, number, request):
        """The prompt of the model's own template, or None where it refuses the conversation."""
        f = self.formats[number]
        in_parts = "['content'][0]['type']" in f["template"]
        messages = []
        for m in request["messages"]:
            m = dict(m)
            if "reasoning_content" in m:
                m["thinking"] = m["reasoning"] = m["reasoning_content"]
            # What a tool gave stays a text, as clients send it.
            if in_parts and m["content"] is not None and m["role"] != "tool":
                m["content"] = [{"type": "text", "text": m["content"]}]
            messages.append(m)
        switches = {k: request["enable_thinking"] for k in ("enable_thinking", "thinking") if "enable_thinking" in request}
        changes = [change for kinds, _, concerns, change in ON_PURPOSE
                   if re.match(kinds, f"{f['format']} {f['name']}") and (concerns is None or concerns(request, f["template"]))]
        if None in changes:
            return None
        effort = {"reasoning_effort": request["reasoning_effort"]} if "reasoning_effort" in request else {}
        def written(turns):
            return f["jinja"].render(messages=turns, tools=request.get("tools"), add_generation_prompt=True, bos_token=f["bos"] or "", eos_token=f["eos"] or "",
                                     **switches, **effort)
        try:
            text = written(messages)
            if any(m["content"] is None for m in messages):
                if text.count("None") > written([{**m, "content": m["content"] or ""} for m in messages]).count("None"):
                    raise TemplateError("writes None where a message has no text")
            for change in changes:
                text = re.sub(*change, text)
            return text
        except (TemplateError, TypeError, ValueError, AttributeError, KeyError) as problem:
            self.silent[number][str(problem)[:100]] += 1
            return None

    def differences(self, number, requests):
        """For each request, None where both agree or one refuses, else both texts and the ids."""
        theirs = [self.published(number, r) for r in requests]
        asked = [i for i, t in enumerate(theirs) if t is not None]
        out = [None] * len(requests)
        lines = []
        for i in asked:
            r = json.loads(json.dumps(requests[i]))
            for m in r["messages"]:
                for c in m.get("tool_calls") or []:
                    c["function"]["arguments"] = json.dumps(c["function"]["arguments"], ensure_ascii=False)
            lines.append(json.dumps({"format": number, "request": json.dumps(r, ensure_ascii=False), "expected": theirs[i]}) + "\n")
        # Written beside the reading: a pipe holds only a few dozen conversations.
        writer = threading.Thread(target=lambda: (self.probe.stdin.writelines(lines), self.probe.stdin.flush()))
        writer.start()
        bos = self.formats[number]["bos"] or ""
        for i in asked:
            answer = json.loads(self.probe.stdout.readline())
            if "refused" in answer:
                self.refused[number][answer["refused"][:160]] += 1
            else:
                own, published = answer["text"].removeprefix(bos), theirs[i].removeprefix(bos)
                if own != published or "ids" in answer:
                    out[i] = (own, published, answer.get("ids"))
        writer.join()
        return out

    def smallest(self, number, request):
        found = self.differences(number, [request])[0]
        while True:
            options, seen = [], set()
            for o in [*without_message(request), *smaller(request)]:
                key = json.dumps(o, ensure_ascii=False)
                if key not in seen and valid(o, self.formats[number]["template"]):
                    seen.add(key)
                    options.append(o)
            options.sort(key=lambda o: len(json.dumps(o)))
            for start in range(0, len(options), 64):
                results = self.differences(number, options[start:start + 64])
                hit = next((i for i, d in enumerate(results) if d), None)
                if hit is not None:
                    request, found = options[start + hit], results[hit]
                    break
            else:
                return request, found


def around(own, published):
    at = next((i for i, (a, b) in enumerate(zip(own, published)) if a != b), min(len(own), len(published)))
    end = next((i for i, (a, b) in enumerate(zip(own[at:][::-1], published[at:][::-1])) if a != b), min(len(own), len(published)) - at)
    cut = lambda text: text[max(0, at - 25):len(text) - end + 15]
    return cut(own), cut(published), own[at:len(own) - end], published[at:len(published) - end]


def renumbered(request):
    """The request with its calls numbered from zero, so that equal cases look equal."""
    text, ids = json.dumps(request), {}
    return json.loads(re.sub(r'"call\d+"', lambda m: ids.setdefault(m[0], f'"call{len(ids):05d}"'), text))


def main():
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("--cases", type=int, default=400)
    options.add_argument("--seed", type=int, default=1)
    options.add_argument("--show", type=int, default=8, help="how many smallest cases to print for each model")
    options.add_argument("--shrink", type=int, default=40, help="how many differing conversations to make smaller for each model")
    options.add_argument("--classes", help="class path of the compiled test tree, instead of target/cpu-expert-classpath")
    options.add_argument("--published", action="store_true", help="also the templates that the repository holds")
    options.add_argument("model", nargs="*")
    a = options.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        return compare(a, a.model + (published(pathlib.Path(folder)) if a.published else []))


def published(folder):
    """The templates of src/test/resources, each in a file of its own."""
    resources = ROOT / "src/test/resources"
    for name, f in json.loads((resources / "published-templates.json").read_text())["files"].items():
        start = START if "<｜User｜>" in f["template"] else ""
        (folder / f"{name}.json").write_text(json.dumps({**{k: f[k] for k in ("architecture", "template")}, "bos": start, "eos": ""}))
    return [str(p) for p in sorted([*folder.glob("*.json"), *(resources / "templates").glob("*.json")])]


def compare(a, models):
    classes = a.classes or (ROOT / "target/cpu-expert-classpath").read_text()
    command = ["java", "-Xmx2g", "--add-modules=jdk.incubator.vector", "--enable-native-access=ALL-UNNAMED", "-cp", classes, "scallama.tokenizer.TemplateProbe"]
    check = Checker(command, models)
    differing = 0
    for number, f in enumerate(check.formats):
        if not f["jinja"]:
            continue
        maker = Maker(a.seed)
        requests = [maker.request(f["template"]) for _ in range(a.cases)]
        assert all(valid(r, f["template"]) for r in requests)
        found = check.differences(number, requests)
        wrong = [r for r, d in zip(requests, found) if d]
        print(f"== {f['name']} ({f['format']}): {len(requests)} conversations, {len(wrong)} differ", flush=True)
        for who, reasons in (("template", check.silent[number]), ("engine", check.refused[number])):
            for reason, count in reasons.most_common():
                print(f"  the {who} refuses {count}: {reason}")
        differing += len(wrong)
        kinds = {}
        for r in wrong[:a.shrink]:
            small, (own, published, ids) = check.smallest(number, renumbered(r))
            texts = around(own, published) if own != published else ("ids " + "|".join(ids["own"]), "ids " + "|".join(ids["published"]))
            kinds.setdefault(texts[2:] or texts, []).append((json.dumps(small, ensure_ascii=False), texts))
        for found in sorted(kinds.values(), key=len, reverse=True)[:a.show]:
            text, texts = min(found, key=lambda f: len(f[0]))
            print(f"  {len(found)} x {text}\n      engine   {texts[0]!r}\n      template {texts[1]!r}")
    check.probe.stdin.close()
    check.probe.wait()
    return 1 if differing else 0


if __name__ == "__main__":
    sys.exit(main())
