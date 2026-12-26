#!/usr/bin/env python3
"""Reference renderings of Inkling 2's own chat template for a few conversations."""
#
# Writes src/test/resources/inkling2/chat-reference.json, which Inkling2TemplateSuite holds the engine to.
# The template is the one a model file carries (tokenizer.chat_template), rendered the way the transformers
# library renders a chat template: Jinja2 in a sandbox, with its tojson filter, raise_exception and the
# generation tag. Needs jinja2:
#   python3 tools/measure/inkling2_reference.py MODEL.gguf     (or a text file that holds the template)
import json, os, struct, sys
import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment


def template_of(path):
    """The chat template of a GGUF file, or the text of any other file."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            f.seek(0)
            return f.read().decode("utf-8")
        _version, _tensors, entries = struct.unpack("<IQQ", f.read(20))
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def text():
            return f.read(struct.unpack("<Q", f.read(8))[0])

        def skip(kind):
            if kind == 8:
                text()
            elif kind == 9:
                of, count = struct.unpack("<IQ", f.read(12))
                if of in sizes:
                    f.seek(sizes[of] * count, 1)
                else:
                    for _ in range(count):
                        skip(of)
            else:
                f.seek(sizes[kind], 1)

        for _ in range(entries):
            key, kind = text().decode("utf-8"), struct.unpack("<I", f.read(4))[0]
            if key == "tokenizer.chat_template":
                return text().decode("utf-8")
            skip(kind)
    raise SystemExit(f"{path} carries no chat template")


class Generation(Extension):
    """The tag around what the model wrote, which marks it for training and changes no text."""
    tags = {"generation"}

    def parse(self, parser):
        line = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_through"), [], [], body).set_lineno(line)

    def _through(self, caller):
        return caller()


def fail(message):
    raise jinja2.exceptions.TemplateError(message)


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


S, U, A, T = "system", "user", "assistant", "tool"


def said(role, content, **more):
    return {"role": role, "content": content, **more}


def call(name, arguments, id):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "The weather in a city, now.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "Its name"}, "unit": {"type": "string", "enum": ["C", "F"]}},
                          "required": ["city"]}}}
CLOCK = {"type": "function", "function": {"name": "clock", "parameters": {"type": "object", "properties": {}}}}
BARE = {"name": "Zähler", "description": "Zählt bis n – «genau».", "parameters": {"type": "object", "properties": {"n": {"type": "integer", "minimum": 0}, "Schritt": {"type": "number"}}}}
ASKED = [said(U, "What is the weather in Oslo and in Rome?")]
CALLED = ASKED + [said(A, "", tool_calls=[call("get_weather", {"unit": "C", "city": "Oslo"}, "c1"), call("get_weather", {"city": "Rome"}, "c2")])]
ANSWERED = CALLED + [said(T, "{\"temperature\": -3}", tool_call_id="c1"), said(T, "{\"temperature\": 19}", tool_call_id="c2")]

# name: (messages, tools, reasoning effort; None where a request says none)
CASES = {
    "user": ([said(U, "Why is the sky blue?")], None, None),
    "system-user": ([said(S, "You answer in one sentence."), said(U, "Why is the sky blue?")], None, None),
    "turns": ([said(U, "My name is Ada."), said(A, "Hello, Ada."), said(U, "What is my name?")], None, None),
    "system-turns": ([said(S, "You answer in one sentence."), said(U, "My name is Ada."), said(A, "Hello, Ada."), said(U, "What is my name?")], None, None),
    "lines": ([said(U, "First line.\n\nSecond paragraph:\n  indented\n")], None, None),
    "umlaut": ([said(U, "Übersetze: Der Zug fährt um 7:45 ab. 東京")], None, None),
    "adjacent-users": ([said(U, "First part."), said(U, "Second part.")], None, None),
    "late-system": ([said(U, "One"), said(S, "Be brief."), said(U, "Two")], None, None),
    "two-systems": ([said(S, "Be brief."), said(S, "Be kind."), said(U, "Hi")], None, None),
    "empty-system": ([said(S, ""), said(U, "Hi")], None, None),
    "system-only": ([said(S, "Be brief.")], None, None),
    "nothing": ([], None, None),
    "spaces": ([said(U, "  One  "), said(A, " 1  "), said(U, "Two\n")], None, None),
    "adjacent-assistants": ([said(U, "One"), said(A, "1"), said(A, "uno"), said(U, "Two")], None, None),
    "empty-user": ([said(U, "")], None, None),
    "empty-assistant": ([said(U, "One"), said(A, ""), said(U, "Two")], None, None),
    "ends-with-assistant": ([said(U, "One"), said(A, "1")], None, None),
    **{f"effort-{effort}": ([said(S, "Be brief."), said(U, "Why is the sky blue?")], None, effort) for effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max")},
    "reasoned": ([said(U, "What is 17 * 23?"), said(A, "391", reasoning_content="17 * 23 = 17 * 20 + 17 * 3 = 340 + 51 = 391."), said(U, "And 18 * 23?")], None, "high"),
    "reasoned-empty-answer": ([said(U, "Think."), said(A, "", reasoning_content="Thinking."), said(U, "Well?")], None, "low"),
    "tools": (ASKED, [WEATHER, CLOCK], None),
    "tools-system": ([said(S, "Be brief.")] + ASKED, [WEATHER], "medium"),
    "tool-bare": ([said(U, "Zähle bis drei.")], [BARE], None),
    "called": (CALLED, [WEATHER], None),
    "answered": (ANSWERED, [WEATHER], None),
    "answered-on": (ANSWERED + [said(A, "Oslo: -3 °C. Rome: 19 °C."), said(U, "Thanks. And the time?")], [WEATHER, CLOCK], None),
    "said-and-called": (ASKED + [said(A, "I will look it up.", reasoning_content="Two cities, two calls.", tool_calls=[call("get_weather", {"city": "Oslo"}, "c1")]),
                                 said(T, "-3", tool_call_id="c1")], [WEATHER], "high"),
    "call-without-arguments": ([said(U, "What time is it?"), said(A, "", tool_calls=[call("clock", {}, "c1")]), said(T, "12:00", tool_call_id="c1")], [CLOCK], None),
    "call-values": ([said(U, "Go."), said(A, "", tool_calls=[call("Zähler", {"n": 3, "Schritt": 0.5, "b": True, "a": None, "Z": [1, 2.0, "drei"], "o": {"y": 1, "x": {"k": "v w"}}, "s": "a \"b\"\n<|end_message|>"}, "c1")])],
                    [BARE], None),
    "tool-named": ([said(U, "What time is it?"), said(A, "", tool_calls=[call("clock", {}, "c1")]), said(T, "12:00", name="clock")], [CLOCK], None),
    "tool-alone": ([said(U, "Go."), said(T, "12:00")], [CLOCK], None),
    "marks-as-text": ([said(U, "What does <|end_message|> mean in a prompt, and <|message_model|>?")], None, None),
}

environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, jinja2.ext.loopcontrols])
environment.filters["tojson"] = tojson
environment.globals["raise_exception"] = fail
template = environment.from_string(template_of(sys.argv[1]))
cases = {}
for name, (messages, tools, effort) in CASES.items():
    case = {"messages": messages, **({"tools": tools} if tools else {}), **({"effort": effort} if effort else {})}
    try:
        case["text"] = template.render(messages=messages, tools=tools, add_generation_prompt=True, **({"reasoning_effort": effort} if effort else {}))
    except jinja2.exceptions.TemplateError as error:
        case["error"] = str(error)
    cases[name] = case
target = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "test", "resources", "inkling2", "chat-reference.json")
with open(target, "w") as out:
    json.dump({"cases": cases}, out, ensure_ascii=False, indent=1)
    out.write("\n")
for name in ("system-turns", "effort-none", "answered", "call-values"):
    print(name, repr(cases[name].get("text") or cases[name].get("error")))
