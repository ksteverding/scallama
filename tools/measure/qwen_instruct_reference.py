#!/usr/bin/env python3
"""Reference prompts of the Qwen3 Instruct releases, written by the publisher's own chat templates.

Writes src/test/resources/qwen3-instruct/reference.json, which Qwen3InstructSuite holds the engine to.
Needs jinja2 and fetches two tokenizer_config.json files (Apache License 2.0) from Hugging Face:
  python3 tools/measure/qwen_instruct_reference.py
"""
import json, pathlib, urllib.request
from jinja2.sandbox import ImmutableSandboxedEnvironment

# The text releases of July 2025 (4B, 30B, 235B) and Qwen3-Next Instruct have the same template,
# and so do the Instruct releases of Qwen3-VL.
SOURCES = {
    "text": ("Qwen/Qwen3-30B-A3B-Instruct-2507", "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe"),
    "vision": ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17"),
}

def turn(role, content, **more):
    return {"role": role, "content": content, **more}

def call(name, **arguments):
    return {"type": "function", "function": {"name": name, "arguments": arguments}}

WEATHER = {"type": "function", "function": {
    "name": "weather", "description": "The weather in a city, e.g. \"Zürich\" <today>.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
CLOCK = {"type": "function", "function": {"name": "clock", "parameters": {"type": "object", "properties": {}}}}
BRIEF, ASK = turn("system", "Be brief."), turn("user", "What is the weather in Bern?")
CALLS = turn("assistant", "I'll look.", tool_calls=[call("weather", city="Bern", days=2), call("clock")])
CASES = {
    "question": {"messages": [turn("user", " Hi\n")]},
    "system": {"messages": [BRIEF, ASK]},
    "turns": {"messages": [BRIEF, turn("user", "Hi"), turn("assistant", "Hello."), turn("user", "Again")]},
    "tools": {"messages": [BRIEF, ASK], "tools": [WEATHER, CLOCK]},
    "tools alone": {"messages": [ASK], "tools": [CLOCK]},
    "calls": {"messages": [BRIEF, ASK, CALLS, turn("tool", "Sunny, 21 °C"), turn("tool", "12:30")], "tools": [WEATHER, CLOCK]},
    "a call without words": {"messages": [ASK, turn("assistant", "", tool_calls=[call("weather", city="Bern")]),
                                          turn("tool", "Sunny"), turn("assistant", "It is sunny."), turn("user", "Thanks")], "tools": [WEATHER]},
    "past answers stay as they are": {"messages": [turn("user", "Hi"), turn("assistant", "\n\n<think>\nA tag.\n</think>\n\nHello. \n"), turn("user", "Again")]},
    "thoughts of another model": {"messages": [turn("user", "Hi"), turn("assistant", "\nHello.", reasoning_content="Greet."), turn("user", "Again")]},
}

# The settings of transformers' apply_chat_template.
templates = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
templates.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)

def reference(repo, revision):
    url = f"https://huggingface.co/{repo}/resolve/{revision}/tokenizer_config.json"
    with urllib.request.urlopen(url) as reply:
        template = json.load(reply)["chat_template"]
    render = templates.from_string(template).render
    return {"source": url, "licence": "Apache-2.0", "template": template,
            "prompts": {name: render(**case, add_generation_prompt=True) for name, case in CASES.items()}}

target = pathlib.Path(__file__).resolve().parents[2] / "src/test/resources/qwen3-instruct/reference.json"
target.parent.mkdir(parents=True, exist_ok=True)
result = {"cases": CASES, "families": {name: reference(*source) for name, source in SOURCES.items()}}
target.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
