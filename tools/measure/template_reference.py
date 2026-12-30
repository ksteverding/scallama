#!/usr/bin/env python3
"""Prompts that publishers' own chat templates write, which PublishedTemplatesSuite holds the engine to.

Writes src/test/resources/published-templates.json. Needs jinja2 and fetches the templates from Hugging Face:
  python3 tools/measure/template_reference.py
"""
import json, pathlib, urllib.error, urllib.request

from template_check import compiled

# The licence of each is Apache-2.0 or MIT. Qwen3 has the same template in all sizes, and so do the Instruct
# releases of July 2025 (4B, 30B, 235B) with Qwen3-Next, and those of Qwen3-VL.
SOURCES = {
    "Qwen2.5 7B": ("qwen2", "Apache-2.0", "Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    "Qwen3 14B": ("qwen3", "Apache-2.0", "Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"),
    "Qwen3 30B Instruct": ("qwen3moe", "Apache-2.0", "Qwen/Qwen3-30B-A3B-Instruct-2507", "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe"),
    "Qwen3-VL 4B Instruct": ("qwen3vl", "Apache-2.0", "Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17"),
    "Qwen3.5 9B": ("qwen35", "Apache-2.0", "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
    "Qwen3.6 27B": ("qwen35", "Apache-2.0", "Qwen/Qwen3.6-27B", "1cda14dd71a3f47115850eb790f416f165da1cb5"),
    "Qwen3.8 27B": ("qwen35", "Apache-2.0", "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"),
    "Ornith 1.5 9B": ("qwen35", "MIT", "ornith-ai/Ornith-1.5-9B", "489cb97981b8654bcfcf30ce1f94ed1b62e07b53"),
    "Ornith 1.5 35B": ("qwen35moe", "MIT", "ornith-ai/Ornith-1.5-35B-A3B", "10fbf86fed7ecee4a061f8b499a618f46001cac1"),
    "DeepSeek R1 0528 8B": ("qwen3", "MIT", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "6e8885a6ff5c1dc5201574c8fd700323f23c25fa"),
}
# The engine offers no tools to these.
WORDS_ONLY = {"Qwen2.5 7B", "DeepSeek R1 0528 8B"}
# DeepSeek's start token. The other templates write none.
START = "<｜begin▁of▁sentence｜>"


def turn(role, content, **more):
    return {"role": role, "content": content, **more}


def call(name, **arguments):
    return {"type": "function", "function": {"name": name, "arguments": arguments}}


def thoughts(text):
    return {"reasoning_content": text}


WEATHER = {"type": "function", "function": {
    "name": "weather", "description": "The weather in a city, e.g. \"Zürich\" <today>.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
CLOCK = {"type": "function", "function": {"name": "clock", "parameters": {"type": "object", "properties": {}}}}
BRIEF, ASK, HI, AGAIN = turn("system", " Be brief.\n"), turn("user", "What is the weather in Bern?"), turn("user", " Hi\n"), turn("user", "Again")
STEPS = [ASK, turn("assistant", "", tool_calls=[call("clock")], **thoughts("\nThe time first. ")), turn("tool", " 12:30\n"),
         turn("assistant", "I'll look.\n", tool_calls=[call("weather", city="Bern", days=2), call("clock")]), turn("tool", "Sunny, 21 °C"), turn("tool", "12:31")]
EVERY = {"text": " a\n\"b\" <c> ", "whole": 3, "part": 2.5, "yes": True, "none": None, "list": ["a", 1, None], "more": {"b": False, "a": "é"}}
OLD = [HI, turn("assistant", "\n Hello. \n", **thoughts("Greet.\n")), AGAIN, turn("assistant", "Hello again."), HI]

# `thinking` is what a request can ask for in a template that has a switch.
CASES = {
    "question": {"messages": [HI], "thinking": True},
    "question without thinking": {"messages": [HI], "thinking": False},
    "system message": {"messages": [BRIEF, HI], "thinking": True},
    "blank system message": {"messages": [turn("system", " "), HI], "thinking": False},
    "past answers": {"messages": [BRIEF, *OLD], "thinking": True},
    "past answers without thinking": {"messages": OLD, "thinking": False},
    "past answer with a tag for thoughts": {"messages": [HI, turn("assistant", "\n\n<think>\nA tag.\n</think>\n\nHello. \n"), AGAIN], "thinking": True},
    "low effort": {"messages": [HI], "thinking": True, "effort": "low"},
    "medium effort": {"messages": [BRIEF, HI], "thinking": True, "effort": "medium"},
    "tools": {"messages": [BRIEF, ASK], "tools": [WEATHER, CLOCK], "thinking": True},
    "steps with tools": {"messages": STEPS, "tools": [CLOCK], "thinking": True},
    "steps with tools, then a question": {"messages": [BRIEF, *STEPS, turn("assistant", "It is sunny."), HI], "tools": [CLOCK], "thinking": False},
    "every kind of argument": {"messages": [HI, turn("assistant", "", tool_calls=[call("clock", **EVERY)]), turn("tool", "")], "tools": [CLOCK], "thinking": False},
    "results in a user message": {"messages": [ASK, turn("assistant", "I'll look.", **thoughts("Ask.")), turn("user", "<tool_response>\nSunny\n</tool_response>")], "thinking": True},
}


def reference(name, architecture, licence, repo, revision):
    # Where both exist, transformers takes the first.
    url = f"https://huggingface.co/{repo}/resolve/{revision}/chat_template.jinja"
    try:
        with urllib.request.urlopen(url) as reply:
            template = reply.read().decode()
    except urllib.error.HTTPError:
        url = url.replace("chat_template.jinja", "tokenizer_config.json")
        with urllib.request.urlopen(url) as reply:
            template = json.load(reply)["chat_template"]
    render = compiled(template).render
    def prompt(case):
        effort = {"reasoning_effort": case["effort"]} if "effort" in case else {}
        return render(messages=case["messages"], tools=case.get("tools"), enable_thinking=case["thinking"], add_generation_prompt=True, bos_token=START, **effort)
    return {"architecture": architecture, "source": url, "licence": licence, "template": template,
            "prompts": {label: prompt(case) for label, case in CASES.items() if "tools" not in case or name not in WORDS_ONLY}}


if __name__ == "__main__":
    target = pathlib.Path(__file__).resolve().parents[2] / "src/test/resources/published-templates.json"
    result = {"cases": CASES, "files": {name: reference(name, *source) for name, source in SOURCES.items()}}
    target.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
