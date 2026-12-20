#!/usr/bin/env python3
"""Reference token ids of Microsoft's own tokenizers and chat templates for a few conversations, per Phi checkpoint."""
#
# Writes src/test/resources/phi/reference.json, which PhiReferenceSuite holds the engine to.
# Needs the transformers library in an environment of its own, and fetches each checkpoint's
# tokenizer files (not its weights) from Hugging Face:
#   python3 -m venv /tmp/phi && /tmp/phi/bin/pip install transformers==4.57.1 jinja2 sentencepiece protobuf
#   /tmp/phi/bin/python tools/measure/phi_reference.py
import json, os
from transformers import AutoTokenizer

REPOS = {
    "phi3-mini": "microsoft/Phi-3-mini-4k-instruct",
    "phi3-medium": "microsoft/Phi-3-medium-4k-instruct",
    "phi4-mini": "microsoft/Phi-4-mini-instruct",
    "phi4": "microsoft/phi-4",
}
S, U, A = "system", "user", "assistant"
CASES = {
    "user": [(U, "Why is the sky blue?")],
    "system-user": [(S, "You answer in one sentence."), (U, "Why is the sky blue?")],
    "turns": [(U, "My name is Ada."), (A, "Hello, Ada."), (U, "What is my name?")],
    "system-turns": [(S, "You answer in one sentence."), (U, "My name is Ada."), (A, "Hello, Ada."), (U, "What is my name?")],
    "lines": [(U, "First line.\n\nSecond paragraph:\n  indented\n")],
    "umlaut": [(U, "Übersetze: Der Zug fährt um 7:45 ab. 東京")],
    "marks-as-text": [(U, "What does <|end|> mean in a prompt, and <|im_end|>?")],
    "long-turns": [(S, "Be brief."), (U, "One"), (A, "1"), (U, "Two"), (A, "2"), (U, "Three")],
    # Histories a careful client does not send and a real one does.
    "adjacent-users": [(U, "First part."), (U, "Second part.")],
    "late-system": [(U, "One"), (S, "Be brief."), (U, "Two")],
    "two-systems": [(S, "Be brief."), (S, "Be kind."), (U, "Hi")],
    "empty-system": [(S, ""), (U, "Hi")],
    "system-only": [(S, "Be brief.")],
    "spaces": [(U, "  One  "), (A, " 1  "), (U, "Two\n")],
    "adjacent-assistants": [(U, "One"), (A, "1"), (A, "uno"), (U, "Two")],
    "empty-user": [(U, "")],
    "starts-lower": [(U, "hello there"), (A, "hi"), (U, "ok")],
}
out = {}
for name, repo in REPOS.items():
    tok = AutoTokenizer.from_pretrained(repo)
    cases = {}
    for case, turns in CASES.items():
        messages = [{"role": r, "content": c} for r, c in turns]
        try:
            text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            ids = tok(text, add_special_tokens=False)["input_ids"]
            cases[case] = {"messages": turns, "ids": ids, "text": text, "pieces": tok.convert_ids_to_tokens(ids)[:48]}
        except Exception as e:
            cases[case] = {"messages": turns, "error": type(e).__name__ + ": " + str(e)[:120]}
    out[name] = {"repo": repo, "template": tok.chat_template, "cases": cases}
target = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "test", "resources", "phi", "reference.json")
os.makedirs(os.path.dirname(target), exist_ok=True)
json.dump(out, open(target, "w"), ensure_ascii=False, separators=(",", ":"))
for name in out:
    for case in ("system-turns", "spaces", "system-only"):
        c = out[name]["cases"][case]
        print(name, case, c.get("error") or (len(c["ids"]), c["pieces"][:40]))
