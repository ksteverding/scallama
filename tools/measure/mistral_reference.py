#!/usr/bin/env python3
"""Reference token ids of Mistral's own tokenizer library for a few conversations, per tokenizer generation."""
#
# Writes src/test/resources/mistral/reference.json, which MistralReferenceSuite holds the
# engine to. Needs Mistral's library with its SentencePiece part, in an environment of its own:
#   uv venv /tmp/mistral && uv pip install --python /tmp/mistral/bin/python "mistral-common[sentencepiece]==1.13.1"
#   /tmp/mistral/bin/python tools/measure/mistral_reference.py
# The library ships V1 for Mistral 7B v0.1/v0.2 and Mixtral 8x7B, V3 for Mistral 7B v0.3,
# Mixtral 8x22B, Small 22B and Codestral, tekken_240718 for NeMo and V7 for Mistral Large 2411.
import json, os, glob, sys
import mistral_common
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.messages import UserMessage, AssistantMessage, SystemMessage

data = os.path.join(os.path.dirname(mistral_common.__file__), "data")
FILES = {"v1": "tokenizer.model.v1", "v3": "mistral_instruct_tokenizer_240323.model.v3", "v3-tekken": "tekken_240718.json", "v7": "mistral_instruct_tokenizer_241114.model.v7"}
S, U, A, P = "system", "user", "assistant", "prefill"  # prefill: a last assistant message to be continued
CASES = {
    "user": [(U, "Why is the sky blue?")],
    "system-user": [(S, "You answer in one sentence."), (U, "Why is the sky blue?")],
    "turns": [(U, "My name is Ada."), (A, "Hello, Ada."), (U, "What is my name?")],
    "system-turns": [(S, "You answer in one sentence."), (U, "My name is Ada."), (A, "Hello, Ada."), (U, "What is my name?")],
    "lines": [(U, "First line.\n\nSecond paragraph:\n  indented\n")],
    "umlaut": [(U, "Übersetze: Der Zug fährt um 7:45 ab. 東京")],
    "tags-as-text": [(U, "What does [/INST] mean in a prompt, and </s>?")],
    "long-turns": [(S, "Be brief."), (U, "One"), (A, "1"), (U, "Two"), (A, "2"), (U, "Three")],
    # What the library does to a history before it writes it (protocol/instruct/normalize.py).
    "adjacent-users": [(U, "First part."), (U, "Second part.")],
    "late-system": [(U, "One"), (S, "Be brief."), (U, "Two")],
    "two-systems": [(S, "Be brief."), (S, "Be kind."), (U, "Hi")],
    "empty-system": [(S, ""), (U, "Hi")],
    "system-only": [(S, "Be brief.")],
    "assistant-spaces": [(U, "One"), (A, " 1  "), (U, "Two")],
    "adjacent-assistants": [(U, "One"), (A, "1"), (A, "uno"), (U, "Two")],
    "empty-user": [(U, "")],
    "prefill": [(U, "Count to three."), (P, "One, two")],
}
def msg(role, text):
    if role == P: return AssistantMessage(content=text, prefix=True)
    return {S: SystemMessage, U: UserMessage, A: AssistantMessage}[role](content=text)
out = {}
for name, f in FILES.items():
    tok = MistralTokenizer.from_file(os.path.join(data, f))
    cases = {}
    for case, turns in CASES.items():
        try:
            t = tok.encode_chat_completion(ChatCompletionRequest(messages=[msg(r, c) for r, c in turns]))
            cases[case] = {"messages": turns, "ids": t.tokens, "text": t.text}
        except Exception as e:
            cases[case] = {"messages": turns, "error": type(e).__name__ + ": " + str(e)[:120]}
    out[name] = cases
target = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "test", "resources", "mistral", "reference.json")
json.dump(out, open(target, "w"), ensure_ascii=False, separators=(",", ":"))
for name in out:
    for case in ("system-turns", "tags-as-text"):
        c = out[name][case]
        print(name, case, c.get("error") or (len(c["ids"]), c["ids"][:14], repr(c["text"])[:230]))
