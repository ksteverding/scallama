#!/usr/bin/env python3
"""Tries models from the local Ollama store in scallama and compares with Ollama itself.

For every model named on the command line (default: all local ones) it reports

  - what the file is: architecture, tokenizer, tensor formats;
  - whether scallama loads it and continues a plain text, and whether the greedy
    continuation is the one Ollama gives for the same text;
  - the same for one chat turn, with the number of prompt tokens on both sides. (Ollama's
    count includes whatever its own model file adds, a default system prompt for example, so
    a difference there is a hint to look, not an error.)
  - for a decision model, in place of both: whether the probabilities it gives for three
    questions about a state are those Ollama gives.

One engine runs at a time; Ollama is told to unload a model before scallama loads it.

    tools/model_survey.py                      # all local models
    tools/model_survey.py mistral:7b phi4-mini
"""
import json, os, re, subprocess, sys, tempfile, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
TEXT = "The three primary colors are red,"
QUESTION = "Name the capital of France in one word."
TOKENS = 16
DECISION = {
    "state": "Returns are allowed within 30 days. This item was bought 12 days ago. It arrived undamaged.",
    "questions": {
        "eligible": {"type": "noul", "instructions": "Is this item within the store return window?"},
        "department": {"type": "choice", "instructions": "Which department should handle this request?",
                       "criteria": {"returns": "Returns and refunds", "technical": "Technical support", "billing": "Billing questions"}},
        "damage": {"type": "score", "instructions": "How damaged is the item?", "criteria": ["Undamaged", "Minor damage", "Destroyed"]},
    },
}
CLOSE = 0.03  # probabilities this near to each other count as the same


def post(path, body, timeout=600):
    request = urllib.request.Request(OLLAMA + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=timeout))


def local_models():
    return [m["name"] for m in json.load(urllib.request.urlopen(OLLAMA + "/api/tags", timeout=30))["models"]]


def scallama(*args, timeout=300):
    """Output and the last line of the error stream of one run."""
    try:
        run = subprocess.run([ROOT + "/bin/scallama", *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "timed out"
    errors = [line for line in run.stderr.strip().splitlines() if line.strip()]
    return (run.stdout if run.returncode == 0 else None), (errors[-1] if errors else "")


def describe(model):
    out, error = scallama("inspect", "--model", model, timeout=120)
    if out is None:
        return {"error": error}
    def value(key):
        found = re.search(rf"^\s*{re.escape(key)} = (.*)$", out, re.M)
        return found.group(1).strip().strip('"') if found else None
    arch = value("general.architecture")
    types = re.search(r"^tensors by type: (.*)$", out, re.M)
    return {
        "architecture": arch,
        "tokenizer": f'{value("tokenizer.ggml.model")}/{value("tokenizer.ggml.pre")}',
        "tensors": types.group(1) if types else "?",
        "pooling": value(f"{arch}.pooling_type"),
        "decision": value(f"{arch}.decision.type"),
        "template": value("tokenizer.chat_template") is not None,
    }


def same_start(a, b):
    """Whether two continuations begin alike. Only the beginning is compared: with weights and
    activations rounded differently in the two engines, a near-tie a few tokens in may fall the
    other way without anything being wrong."""
    # Whitespace and a stray end of reasoning are shown differently by the two.
    a, b = (re.sub(r"</think>|\s+", "", text) for text in (a, b))
    n = min(len(a), len(b), 12)
    return n > 0 and a[:n] == b[:n]


def numbers(answers):
    """Every probability of the answers to DECISION, in a fixed order."""
    keys = {"department": DECISION["questions"]["department"]["criteria"], "damage": range(3)}
    return [answers["eligible"]["noul"]] + [answers[q]["probabilities"][str(key)] for q in keys for key in keys[q]]


def decisions(model):
    """Compares the answers to DECISION on both sides."""
    try:
        theirs = post("/v1/systemone", {**DECISION, "model": model, "keep_alive": 0})["answers"]
    except Exception as e:
        print(f"   Ollama fails: {e}")
        theirs = None
    subprocess.run(["ollama", "stop", model], capture_output=True)
    with tempfile.NamedTemporaryFile("w", suffix=".json") as request:
        json.dump(DECISION, request)
        request.flush()
        out, error = scallama("decide", "--model", model, "--request", request.name)
    if out is None:
        print(f"   scallama: {error}")
        return "fails"
    ours = numbers(json.loads(out))
    print("   decisions: ours   " + " ".join(f"{p:.3f}" for p in ours))
    if theirs is None:
        return "decides, not compared"
    print("              Ollama " + " ".join(f"{p:.3f}" for p in numbers(theirs)))
    return "decides" if all(abs(a - b) <= CLOSE for a, b in zip(ours, numbers(theirs))) else "differs"


def survey(model):
    print(f"== {model}")
    about = describe(model)
    if "error" in about:
        print(f"   cannot read the file: {about['error']}")
        return "unreadable"
    print(f"   {about['architecture']}, tokenizer {about['tokenizer']}, {about['tensors']}" + (f", pooling {about['pooling']}" if about["pooling"] else ""))
    if about["decision"]:
        print(f"   a decision model of kind {about['decision']}")
        return decisions(model)
    if about["pooling"]:
        print("   an embedding model: not a generator")
        return "embedding"

    # Ollama first, then unloaded, so that the two never hold the GPU together.
    # Without the penalties a model file may set: scallama has none.
    options = {"temperature": 0, "num_predict": TOKENS, "repeat_penalty": 1.0, "presence_penalty": 0, "frequency_penalty": 0}
    def ollama(path, body):
        try:
            return post(path, body)
        except Exception as e:
            return {"failed": str(e)}
    plain = ollama("/api/generate", {"model": model, "prompt": TEXT, "raw": True, "stream": False, "options": options})
    turn = {"model": model, "messages": [{"role": "user", "content": QUESTION}], "stream": False, "options": options, "keep_alive": 0}
    chat = ollama("/api/chat", {**turn, "think": False})
    if "failed" in chat:  # models that do not reason refuse the switch
        chat = ollama("/api/chat", turn)
    for answer in (plain, chat):
        if "failed" in answer:
            print(f"   Ollama fails: {answer['failed']}")

    ours, error = scallama("generate", "--model", model, "--raw", "--prompt", TEXT, "--temp", "0", "--max-tokens", str(TOKENS))
    if ours is None:
        print(f"   scallama: {error}")
        return "fails"
    theirs = plain.get("response", "")
    plain_ok = same_start(ours, theirs)
    print(f"   text:  {'same' if plain_ok else 'DIFFERENT'}   ours {ours.strip()!r}" + ("" if plain_ok else f"\n                      Ollama {theirs.strip()!r}"))

    ours_chat, error = scallama("generate", "--model", model, "--prompt", QUESTION, "--temp", "0", "--max-tokens", str(TOKENS))
    if ours_chat is None:
        print(f"   chat: scallama: {error}")
        return "text only" if plain_ok else "differs"
    counted = re.search(r"prompt (\d+) tokens", error)
    # A model that reasons first has its answer in two fields there and in one text here.
    message = chat.get("message", {})
    theirs_chat = ("<think>" + message["thinking"] if message.get("thinking") else "") + message.get("content", "")
    theirs_count = chat.get("prompt_eval_count")
    chat_ok = same_start(ours_chat, theirs_chat)
    print(f"   chat:  {'same' if chat_ok else 'DIFFERENT'}   prompt tokens ours {counted.group(1) if counted else '?'}, Ollama {theirs_count}"
          f"   ours {ours_chat.strip()!r}" + ("" if chat_ok else f"\n                      Ollama {theirs_chat.strip()!r}"))
    return "works" if plain_ok and chat_ok else "text only" if plain_ok else "differs"


if __name__ == "__main__":
    models = sys.argv[1:] or local_models()
    results = {model: survey(model) for model in models}
    print()
    for outcome in sorted(set(results.values())):
        print(f"{outcome}: " + ", ".join(m for m, r in results.items() if r == outcome))
