"""Check same-turn strict tool calls with the official OpenAI SDK and jsonschema.

python tools/measure/parallel_tools_client.py MODEL --base-url http://127.0.0.1:8080/v1
"""

import argparse
import json
import re
import sys
from dataclasses import dataclass

import jsonschema
from openai import OpenAI


LOCKER = "get_station_locker_code"
LOUNGE = "get_booking_lounge_code"
PROMPT = ("I'm travelling from Lyon on booking 7319. I need my station locker code and booking lounge code. "
          "These are independent lookups. Request both together if possible. After you have both results, "
          "give me two labelled lines: Locker: <code> and Lounge: <code>.")
EXPECTED = {LOCKER: {"station": "Lyon"}, LOUNGE: {"booking_id": 7319}}


def tool(name, description, key, field):
    return {"type": "function", "function": {
        "name": name, "description": description, "strict": True,
        "parameters": {"type": "object", "properties": {key: field}, "required": [key], "additionalProperties": False},
    }}


TOOLS = [
    tool(LOCKER, "Get the passenger's station locker access code.", "station", {"type": "string", "enum": ["Lyon", "Lille"]}),
    tool(LOUNGE, "Get the passenger's lounge access code by booking number.", "booking_id", {"type": "integer"}),
]
SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}


@dataclass
class Turn:
    finish: str
    content: str | None
    calls: list
    tokens: int


def read_turn(create, messages, parallel, stream, budget=192):
    options = {"stream_options": {"include_usage": True}} if stream else {}
    reply = create(messages=messages, tools=TOOLS, tool_choice="auto", parallel_tool_calls=parallel,
                   stream=stream, max_tokens=budget, **options)
    if not stream:
        choice, = reply.choices
        assert choice.index == 0, choice
        calls = [dict(index=i, id=c.id, type=c.type, name=c.function.name, arguments=c.function.arguments, fragments=None)
                 for i, c in enumerate(choice.message.tool_calls or [])]
        return Turn(choice.finish_reason, choice.message.content, calls, reply.usage.completion_tokens)

    indexed = {}
    content = []
    finish = tokens = None
    with reply as events:
        for event in events:
            if event.usage:
                tokens = event.usage.completion_tokens
            for choice in event.choices:
                assert choice.index == 0 and finish is None, choice
                finish = choice.finish_reason
                if choice.delta.content:
                    content.append(choice.delta.content)
                for part in choice.delta.tool_calls or []:
                    i = part.index
                    assert i in (0, 1), part
                    call = indexed.setdefault(i, dict(index=i, id=None, type=None, name=None, arguments="", fragments=0))
                    if part.id is not None:
                        assert part.id and all(c["id"] != part.id for c in indexed.values()) and call["id"] is None, part
                        call["id"] = part.id
                    if part.type is not None:
                        assert part.type == "function", part
                        call["type"] = part.type
                    if part.function:
                        if part.function.name is not None:
                            assert call["name"] is None and part.function.name, part
                            call["name"] = part.function.name
                        if part.function.arguments:
                            assert call["id"] and call["name"], part
                            call["arguments"] += part.function.arguments
                            call["fragments"] += 1
    assert finish and tokens is not None, (finish, tokens)
    assert sorted(indexed) == list(range(len(indexed))), indexed
    return Turn(finish, "".join(content) or None, [indexed[i] for i in sorted(indexed)], tokens)


def complete_names(turn, allow_partial=False):
    ids, names, complete = set(), set(), set()
    for c in turn.calls:
        name = c["name"]
        assert c["type"] == "function" and c["id"] and c["id"] not in ids, c
        assert name in SCHEMAS and name not in names, c
        ids.add(c["id"])
        names.add(name)
        try:
            args = json.loads(c["arguments"])
        except json.JSONDecodeError:
            if allow_partial:
                continue
            raise
        jsonschema.validate(args, SCHEMAS[name])
        assert args == EXPECTED[name], (name, args)
        assert c["fragments"] is None or c["fragments"] >= 2, c
        complete.add(name)
    return complete


def round_trip(create, messages, turn, stream, record):
    codes = {LOCKER: "4261", LOUNGE: "8053"} if stream else {LOCKER: "5934", LOUNGE: "2706"}
    calls = [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
             for c in turn.calls]
    # Both payloads have the same shape. The call ID is the only association on the wire.
    results = [{"role": "tool", "tool_call_id": c["id"], "content": json.dumps({"code": codes[c["function"]["name"]]})}
               for c in reversed(calls)]
    record["results"] = results
    history = [*messages, {"role": "assistant", "content": turn.content, "tool_calls": calls}, *results]
    final = read_turn(create, history, True, stream)
    record.update(answer=final.content, final_finish=final.finish, final_calls=final.calls)
    assert final.finish == "stop" and not final.calls, final
    # Treat underscores as markup delimiters. Keep every word containing a numeral so
    # extra values, longer numbers and alphanumeric identifiers cannot pass as codes.
    words = re.findall(r"[^\W_]+", (final.content or "").casefold())
    fields = [w for w in words if w in ("locker", "lounge") or any(ch.isnumeric() for ch in w)]
    locker, lounge = ["locker", codes[LOCKER]], ["lounge", codes[LOUNGE]]
    assert fields in (locker + lounge, lounge + locker), (fields, final.content)


def truncate(create, messages, stream, full_tokens, record):
    # Token boundaries differ between native formats. Find a cut where one complete call
    # is visible and the turn still ends by length, even if part of call two is on the wire.
    low, high = 1, full_tokens - 1
    budget = max(1, full_tokens * 3 // 4)
    record["probes"] = []
    while low <= high:
        turn = read_turn(create, messages, True, stream, budget)
        record["probes"].append(dict(budget=budget, finish=turn.finish, calls=turn.calls))
        complete = complete_names(turn, allow_partial=True)
        if len(complete) < 2:
            assert turn.finish == "length", turn
            if len(complete) == 1:
                return
            low = budget + 1
        else:
            high = budget - 1
        budget = (low + high) // 2
    raise AssertionError("no cutoff exposed one complete call with finish_reason=length")


def check_transport(create, model, stream):
    messages = [{"role": "user", "content": PROMPT}]
    full_tokens = None
    passed = True
    for case in ("parallel", "single", "truncation"):
        stage = case
        record = dict(model=model, stream=stream, case=case)
        try:
            if case == "truncation":
                if full_tokens is None:
                    record.update(status="skipped", reason="no validated two-call turn")
                else:
                    truncate(create, messages, stream, full_tokens, record)
            else:
                parallel = case == "parallel"
                turn = read_turn(create, messages, parallel, stream)
                record.update(finish=turn.finish, calls=turn.calls, completion_tokens=turn.tokens)
                assert turn.finish == "tool_calls", turn
                names = complete_names(turn)
                if parallel:
                    assert names == set(EXPECTED), names
                    full_tokens = turn.tokens
                    stage = "reverse_results"
                    round_trip(create, messages, turn, stream, record)
                else:
                    assert len(names) == 1, names
        except Exception as exc:
            record.update(failed_stage=stage, error=type(exc).__name__, detail=str(exc))
            passed = False
        print(json.dumps(record, ensure_ascii=False), flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--transport", choices=["stream", "buffered"], help="run just this transport (default: both)")
    args = parser.parse_args()
    with OpenAI(base_url=args.base_url, api_key="local", timeout=120, max_retries=0) as client:
        def create(**request):
            return client.chat.completions.create(model=args.model, temperature=0, **request)

        modes = [args.transport == "stream"] if args.transport else [True, False]
        results = [check_transport(create, args.model, stream) for stream in modes]
        return int(not all(results))


if __name__ == "__main__":
    sys.exit(main())
