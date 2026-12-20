"""Check successive strict calls on Qwen3-Coder, Qwen3 and Llama 3 with the OpenAI SDK.

python tools/measure/multistep_tools_client.py MODEL --base-url http://127.0.0.1:8080/v1
Requires openai and jsonschema. Each JSON output line reports one independent conversation.
"""

import argparse
import json
import sys
from dataclasses import dataclass

import jsonschema
from openai import OpenAI


def tool(name, description, key, field):
    return {"type": "function", "function": {
        "name": name, "description": description, "strict": True,
        "parameters": {"type": "object", "properties": {key: field}, "required": [key], "additionalProperties": False},
    }}


FIND = "find_shipment"
PICKUP = "get_pickup_code"
TOOLS = [
    tool(FIND, "Look up the numeric shipment ID for an order.", "order", {"type": "string", "enum": ["AX17"]}),
    tool(PICKUP, "Get the pickup code for a shipment using its numeric shipment ID.", "shipment_id", {"type": "integer"}),
]
PROMPT = ("What is the pickup code for order AX17? First find its shipment ID, then use that ID "
          "to get the pickup code. Tell me the pickup code returned by the tool.")


@dataclass
class Reply:
    finish: str
    content: str | None
    call: dict | None
    fragments: int | None


def read_reply(create, *, stream, **request):
    response = create(stream=stream, **request)
    if not stream:
        choice, = response.choices
        calls = choice.message.tool_calls or []
        assert len(calls) <= 1, calls
        call = calls[0].model_dump(include={"id", "type", "function"}) if calls else None
        return Reply(choice.finish_reason, choice.message.content, call, None)

    call_id = name = kind = finish = None
    arguments, content = [], []
    with response as events:
        for event in events:
            for choice in event.choices:
                assert choice.index == 0 and finish is None, choice
                finish = choice.finish_reason
                if choice.delta.content:
                    content.append(choice.delta.content)
                for part in choice.delta.tool_calls or []:
                    assert part.index == 0, part
                    if part.id is not None:
                        assert call_id is None and part.id, part
                        call_id = part.id
                    if part.type is not None:
                        assert kind in (None, part.type) and part.type == "function", part
                        kind = part.type
                    if part.function and part.function.name is not None:
                        assert name is None and part.function.name, part
                        name = part.function.name
                    if part.function and part.function.arguments:
                        assert call_id and name, part
                        arguments.append(part.function.arguments)
    assert finish, "stream ended before finish_reason"
    call = None
    if call_id or name or kind or arguments:
        assert call_id and name and kind == "function", (call_id, name, kind)
        call = {"id": call_id, "type": kind, "function": {"name": name, "arguments": "".join(arguments)}}
    return Reply(finish, "".join(content) or None, call, len(arguments))


def conversation(create, mode, first_stream, shipment_id, code, trace):
    messages = [{"role": "user", "content": PROMPT}]
    used_ids = set()
    for index, (expected, result) in enumerate([
        ({"order": "AX17"}, {"shipment_id": shipment_id}),
        ({"shipment_id": shipment_id}, {"pickup_code": code}),
    ]):
        function = TOOLS[index]["function"]
        name = function["name"]
        choice = "auto" if mode == "auto" else {"type": "function", "function": {"name": name}}
        request = dict(messages=messages, tools=TOOLS, tool_choice=choice,
                       stream=first_stream if index == 0 else not first_stream)
        if index == 1:
            # Keep the first result in history. Retry the identical turn with a larger budget.
            short = read_reply(create, max_tokens=1, **request)
            assert short.finish == "length", short
            if short.call:
                try:
                    json.loads(short.call["function"]["arguments"])
                except json.JSONDecodeError:
                    pass
                else:
                    raise AssertionError(f"one-token cutoff produced complete arguments: {short}")
        reply = read_reply(create, max_tokens=128, **request)
        assert reply.finish == "tool_calls" and reply.call, (name, reply)
        call = reply.call
        assert call["type"] == "function" and call["id"] and call["id"] not in used_ids, call
        used_ids.add(call["id"])
        assert call["function"]["name"] == name, (name, call)
        arguments = json.loads(call["function"]["arguments"])
        jsonschema.validate(arguments, function["parameters"])
        assert arguments == expected, (name, expected, arguments)
        if request["stream"]:
            assert reply.fragments >= 2, (name, reply)
        messages.extend([
            {"role": "assistant", "content": reply.content, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)},
        ])
        trace.append(dict(id=call["id"], name=name, arguments=arguments, result=result, fragments=reply.fragments))

    final = read_reply(create, messages=messages, tools=TOOLS, tool_choice="auto" if mode == "auto" else "none",
                       stream=first_stream, max_tokens=128)
    assert final.finish == "stop" and final.call is None and code in (final.content or ""), final
    return dict(retry_after="length", answer=final.content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--choice", choices=["auto", "named"], help="run just this tool choice (default: both)")
    args = parser.parse_args()
    failed = False
    with OpenAI(base_url=args.base_url, api_key="local", timeout=120, max_retries=0) as client:
        def create(**request):
            return client.chat.completions.create(model=args.model, temperature=0, **request)

        for mode in ([args.choice] if args.choice else ["named", "auto"]):
            # Identical prompt and schemas. Only the tool history reveals which shipment to use.
            for first_stream, shipment_id, code in [(True, 7241, "K82"), (False, 5168, "M39")]:
                calls = []
                record = dict(model=args.model, choice=mode, first_stream=first_stream, shipment_id=shipment_id, calls=calls)
                try:
                    record.update(conversation(create, mode, first_stream, shipment_id, code, calls))
                except Exception as exc:
                    stage = ("first_call", "second_call", "final")[len(calls)]
                    record.update(failed_stage=stage, error=type(exc).__name__, detail=str(exc))
                    failed = True
                print(json.dumps(record, ensure_ascii=False), flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
