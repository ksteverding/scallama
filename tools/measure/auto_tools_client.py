"""Exercise automatic strict tool selection on a running server with the official OpenAI SDK."""

import argparse
import copy
import json
import time
from urllib.parse import urljoin
from urllib.request import urlopen

import jsonschema
from openai import OpenAI


def tool(name, description, field, value):
    return {"type": "function", "function": {
        "name": name, "description": description, "strict": True,
        "parameters": {"type": "object", "properties": {field: {"type": "string", "enum": [value]}},
                       "required": [field], "additionalProperties": False},
    }}


TOOLS = [
    tool("lookup_city_code", "Get the secret four-digit code for a city.", "city", "Paris"),
    tool("lookup_airport_gate", "Get the secret boarding gate for a flight.", "flight", "AZ123"),
]
CASES = [
    ("Use lookup_city_code for Paris. Then tell me the secret code returned by the tool.", "4837"),
    ("Use lookup_airport_gate for flight AZ123. Then tell me the boarding gate returned by the tool.", "B19"),
]


def streamed_call(create, messages, tools, expected, cancel=False):
    pieces = []
    ids = []
    names = []
    finish = None
    with create(messages=messages, tools=tools, tool_choice="auto", stream=True) as stream:
        for event in stream:
            for choice in event.choices:
                finish = choice.finish_reason or finish
                for call in choice.delta.tool_calls or []:
                    assert call.index == 0, call
                    if call.id:
                        ids.append(call.id)
                    if call.function:
                        if call.function.name:
                            names.append(call.function.name)
                        if call.function.arguments:
                            pieces.append(call.function.arguments)
                            if cancel:
                                # Close the SDK response after the first incomplete argument.
                                try:
                                    json.loads("".join(pieces))
                                except json.JSONDecodeError:
                                    assert finish is None, choice
                                    return
                                raise AssertionError(f"Arguments arrived in one complete chunk: {pieces}")
    assert not cancel, "Stream ended before cancellation"
    assert finish == "tool_calls" and len(set(ids)) == 1 and names == [expected["name"]], (ids, names, finish)
    arguments = "".join(pieces)
    jsonschema.validate(json.loads(arguments), expected["parameters"])
    return {"id": ids[0], "type": "function", "function": {"name": names[0], "arguments": arguments}}, len(pieces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--native", action="store_true", help="Exercise the native format with unconstrained arguments")
    parser.add_argument("--json-results", action="store_true", help="Return a JSON object in each tool message")
    args = parser.parse_args()
    tools = copy.deepcopy(TOOLS)
    if args.native:
        for item in tools:
            del item["function"]["strict"]
    with OpenAI(base_url=args.base_url, api_key="local", timeout=120, max_retries=0) as client:
        def create(**options):
            return client.chat.completions.create(model=args.model, temperature=0, max_tokens=128, **options)

        if not args.native:
            # A short value can reach the socket buffer before the SDK closes it. The
            # longer enum leaves time to observe the worker handling the disconnect.
            ticket_tools = copy.deepcopy(tools)
            function = ticket_tools[0]["function"]
            schema = function["parameters"]
            schema["properties"]["ticket"] = {"type": "string", "enum": ["-".join(f"{i:03}" for i in range(24))]}
            schema["required"].append("ticket")
            messages = [{"role": "user", "content": CASES[0][0]}]
            stats_url = urljoin(args.base_url.rstrip("/") + "/", "../stats")

            def failures():
                with urlopen(stats_url, timeout=5) as stats:
                    return json.load(stats)["requests"]["failed"]

            before = failures()
            streamed_call(create, messages, ticket_tools, function, cancel=True)
            deadline = time.monotonic() + 10
            while failures() == before:
                if time.monotonic() >= deadline:
                    raise AssertionError("The server did not register the interrupted generation")
                time.sleep(0.05)
            streamed_call(create, messages, ticket_tools, function)

        results = []
        for i, (prompt, result) in enumerate(CASES):
            messages = [{"role": "user", "content": prompt}]
            expected = TOOLS[i]["function"]
            if i == 0 and args.native:
                streamed_call(create, messages, tools, expected, cancel=True)
            call, count = streamed_call(create, messages, tools, expected)
            key = "code" if i == 0 else "gate"
            returned = json.dumps({key: result}) if args.json_results else result
            messages.extend([
                {"role": "assistant", "content": None, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": call["id"], "content": returned},
            ])
            answer = create(messages=messages, tools=tools, tool_choice="auto").choices[0]
            assert answer.finish_reason == "stop" and result in (answer.message.content or ""), (prompt, answer)
            assert not answer.message.tool_calls, answer
            results.append({"function": call["function"], "argument_chunks": count, "answer": answer.message.content})

        plain = create(messages=[{"role": "user", "content": "Say hello in English. Answer directly without using a tool."}],
                       tools=tools, tool_choice="auto").choices[0]
        assert plain.finish_reason == "stop" and not plain.message.tool_calls and (plain.message.content or "").strip(), plain
        print(json.dumps({"model": args.model, "strict": not args.native, "json_results": args.json_results, "cancelled_and_retried": True, "round_trips": results,
                          "ordinary_answer": plain.message.content}, ensure_ascii=False))


if __name__ == "__main__":
    main()
