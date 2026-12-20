"""Run against a local Scallama server with the openai and jsonschema Python packages."""

import argparse
import json

import jsonschema
from openai import OpenAI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    args = parser.parse_args()
    client = OpenAI(base_url=args.base_url, api_key="local", timeout=90, max_retries=0)
    schema = {
        "type": "object",
        "properties": {"city": {"type": "string", "enum": ["Paris"]}},
        "required": ["city"],
        "additionalProperties": False,
    }
    defaults = dict(model=args.model, temperature=0, max_tokens=96)
    create = client.chat.completions.create
    plain = create(
        **defaults,
        messages=[{"role": "user", "content": "Give me the city Paris in JSON."}],
        response_format={"type": "json_schema", "json_schema": {"name": "location", "strict": True, "schema": schema}},
    ).choices[0]
    assert plain.finish_reason == "stop", plain
    jsonschema.validate(json.loads(plain.message.content), schema)

    messages = [{"role": "user", "content": "Use lookup_code for Paris, then reply with just the four-digit code the tool returns."}]
    function = {"name": "lookup_code", "description": "Find the four-digit code of a city.", "strict": True, "parameters": schema}
    fragments = []
    call_id = None
    name = None
    finish_reason = None
    with create(
        **defaults,
        messages=messages,
        tools=[{"type": "function", "function": function}],
        tool_choice={"type": "function", "function": {"name": "lookup_code"}},
        stream=True,
    ) as stream:
        for event in stream:
            for choice in event.choices:
                finish_reason = choice.finish_reason or finish_reason
                for delta in choice.delta.tool_calls or []:
                    assert delta.index == 0
                    if delta.id:
                        assert call_id in (None, delta.id)
                        call_id = delta.id
                    if delta.function:
                        name = delta.function.name or name
                        if delta.function.arguments:
                            fragments.append(delta.function.arguments)
    assert call_id and name == "lookup_code" and finish_reason == "tool_calls", (name, finish_reason)
    assert len(fragments) >= 2, fragments
    arguments = "".join(fragments)
    jsonschema.validate(json.loads(arguments), schema)
    messages.extend([
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}},
        ]},
        {"role": "tool", "tool_call_id": call_id, "content": "4837"},
    ])
    final = create(**defaults, messages=messages).choices[0]
    assert final.message.content and "4837" in final.message.content, final
    print(json.dumps({"model": args.model, "structured": plain.message.content, "argument_chunks": len(fragments),
                      "arguments": arguments, "result": final.message.content, "finish": final.finish_reason}, ensure_ascii=False))


if __name__ == "__main__":
    main()
