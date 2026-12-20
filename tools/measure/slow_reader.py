#!/usr/bin/env python3
"""How long a streamed reader may stop reading before the server ends its request.

Against an already running server: each chat request streams up to --tokens tokens with
`top_logprobs` 0 or 20; after the first text event the reader stops reading for a pause,
then reads to the end. Prints, per pause and width, whether the stream finished, how many
text events arrived, and the error event or cut that ended it otherwise.
"""
import argparse
import http.client
import json
from time import monotonic, sleep
from urllib.parse import urlsplit


def one(where, tokens, alternatives, pause):
    ask = "Write the numbers from one to three thousand in words, one per line, and nothing else."
    data = dict(messages=[dict(role="user", content=ask)], temperature=0, seed=42, max_tokens=tokens, stream=True,
                logprobs=alternatives > 0, top_logprobs=alternatives or None)
    connection = http.client.HTTPConnection(where.hostname, where.port, timeout=600)
    connection.request("POST", "/v1/chat/completions",
                       json.dumps({k: v for k, v in data.items() if v is not None}).encode(), {"Content-Type": "application/json"})
    response = connection.getresponse()
    if response.status != 200:
        return dict(pause_s=pause, top_logprobs=alternatives, status=response.status, body=response.read()[:300].decode(errors="replace"))
    events, paused, ended, error = 0, False, None, None
    start = monotonic()
    try:
        for line in iter(response.readline, b""):
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                ended = "done"
                break
            event = json.loads(payload)
            if "error" in event:
                error = event["error"]
                continue
            for choice in event.get("choices", []):
                if choice.get("delta", {}).get("content"):
                    events += 1
                if choice.get("finish_reason"):
                    ended = choice["finish_reason"]
            if events and not paused:
                paused = True
                sleep(pause)
    except (http.client.IncompleteRead, ConnectionError) as cut:
        error = error or type(cut).__name__
    finally:
        connection.close()
    return dict(pause_s=pause, top_logprobs=alternatives, finished=ended, text_events=events,
                error=error, seconds=round(monotonic() - start, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--tokens", type=int, default=3000)
    parser.add_argument("--pauses", default="0.5,1,2,4,8")
    args = parser.parse_args()
    where = urlsplit(args.url)
    for pause in (float(p) for p in args.pauses.split(",")):
        for alternatives in (0, 20):
            print(json.dumps(one(where, args.tokens, alternatives, pause)), flush=True)


if __name__ == "__main__":
    main()
