# The server

```sh
scallama serve --model qwen3.5:4b             # listens on 127.0.0.1:8080
curl localhost:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Name three primary colors."}]}'
```

`serve` implements a subset of the OpenAI API: point a client at `http://localhost:8080/v1`.
`--host` and `--port` change where it listens, `--parallel N` how many requests decode
together (default 4, at most 32), and `--context N` the positions per request. Startup
prints the effective context and limits. `--embedding-model M` loads a text encoder beside
the decoder. All command-line options are in [usage.md](usage.md#options).

The server has no authentication and no encryption. Keep it on `127.0.0.1` or behind a proxy
that adds them.

On this page:
[protocol](#the-protocol) ·
[tool calls](#tool-calls) ·
[log probabilities](#log-probabilities) ·
[JSON and strict tools](#structured-json-and-strict-tools) ·
[cache](#keyvalue-cache) ·
[stable batching](#stable-batching) ·
[drafting](#qwen4-prediction) ·
[embeddings](#embeddings) ·
[decisions](#decisions) ·
[images, sound and video](#images-sound-and-video) ·
[monitoring](#monitoring) ·
[admission and limits](#admission-and-limits)

## The protocol

| Method and path | Request or response |
|---|---|
| `POST /v1/chat/completions` | A nonempty `messages` list; roles `system`, `developer`, `user`, `assistant`, `tool` |
| `POST /v1/completions` | One string in `prompt` |
| `POST /v1/embeddings` | OpenAI embeddings ([Embeddings](#embeddings)) |
| `POST /api/embed` | Ollama text embedding request, with optional truncation |
| `POST /v1/systemone` | Answers from a decision model ([Decisions](#decisions)) |
| `POST /v1/audio/speech` | Speech from a model with a voice |
| `GET /health` | 200 `{"status":"ok"}` while ready; 503 `{"status":"unavailable"}` otherwise |
| `GET /v1/models` | `{"object":"list","data":[…]}`, one card per loaded model (`id`, `object`, `created`, `owned_by`) |
| `GET /stats`, `GET /metrics` | JSON summary and Prometheus metrics ([Monitoring](#monitoring)) |

**Request fields.** Both completion routes read `temperature`, `top_p`, `top_k`, `seed`,
`max_completion_tokens` (or `max_tokens`), `stop` (a string or a list), `stream`,
`stream_options.include_usage`, `response_format` and `cache_salt`. Chat also reads `think`,
`reasoning_effort`, `tools`, `tool_choice`, `parallel_tool_calls`, `logprobs`,
`top_logprobs`, `modalities` and `video_parts`. `n` is ignored: one choice is returned.

- **Sampling.** `temperature` is from 0 to 2, as in OpenAI's API (0 takes the likeliest token), `top_p`
  from 0 to 1, `top_k` a whole number ≥ 0 (0 means no limit). Token limits are whole numbers
  from 1 to 2147483647; `max_completion_tokens` takes precedence over `max_tokens`. Without
  one, an answer runs until the model or the context ends it.
  Wrong values get HTTP 400 naming the field and its range.
- **Stop strings.** Generation stops at the first completed stop string (the longest, if
  several end together), even across tokens; the answer ends just before it.
- **Model.** With one model loaded, `model` is ignored. With an encoder beside it, a given
  name must match a loaded model (with or without `:latest`); others get 404.
- **Answers.** Chat replies have `content`, `reasoning_content` (when the model reasons)
  and `tool_calls`. An assistant message in the history may carry `reasoning_content`,
  which the template writes back where the format has a reasoning block. A historical tool
  call's `arguments` must be a JSON object, sent as a string or a value; `null`, a blank
  string or no field means none, and any other shape gets 400 naming the field. `developer` is a
  system-level message; families without such a turn render it as `system`.
- **Reasoning.** A request without `think` leaves optional reasoning off, except on
  `qwen4:35b-a3b`, `lfm3:1.7b`, `lfm3-vl:2b` and `lfm3-omni:2b`, which reason unless
  `"think": false`. `reasoning_effort` takes `low`, `medium` (default) or `high` on GPT-OSS,
  and also `xhigh` on Qwen4. Sent with a forced tool call (`required` or a named function), it
  turns optional reasoning on, unless `"think": false`.
- **Timings.** Non-streamed completions carry `timings` with `queue_ms`, `prompt_ms`,
  `first_token_ms`, `generation_ms` and `tokens_per_second`.

**Errors.** OpenAI-style JSON with `error.message`, `error.type` and `error.code`:

| Status | Meaning |
|---|---|
| 400 | Invalid input, or the engine refused the request |
| 404 | Unknown model or path |
| 405 | Wrong method |
| 408 | Upload took too long (`upload_timeout`) |
| 413 | Upload or response too large, or embedding input too large for host memory (`request_too_large`, `response_too_large`, `embedding_budget_exceeded`) |
| 500 | Internal failure, or a forced tool call the model did not make (`tool_call_missing`) |
| 501 | A non-decision model at `/v1/systemone` |
| 503 | Busy or unavailable (`server_busy`, `queue_timeout`, `capacity_exhausted`, `out_of_memory`, `engine_unavailable`, `engine_closed`, `device_unavailable`), with `Retry-After` where retrying helps |
| 504 | The request ran past its work time (`request_timeout`) |

Once a stream has started with HTTP 200, an error is its last event. Only a complete answer
ends with `data: [DONE]`. If the engine stops, the listener stays up: `/health` and
`/v1/models` answer 503 and inference requests are refused, while `/stats` and `/metrics`
remain for diagnosis. A GPU out of memory while encoding an image or sound refuses that
request (503 `out_of_memory`) and the engine keeps serving.

Literal model markers (such as `<|end|>`) in messages, tools and results are treated as
text. Raw completions accept the vocabulary's control spellings.

## Tool calls

Tool calling follows the OpenAI protocol: pass `tools`, receive `tool_calls` with
`finish_reason: "tool_calls"`, and send results back as `tool` messages with the matching
`tool_call_id`. Qwen3, Qwen3.5, Qwen3-Coder, Qwen4, Granite 4, Llama 3, Gemma 4 and GPT-OSS
are prompted and read in the format each was trained on. The client runs the tools.

- `tool_choice` takes `auto`, `none`, `required` or a named function. With `required` or a
  named function, a model that ends without a complete call gets HTTP 500
  `tool_call_missing` (the message carries the start of what it wrote).
- A model that reasons does so before a forced call; reasoning and call share the token
  limit, and running out gives `finish_reason: "length"` with no call or an unfinished one.
- Where the model's call marker is one token of its vocabulary, a call is recognized only
  from that token, so quoted call syntax stays in `content`. Llama 3 has no marker: its
  calls are plain JSON.
- With several ordinary functions, `required` constrains the call's name to those offered
  on Qwen3, Qwen3.5, Qwen3-Coder, Granite 4 and Gemma 4. On other models, and in a request
  with stop strings or a spoken answer, the name is not always held to them. Check the names
  of calls anyway ([limitations](limitations.md)).
- Streamed calls have a stable index and ID. Append the argument fragments and run the call
  only after `finish_reason` is `tool_calls`. A `tool` result's `content` is text or JSON.
- GPT-OSS returns its analysis in `reasoning_content`, its commentary in `commentary` and
  final text in `content`, whole and streamed. A sampled `<|call|>` completes a call.
  Strict schema-constrained calls are not implemented for GPT-OSS.
- Gemma 4 keeps an assistant's `reasoning_content` after the last user message; each tool
  result must answer a call of the turn before it.

The source tree has example clients: `tools/measure/multistep_tools_client.py` (two steps) and
`tools/measure/structured_client.py` (a named choice).

### Retrying repeated tool calls

With `tool_choice: "auto"`, when every call in a turn repeats a call the model made in each
of its last two turns (same function, same arguments, results already given), the engine
generates that turn again with the tools hidden, so the model answers from the results. If
it calls again anyway, the call is returned as a call for the client's own loop guard. Small
Llama 3 models otherwise loop on a tool. A streamed retried turn sends its call when complete.

### Several calls in one turn

`parallel_tool_calls: true` lets Qwen3, Qwen3-Coder, Granite 4 and Gemma 4 make several
calls in one turn. Accumulate streamed fragments per `tool_calls[].index`, then return one
result per call with its `tool_call_id`, in any order. `false` limits a turn to one call.
Llama 3 makes one call a turn. A required choice among several strict functions needs
`parallel_tool_calls` set; on Llama 3, name one function instead.
`tools/measure/parallel_tools_client.py` in the source tree is an example client.

## Log probabilities

Chat requests can set `"logprobs": true` and `top_logprobs` from 0 to 20 (default 0);
`top_logprobs` without `"logprobs": true`, or outside 0–20, gets 400. Each
generated token, reasoning included, gets an entry in `choices[0].logprobs.content[]`:

```json
{"token": "red", "logprob": -0.12, "bytes": [114, 101, 100],
 "top_logprobs": [{"token": "red", "logprob": -0.12, "bytes": [114, 101, 100]},
                  {"token": "blue", "logprob": -2.4, "bytes": [98, 108, 117, 101]}]}
```

`logprob` is the model's own probability over the whole vocabulary at temperature 1,
unchanged by sampling settings. Streamed chunks carry the entries of their tokens. Entries
can include the tokens of a stop string. A request with logprobs makes its shared passes
fetch whole vocabulary rows, which costs some speed for the requests beside it.

Logprobs are refused with JSON output, strict tools, spoken answers, `video_parts`, a draft
model or a single-slot assistant, and on `/v1/completions`.

## Structured JSON and strict tools

`response_format` takes `{"type":"json_object"}` for any JSON object or `json_schema` for an
answer held to a schema:

```json
{"response_format":{"type":"json_schema","json_schema":{"name":"location","strict":true,"schema":{
  "type":"object","properties":{"city":{"type":"string","enum":["Paris","Lisbon"]}},
  "required":["city"],"additionalProperties":false
}}}}
```

The schema subset covers objects with declared properties, required and optional fields,
homogeneous arrays, strings, string enums, integers, booleans and null, nested up to 64
levels. Unsupported constraints get 400. Properties come in declaration order. Whitespace is
bounded (compact or pretty-printed JSON both fit), so a model cannot spend its tokens on
blank lines, and numbers have at most the digits JavaScript writes for a double. Check for
`finish_reason: "length"` before parsing. Structured output does not combine with tools,
custom stop strings, audio output or `video_parts`.

**Strict tools.** On Qwen3, Qwen3.5, Qwen3-Coder, Llama 3, Granite 4 and Gemma 4, set
`function.strict: true` and give an object schema in `parameters`. Once the model opens a
call, its name is held to those offered and its arguments to the schema. Strict and ordinary
functions can be mixed; names must be unique. All formats return JSON arguments to the client.
A constrained integer argument has at most 21 digits. These get 400:

- on Qwen3-Coder and Granite, a top-level string enum that contains `</parameter>`;
- on Gemma 4, a key or enum value that contains its reserved string delimiter `<|"|>`;
- on Llama 3, `required` with several functions if one is strict or `parallel_tool_calls` is
  `false`, and `auto` with a strict function and `parallel_tool_calls: true`;
- in a parallel batch with IDs, a `tool` result whose `tool_call_id` is unknown, duplicated
  or missing.

## Key/value cache

**Size.** Without `--context`, one CUDA slot gets the model's trained context; several slots
share half the device memory left after loading (at least 4,096 positions each), capped at
the trained context. A mixture of experts is capped so that all experts stay on the GPU where
they can. The cache grows as needed; the load line gives the size and how to get the full
context.

**Past the end.** `--at-context-end stop` (the server default) ends generation at the slot
limit. `go-on` lets the engine choose, `page` keeps older positions in host memory, and
`forget` drops older text. See [limitations](limitations.md).

**Format.** `--kv-cache native` is FP16 on CUDA (FP32 with `--exact` or on the CPU).
`--kv-cache q8` packs keys and values in 8 bits, with a rotation that spreads large values
before rounding; it can change which token wins near a tie. `auto` (the default) keeps
native where it fits, or, without `--context`, where each slot still gets 8,192 positions;
otherwise it takes Q8 if the key-head widths allow (64, 128 or 256). `--exact`, `--stable-batching`, `--draft` and a selected
`--assistant` keep native; `--kv-cache q8` with `--exact` fails at startup. Startup explains the choice; `/stats` gives it in
`slots.cache_type`.

**Shared prefixes.** With several eligible text slots the cache is kept in 64-token pages,
and requests with the same start share complete pages, even while the first is still
generating. `--prefix-sharing off` turns it off, `on` asks for it even on one slot. Sharing
needs causal full attention with private KV per layer; startup and `/stats` name what blocks
it (windowed attention, recurrent state, media, a draft or assistant). With
`--stable-batching` or continuation past the context the engine does not share by itself;
`--prefix-sharing on` shares and gives those two up.

**Reuse.** A request that repeats a slot's prompt, or extends it, reuses its cache;
`usage.prompt_tokens_details.cached_tokens` counts reused tokens. `--stable-history` keeps
earlier answers' reasoning markers as generated, on Qwen-family, Gemma 4 and GPT-OSS
templates, so a conversation reuses its cache in full; it can change answers. Requests reuse
each other's cache only under the same `cache_salt` (omitted and empty are the same); the
server has no client identities.

### Parked conversations

When a conversation's slot is taken by another, or the device runs short, its keys and
values are copied to host memory in 64-token pages and come back from there when the
conversation returns, instead of being read again. A conversation is a prompt that a later
request went on from by a page (64 tokens) or more: the next turn of a chat. A prompt that is
asked once is not copied, and as a rule neither are prompts that only share a beginning, such
as a system prompt before different questions. A conversation that loses its slot before its
second request is read again that one time, and one that begins with less than a page, or with
a short question after a shared system prompt, may be read again once more. A conversation
is parked only where that pays: the engine times what copying a page to the host and back
takes and how fast it reads prompts, and on a fast card a model with a large cache may be read
again instead, because that is quicker there (one page at most is still copied every ten
seconds, to measure again).

The store takes up to half of the host memory available beyond an eighth of the total (within
container limits), evicts the least recently used conversation, and shrinks when the host
runs short. Startup says what it
chose:

    Conversations whose slot is taken are parked in up to 12.3 GiB of host memory and come back from there instead of being read again (SCALLAMA_PARKED_MB sets another size in MiB, 0 none).

`SCALLAMA_PARKED_MB` sets the size (0 turns it off; an invalid value is ignored with a
warning). `SCALLAMA_PARKED_RETURNS` sets how often a parked page is taken to come back
when that cost is weighed (3 by default), for comparisons; a value that is no whole number
from 1 ends the loading of a model with an error. Parking is off with `--draft` or an assistant, on the CPU, for windowed, borrowed
or recurrent attention, and by default on a GPU that shares host memory, where a positive
`SCALLAMA_PARKED_MB` turns it on. `/stats` reports it
under `parked_conversations`.

## Stable batching

```sh
scallama serve --model qwen3:14b --parallel 4 --stable-batching
```

Without this option, a request can give a different text when other requests run beside it:
batching changes the order of sums, and near a tie that picks another token. With it,
supported requests use the same arithmetic alone and together, and the engine skips its
at-work comparisons. Use it for tests that compare saved answers, reproducing reports,
evaluations and answer caches; not for ordinary chat. Clients must send the same model,
messages and sampling settings, with a fixed `seed` or `temperature: 0`.

It costs throughput: two requests together made a quarter to 45% fewer tokens/s on the
cards tried. It holds on one device with one set of kept measurements; another card, or
`scallama tune`, can choose other kernels and give another text. It does not make answers
more correct.

It covers text generation on dense models on CUDA with the native cache. Q8, shared KV
pages, `--draft`, `--assistant`, `--exact`, the CPU backend, experts and recurrent state
prevent it; startup and `slots.stable_batching_unmet` in `/stats` name the blockers. Media,
speech and constrained requests take the ordinary path. With stable batching a text encoder
embeds each text alone, so a text gives the same vector to the bit. See
[repeatability](limitations.md).

## Qwen4 prediction

A Qwen4 file with a `nextn_predict_layers` block can propose one token ahead; the target
checks it and, on a match, emits two tokens in one step. The target samples every token
itself; the proposal uses no random draw.
It is off by default: use `--assistant auto` with one slot. It needs the model resident on
CUDA, the native cache and no `--stable-batching` or `--exact`. In `/stats`,
`assistant_mode` is `qwen4-nextn`.

It needs memory beyond the model (the block, a second cache and 1.6 GB working room). For
`qwen4:35b-a3b`, 24 GB cards refused it or loaded it only at small contexts; 32 GB and 48 GB
cards loaded it at the default context. Without `--context`, the engine shortens the context
to fit. Only plain text is eligible; media, constrained output, log probabilities and seeded
greedy requests take ordinary steps.

## Gemma 4 native assistant

A Gemma 4 whose store manifest has an assistant layer
(`application/vnd.ollama.image.draft`) uses it by itself in `run`, `chat`, `generate` and
`serve`, and the first line says so. `--assistant off` does without it; `--assistant auto`
insists and fails where there is none. For separate files, use
`--model TARGET.gguf --assistant ASSISTANT.gguf`.

A multi-slot server drafts for several plain-text requests in one pass; requests with a
schema, strict tools, `parallel_tool_calls: false`, log probabilities or media, and many with
a forced tool call, share the pass with ordinary steps. A request whose tools the model may
call freely is drafted. The engine chooses the burst length at work, up to `--draft-length`.
Near a tie, a greedy answer can differ from one without drafting; a seeded greedy request, or
`--stable-batching`, keeps it the same. The engine does not take the assistant by itself with
`--exact`, a Q8 cache, shared pages, `--stable-batching`, the CPU, media on the command line,
or too little free memory.

**Other drafts.** `--draft D` uses a small model of the same vocabulary; it serves one
request at a time, and the server defaults to one slot with it. A single-slot text load of
a large model can print a hint naming a suitable local draft. On a model split between CPU
and GPU, the draft width adapts up to 31 tokens. `--draft-min-confidence` sets the
probability below which no token is proposed.

In `/stats`, `assistant_mode` names the assistant, and `tokens.drafted`,
`tokens.drafts_accepted`, `tokens.verify_passes`, `tokens.draft_seconds` and
`tokens.verify_seconds` show how it ran.

**Prompt lookup.** For models without experts, with at most two requests in a pass, the
engine also proposes the request's own earlier text and checks it in one pass: edits and
retrieval prompts were 35 to 52% faster with one or two requests, prose stayed level. `SCALLAMA_LOOKUP=0` turns it off. `/stats` reports
`tokens.lookup_drafted` and `tokens.lookup_accepted`.

## Embeddings

Serve a text encoder with `scallama serve --model all-minilm`. A BERT-family encoder picks a
visible NVIDIA card by itself and falls back to the processor (saying why); `--backend` or
`SCALLAMA_BACKEND` choose. Both routes return one L2-normalized vector per input, in order.

| Route | Input | Response |
|---|---|---|
| `POST /v1/embeddings` | A string, an array of strings, an array of token IDs, or an array of token-ID arrays. `encoding_format` `float` (default) or `base64` | `data[i].index`, `data[i].embedding`, `usage` |
| `POST /api/embed` | `model` (required), `input` (string or array), `truncate` (default true; false gives 400 for an oversized input) | `model`, `embeddings`, `prompt_eval_count`, `total_duration`, `load_duration` |

Both routes accept up to 2,048 inputs and 300,000 tokens per request. A response larger than
the host memory allows gets 413 `response_too_large`, saying how many inputs fit. Errors from
`/api/embed` carry a string in `error` (with `code`). `dimensions` works for
models trained to be shortened; other widths get 400 before inference:

| Checkpoint | Output widths |
|---|---|
| mxbai-embed-large-v1 | 1 to 1024 |
| Nomic Embed Text v1.5 | 64, 128, 256, 512, 768 |
| EmbeddingGemma 2 | 128, 256, 512, native |
| Qwen3-Embedding | 32 to native |
| MiniLM, BGE-M3, others | native only |

```sh
curl -sS localhost:8080/api/embed -d '{"model":"all-minilm","input":["The ferry left.","Two lamps lit the pier."]}'
curl -sS localhost:8080/v1/embeddings -d '{"input":["The ferry left.","Two lamps lit the pier."]}'
```

Text goes in exactly as given: add a model's task prefix yourself (`search_query: ` and
`search_document: ` for Nomic; `Represent this sentence for searching relevant passages: `
before a Mixedbread query). [Nomic](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) ·
[Mixedbread](https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1) ·
[Ollama embed API](https://docs.ollama.com/api/embed)

### Serving a decoder and an encoder together

`scallama serve --model qwen3:0.6b --embedding-model all-minilm` loads both in one process.
`/v1/models` lists both; completions, stats and metrics use the decoder; an embedding
request without `model` uses the encoder. The encoder loads first, and the decoder sizes
itself to the memory left. If the encoder cannot stay on the GPU, it moves to the processor;
the server's terminal output says so, `/stats` does not. For an encoder served alone, `/stats`
reports a GPU fault at work (`encoder_device_error`, `encoder_cpu_fallback_texts`).

## Decisions

With a decision model, `POST /v1/systemone` answers questions about a state:

```sh
curl localhost:8080/v1/systemone -d '{
  "state": "Returns are allowed within 30 days. This item was bought 12 days ago.",
  "questions": {
    "eligible":   {"type": "noul",   "instructions": "Is this item within the return window?"},
    "department": {"type": "choice", "instructions": "Who should handle this?",
                   "criteria": {"returns": "Returns and refunds", "billing": "Billing questions"}},
    "damage":     {"type": "score",  "instructions": "How damaged is the item?",
                   "criteria": ["Undamaged", "Minor damage", "Destroyed"]}
  }
}'
```

```json
{"model": "kev:0.8b-q8_0",
 "answers": {"eligible":   {"type": "noul", "noul": 0.833},
             "department": {"type": "choice", "choice": "returns", "probabilities": {"returns": 0.865, "billing": 0.135}, "confidence": 0.731},
             "damage":     {"type": "score", "score": 0.452, "legend": {"0": "Undamaged", "1": "Minor damage", "2": "Destroyed"},
                            "probabilities": {"0": 0.659, "1": 0.230, "2": 0.111}, "confidence": 0.322}},
 "usage": {"input_tokens": 115, "output_tokens": 0}}
```

A `noul` question gives the probability of yes, a `choice` the chosen key with every key's
probability, a `score` (2 to 10 levels) the mean level with probabilities. `state` and
`instructions` are text or any JSON. With D1 Omni a request may add `"files"` (or
`"images"`): images or one recording as base64 data URLs; `state` may then be `null`.
A malformed request gets 400 naming the question; a model that is not a decision model, 501.

## Images, sound and video

**Images.** SmolVLM-256M, Gemma 3, Gemma 4, Qwen3-VL, Qwen3.5, MiMo V2.6 and LFM3 take PNG
or JPEG as `image_url` parts with a base64 data URL. SmolVLM needs its projector
(`--projector`). Large photos are sampled down to fit the request's memory allowance.

```sh
curl localhost:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": [
  {"type": "text", "text": "What is in this picture?"},
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'$(base64 -w0 photo.jpg)'"}}]}]}'
```

**Sound.** `{"type": "input_audio", "input_audio": {"data": "<base64>", "format": "wav"}}`
for Gemma 4, Nemotron 3.5 Bolt, LFM3-Audio and LFM3-Omni. WAV is read directly; other formats
need `ffmpeg` (the bytes decide, not `format`). A request carries up to 2.88 million samples
after resampling: three minutes at 16 kHz.

**Video.** `{"type": "input_video", "input_video": {"data": "<base64>"}}` or a `video_url`
data URL, for Gemma 3, Gemma 4, Qwen3-VL, Qwen3.5 and LFM3. It needs `ffmpeg` and `ffprobe`
6.0 or newer on the `PATH` or in `SCALLAMA_FFMPEG_DIR`; only self-contained containers are
read (MP4/MOV, Matroska/WebM, AVI, MPEG-TS and the sound formats), not playlists. Ten seconds
take about 2,500 positions (4,300 on Gemma 4); a longer video is shown in smaller or fewer
frames, from start to end.

**Long videos.** `"video_parts": true`, with one user message holding one video and a
question, looks at the video part by part, takes notes, revisits parts and answers in one
JSON response with `video_notes` and `video_looked`. It refuses streaming, tools, audio output
and sampling or length controls; answers are capped at 300 tokens. Notes are kept for
follow-up questions on the same file. [How it works](models.md#video)

**Spoken answers.** A model with a voice (LFM3-Audio, LFM3-Omni) answers aloud when a chat
request sets `"modalities": ["text", "audio"]`: the message has `content` and an `audio`
object with `transcript` and a base64 WAV in `data` (24 kHz). Streamed, `delta.audio`
carries transcript pieces and base64 16-bit little-endian samples. `POST /v1/audio/speech`
reads a text out:

```sh
curl localhost:8080/v1/audio/speech -o said.wav -d '{"input": "Good morning.", "voice": "male", "language": "en"}'
curl -sN localhost:8080/v1/audio/speech -d '{"input": "Good morning.", "response_format": "pcm", "stream": true}' \
  | aplay -f S16_LE -r 24000 -c 1
```

Speech defaults to WAV and a female English voice; `"response_format": "pcm"` gives bare
samples, and `"stream": true` sends either while it is made. One answer is spoken at a time.
Spoken answers have at most 2,000 steps; a whole `/v1/audio/speech` reply says
`X-Scallama-Finish-Reason: stop` or `length`.

## Monitoring

`GET /stats` (JSON) and `GET /metrics` (Prometheus, `scallama_*`) never touch the GPU.
`scallama stats` prints a running server's summary (`--watch 5` refreshes; `--host`,
`--port` find it).

| Group | Figures |
|---|---|
| Requests | active, waiting, completed by stop or by limit, failed, rejected |
| Tokens | prompt, cached and hit ratio, generated, drafted and accepted, tokens/s over 10 and 60 s |
| Latency | queue wait, prompt evaluation, time to first token, duration, tokens/s of single requests |
| Slots | configured, allocated, busy, positions used, KV bytes (`cache_bytes`), `cache_type`, `prefix_sharing`, `prefix_sharing_mode`, `prefix_sharing_unmet`, `prefix_sharing_leaves_out`, `stable_batching_unmet`, `paged_attention` |
| Passes | forward passes, tokens and sequences per pass, share of uptime busy |
| Device | free and total GPU memory |
| `expert_cache` | experts cached, found, loaded, used on GPU or CPU, bytes uploaded; `null` without experts |
| `parked_conversations` | host memory held and allowed, pages, hits, misses, tokens restored and parked, evictions (`scallama_parked_*`) |
| `choices` | whether the card is throttled by power or heat, and which kernel set the engine chose at work |

In `/metrics` series are named `scallama_` plus, among others, `info`, `uptime_seconds`,
`requests_total` (by `outcome`), `requests_active`, `requests_waiting`,
`prompt_tokens_total`, `prompt_tokens_cached_total`, `completion_tokens_total`,
`draft_tokens_total`, `draft_tokens_accepted_total`, `lookup_draft_tokens_total`,
`lookup_draft_tokens_accepted_total`, `tokens_per_second`, `slots_configured`,
`slots_allocated`, `cache_positions_used`, `cache_positions_total`, `cache_bytes`,
`passes_total`, `pass_tokens_total`, `pass_sequences_total`, `device_memory_free_bytes`,
`device_memory_total_bytes`, and the `parked_*`, `expert_*` and `experts_*` groups.
Latencies are histograms: `queue_wait_seconds`, `prompt_evaluation_seconds`,
`time_to_first_token_seconds`, `request_duration_seconds`, `request_tokens_per_second`. In `/stats`, means cover the server's lifetime and
the 50th, 95th and 99th percentiles the last 1,024 observations. Time to first token
includes queue wait.

## Admission and limits

The server protects host memory by admitting a bounded number of requests and bounding
every upload, preparation and response. All limits derive from `H`, half the Java heap left
free after loading, and startup prints them. Waiting for a slot is normal; when admission
or the queue is full, requests get 503 `server_busy` with `Retry-After` (normally 1 s). A
request has its work time (300 s by default), waiting included, and then gets 504
`request_timeout`. With a queue wait set shorter than the work time, a request that waits
longer gets 503 `queue_timeout`, also with `Retry-After`. A client that disconnects is
cancelled; a stream whose reader stalls for
several seconds (the write limit is 10 s) is cancelled with `output_backlog` or `write_timeout`. At the
default limits, `H = 512 MiB` admits 64 requests with 2 MiB bodies.

The defaults suit most uses. Each can be overridden, and an override outside its range stops
startup with the name and range (`N` is the resolved POST count, `P` the preparation pool,
`C` the context, `F` one stream record):

| Environment variable | Default | Use |
|---|---|---|
| `SCALLAMA_SERVE_POST_PERMITS` | `max(1, min(64, H / 8 MiB))` | Concurrent inference requests |
| `SCALLAMA_SERVE_GET_PERMITS` | 2 | Concurrent GETs |
| `SCALLAMA_SERVE_BODY_BYTES` | `min(32 MiB, H / (4*N))` | Largest upload (4 MiB for embeddings); never more than half of `P` |
| `SCALLAMA_SERVE_QUEUED_COMMANDS` | `N` | Requests waiting for the model |
| `SCALLAMA_SERVE_QUEUE_SECONDS`, `SCALLAMA_SERVE_RETRY_SECONDS` | work time (300), 1 | Longest queue wait; `Retry-After` |
| `SCALLAMA_SERVE_TRANSFER_START_SECONDS`, `SCALLAMA_SERVE_TRANSFER_BYTES_PER_SECOND` | 60, 32768 | Transfer deadline: start time plus bytes over rate |
| `SCALLAMA_SERVE_RESPONSE_BYTES` | `H / 2` | Shared response memory |
| `SCALLAMA_SERVE_PREPARATION_BYTES` | `H / 2` | Shared upload and preparation memory (`P`) |
| `SCALLAMA_SERVE_WORK_SECONDS`, `SCALLAMA_SERVE_STREAM_WRITE_SECONDS`, `SCALLAMA_SERVE_PEER_POLL_MILLIS` | 300, 10, 50 | Work time per request; write limit per stream transfer; disconnect polling |
| `SCALLAMA_SERVE_HANDOVER_ENTRIES`, `SCALLAMA_SERVE_HANDOVER_BYTES` | 256, `max(F, 48 KiB, min(1 MiB, H / (8*N)))` | Output buffered per stream for a slow reader; raise the bytes for clients asking 20 log-probability alternatives |
| `SCALLAMA_SERVE_JSON_DEPTH`, `SCALLAMA_SERVE_PROMPT_UNITS` | 64, `min(max(256 Ki, 8 C), P / 64)` | JSON nesting; characters per rendered prompt |
| `SCALLAMA_SERVE_PIXELS`, `SCALLAMA_SERVE_SAMPLES`, `SCALLAMA_SERVE_VIDEO_PARTS` | `min(32000000, P / 16)`, `min(2880000, P / 16)`, 64 | Decoded pixels, sound samples and video part visits per request |
