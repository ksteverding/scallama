# Server reference

The routes, fields, limits and errors of `scallama serve`. How to start it and how to connect Claude
Code, Codex and other programs is in [server.md](server.md).

On this page:
[protocol](#the-protocol) ·
[responses](#responses-for-coding-agents) ·
[messages](#messages-for-coding-agents) ·
[agent programs](#what-was-tried-with-agent-programs) ·
[tool calls](#tool-calls) ·
[log probabilities](#log-probabilities) ·
[logit lens](#logit-lens) ·
[JSON and strict tools](#structured-json-and-strict-tools) ·
[cache](#keyvalue-cache) ·
[stable batching](#stable-batching) ·
[drafting](#prediction-layer) ·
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
| `POST /v1/messages` | Anthropic Messages request ([Messages for coding agents](#messages-for-coding-agents)) |
| `POST /v1/messages/count_tokens` | The same request; answers `{"input_tokens": N}` for the prompt it would prepare, tool grammars included |
| `POST /v1/responses` | OpenAI Responses request ([Responses for coding agents](#responses-for-coding-agents)) |
| `POST /v1/embeddings` | OpenAI embeddings ([Embeddings](#embeddings)) |
| `POST /api/embed` | Ollama text embedding request, with optional truncation |
| `POST /v1/systemone` | Answers from a decision model ([Decisions](#decisions)) |
| `POST /v1/audio/speech` | Speech from a model with a voice |
| `GET /health` | 200 `{"status":"ok"}` while ready; 503 `{"status":"unavailable"}` otherwise |
| `GET /v1/models` | `{"object":"list","data":[…]}`, one card per loaded model: `id`, `object`, `created`, `owned_by`, the positions a request can have as `context_length` and `meta.n_ctx`, and in `architecture` what the model takes (`input_modalities`: `text`, `image`, `audio`, `video`) and gives (`output_modalities`: `text`, `embeddings` or `decisions`, and `audio` as well where the model speaks) |
| `GET /models` | The same list, for programs that look for a server by themselves |
| `GET /v1/models/{id}` | The card of one loaded model, with or without `:latest`; 404 for another |
| `GET /stats`, `GET /metrics` | JSON summary and Prometheus metrics ([Monitoring](#monitoring)) |

**Request fields.** Both completion routes read `temperature`, `top_p`, `top_k`, `min_p`, `seed`,
`max_completion_tokens` (or `max_tokens`), `stop` (a string or a list), `stream`,
`stream_options.include_usage`, `response_format`, `cache_salt` and `lens`. Chat also reads `think`,
`reasoning_effort` (or `reasoning.effort`), `enable_thinking` (also inside
`chat_template_kwargs`), `tools`, `tool_choice`, `parallel_tool_calls`, `logprobs`, `top_logprobs`, `modalities` and `video_parts`.

`n`, `suffix`, `presence_penalty`, `frequency_penalty` and `logit_bias` are not implemented. A
value that would change the answer gets 400 `unsupported` naming the field; the defaults that
clients send (`n` of 1, an empty suffix, zero penalties, an empty bias) are accepted. Other
fields the server does not know are ignored.

- **Sampling.** `temperature` is from 0 to 2, as in OpenAI's API (0 takes the likeliest token),
  `top_p` and `min_p` are from 0 to 1, `top_k` a whole number ≥ 0 (0 means no limit). `min_p`
  keeps the tokens whose probability is at least `min_p` times the highest probability; 0 turns
  it off. The limits act in this order: top-k, temperature, min-p, top-p. So min-p compares
  probabilities after temperature scaling, and top-p counts its share among the tokens that
  min-p kept. Token limits are whole numbers from 1 to 2147483647; `max_completion_tokens`
  takes precedence over `max_tokens`. Without one, an answer runs until the model or the
  context ends it.
  `seed` takes a whole number from −9223372036854775808 to 9223372036854775807, and its digits are
  kept exactly. A client that stores the number as a double can round it before sending it.
  Wrong values get HTTP 400 naming the field and its range. A request with a number of more than
  1,000 characters is refused.
- **Stop strings.** Generation stops at the first completed stop string (the longest, if
  several end together), even across tokens; the answer ends just before it.
- **Model.** With one model loaded, `model` is ignored. With an encoder beside it, leaving
  `model` out or setting it to `null` selects the decoder. A name must match the decoder
  with or without `:latest`. Any other name, the encoder's included, gets 404.
- **Answers.** Chat replies have `content`, `reasoning_content` (when the model reasons)
  and `tool_calls`. An assistant message in the history may carry `reasoning_content` (or
  `reasoning`), text only, which the template writes back where the model's format keeps the
  reasoning of that turn (most keep it only after the last user message, Qwen3.8 and Ornith keep all
  of it, so send it back), and it may have neither
  content nor calls. A historical tool call's `arguments` must be a JSON
  object, sent as a string or a value; `null`, a blank string or no field means none. A string
  that is no JSON, from a call the model wrote wrong, becomes `{"unparsed": "..."}`, and any
  other shape gets 400 naming the field. `developer` is a system-level message; families
  without such a turn render it as `system`. On GPT-OSS a later system or developer message
  stays in place as a developer turn, so the tokens before it do not change.
- **Reasoning.** On a model with optional reasoning, `think` (true or false) decides. Without
  it `chat_template_kwargs.enable_thinking` does, then `enable_thinking` beside it, then
  `reasoning_effort` or, without that, `reasoning.effort`: `none` turns
  reasoning off and any other effort turns it on. A request with none of them gets no
  reasoning, except on `qwen4:35b-a3b`, Qwen3.8 Flash Next, `lfm3:1.7b`, `lfm3-vl:2b`, `lfm3-omni:2b`,
  Muse Glimmer, Nemotron 3.5 Lightning, NemoChonk, Inkling 2 and Mistral 3 Reasoning files, which reason by
  themselves. LFM2.5, DeepSeek R1 and GPT-OSS always reason. An effort does not start reasoning in a spoken
  answer; it does with a forced tool call (`required` or a named function). JSON output
  (`response_format`) without tools turns off optional reasoning, including on a retry after
  repeated tool calls. In LFM2.5 chat the reasoning precedes the JSON and counts toward
  the same token limit. Read the JSON from `content`
  and the reasoning from `reasoning_content`, including when streaming.
- **Reasoning effort.** GPT-OSS knows `low`, `medium` (default) and `high`; Qwen4 knows `low`,
  `high` (default) and `xhigh`, and writes `medium` as `high`; Qwen3.8, also as Flash Next, knows `low`, `medium` and
  `xhigh` (default), and writes `high` as `xhigh`; Muse Glimmer knows `low`, `medium`,
  `high` and `xhigh` (default in 1.5; 1.0 defaults to `high`); Inkling 2 knows `low`, `medium`, `high` (default) and `xhigh`, which
  its prompt states as the numbers 0.2, 0.7, 0.9 and 0.99, and 0 for `think: false` or
  `none`, where the model still writes a short thought. [NemoChonk](models.md#chat-formats) takes `low`, `high` (default) and `max`.
  Its template has no off switch. With `think: false` the prompt leaves the effort at its
  default unless the request gives one. With `none` it sets `low`. On other models the
  effort is only the switch above. `minimal` is
  `low`, and `max` the highest the model knows. GPT-OSS always reasons: `none` is its `low`. Muse
  Glimmer's format has no off switch: `think: false` and `none` select its lowest effort, `low`,
  unless the request also states an effort.
- **Timings.** Non-streamed answers of the two completion routes, except spoken ones and those with `video_parts`, carry `timings` with `queue_ms`, `prompt_ms`,
  `first_token_ms`, `generation_ms` and `tokens_per_second`.
- **Length.** A prompt too long for the context or the rendered prompt limit gets 400
  `context_length_exceeded`. For the context the message gives both numbers: "This model's
  maximum context length is M tokens. However, your messages resulted in N tokens."

**Errors.** OpenAI-style JSON with `error.message`, `error.type` and `error.code`. `/v1/messages`
and `/api/embed` use the error forms of their own protocols. The status codes are the same:

| Status | Meaning |
|---|---|
| 400 | Invalid input, or the engine refused the request (`context_length_exceeded` for a prompt that is too long) |
| 404 | Unknown model or path |
| 405 | Wrong method |
| 408 | Upload took too long (`upload_timeout`) |
| 413 | Upload or response too large, or embedding input too large for host memory (`request_too_large`, `response_too_large`, `embedding_budget_exceeded`) |
| 500 | Internal failure, or a forced tool call the model did not make (`tool_call_missing`) |
| 501 | A non-decision model at `/v1/systemone` |
| 503 | Busy or unavailable (`server_busy`, `queue_timeout`, `capacity_exhausted`, `out_of_memory`, `engine_unavailable`, `engine_closed`, `device_unavailable`), with `Retry-After` where retrying helps |
| 504 | The request made no progress within the work time (`request_timeout`) |

A stream sends its HTTP 200 as soon as the model takes the request up, before the prompt is
read, if the free memory holds the cache of every prompt that is being read, each counted
in full even where two begin alike. Otherwise the 200 waits until it does, at the latest
until the last piece of the prompt has its cache memory (with a draft model, until the
first text), and the stream is silent until then. A prompt that is too long and a full
queue therefore keep their own status, and so does a lack of cache memory that shows before
the 200. The memory is not set aside: if another request takes it first, or a pass runs out
of memory for its work, the error comes as an event in the stream. After the 200, while
there is nothing to send, a sign of life follows after at most 20 seconds, so that clients
and proxies do not take the silence for a lost connection: in chat a chunk with an empty
`delta`, in `/v1/completions` a comment line (`: keep-alive`), which clients of server-sent
events skip. (`/v1/audio/speech` streams bare sound: its headers come
with the first of it.) An error after the 200 is the last event. Only a complete answer
ends with `data: [DONE]`.

If the engine stops, the listener stays up: `/health` and
`/v1/models` answer 503 and inference requests are refused, while `/stats` and `/metrics`
remain for diagnosis. If the processor or the card cannot allocate state for another slot,
the request waits for a busy one; where there is no slot at all it gets 503 `capacity_exhausted`. A GPU out of memory while encoding an image or sound refuses that
request (503 `out_of_memory`) and the engine keeps serving. If either backend reports a
memory shortage in a shared pass, each affected request gets the same error. Before headers this
is HTTP 503, including for a spoken chat response. After headers it is a stream error.
A failed cleanup or a lost device takes precedence over a memory shortage.

Literal model markers (such as `<|end|>`) in messages, tools and results are treated as
text. Raw completions accept the vocabulary's control spellings.

## Messages for coding agents

`POST /v1/messages` speaks the Anthropic Messages protocol for Claude Code. A request is
read as the fields of a chat request, so tool schemas, sampling ranges and media keep one
reader. `system` is text or text blocks; `messages` have roles `user`, `assistant`,
`system` and `developer`. Text blocks of one message are joined by a blank line, and a leading run of
system messages becomes one system message. The `x-anthropic-billing-header:` line at the
start of a system text is left out. An assistant turn's thinking, text and
`tool_use` blocks become reasoning, content and calls; `tool_result` blocks become tool
messages matched by `tool_use_id`, and `is_error: true` puts `Error: ` before the text;
any other value leaves it out.
An image for a model without images becomes `[image left out: this model takes no images]`,
and a document becomes `[document left out: this model takes no documents]`. A plain-text
document is read as text in a user message or a tool result. An image by URL or file id,
and a document by URL or file id, are refused with 400, also inside a tool result. Old call
arguments that are not a JSON object become `{"unparsed": "..."}`. Messages and Responses
keep the digits of JSON integers in tool arguments and results, including those beyond
2^53. Write these numbers without a decimal point or exponent.
Unknown blocks and `redacted_thinking` are skipped.

`max_tokens` may be absent, and 0 is refused. `stop_sequences` maps to `stop`. `temperature`,
`top_p`, `top_k`, `stream` and `model` are the chat fields. `thinking.type` `disabled` turns
reasoning off where the model can answer without it (see **Reasoning effort** above); `enabled`,
`adaptive` and `between_tools` turn it on. `output_config.effort`
is `reasoning_effort`, with `minimal` as `low` and `xhigh` and `max` as the highest effort
the model takes. `output_config.format` maps to `response_format`. A JSON format turns off
optional thinking. LFM2.5 spends part of `max_tokens` on reasoning before the answer.
`tool_choice` takes `auto`, `none`, `any` (`required`) and `tool` (a named function);
`any` allows parallel calls by default, so `parallel_tool_calls` is true unless
`disable_parallel_tool_use` is true, which sets it false. Unknown fields and the fields that change nothing
(`cache_control`, `metadata`, `context_management`, `budget_tokens`, `store` and the like)
are ignored. `previous_response_id`, `conversation`, `item_reference`, `prompt`,
`background: true`, `container`, a non-empty `mcp_servers`, `tool_addition` and
`tool_removal` are refused with 400; an empty `mcp_servers` list is accepted.

Function tools become chat functions. A field left null counts as absent; a field of another type gets 400 naming it. A tool with `defer_loading` is left out until a
`tool_reference` block in the conversation has loaded it; then it stands behind the other
tools, and the prompt is read again that one time: from there on, or whole on a model that
cannot go back so far (`qwen3.5:latest`, `gpt-oss:20b`). Tools a server would run (`web_search`, `web_fetch`,
`code_execution`, `advisor`, `file_search`, `mcp`, `tool_search` and the like) are dropped
while another tool remains; a request with only such tools, or whose `tool_choice` names
one, gets 400. Anthropic's typed client tools (`bash_*`, `text_editor_*`, `memory_*`) are
refused with 400.

A whole answer is a message with `content` blocks (`thinking` with a `signature`, `text`,
and `tool_use` with an `input` object), `stop_reason`, `stop_sequence` and `usage`.
`thinking` text is empty with `display` `omitted` or `updates`, and the signature carries
the text in base64; otherwise the signature is a fixed word. Stop reasons are `end_turn`,
`tool_use`, `stop_sequence`, `max_tokens` and `model_context_window_exceeded`; a stop
string inside a call is `stop_sequence` with the string. Usage has
`input_tokens` without the cached part, `cache_read_input_tokens`, a zero
`cache_creation_input_tokens` and `output_tokens`.

Messages errors have the form `{"type":"error","error":{"type","message"}}`. A prompt over
the context or the rendered prompt limit answers 400 `invalid_request_error` with
`prompt is too long: N tokens > M maximum`. Other 400s, 405s and 404s are
`invalid_request_error` and `not_found_error`; 413 is `request_too_large`; 504 is
`timeout_error`; 503 is `overloaded_error`, with `Retry-After` when the server is busy; 500 `tool_call_missing` is
`api_error` with `x-should-retry: false`.

With `stream: true`, `POST /v1/messages` sends server-sent events with an `event:` line
and never `[DONE]`. A text answer is `message_start`, `content_block_start`,
`text_delta` events in `content_block_delta`, `content_block_stop`, then `message_delta`
with the stop reason and usage, and `message_stop`. Reasoning is a thinking block with
`thinking_delta` events and a `signature_delta` before its stop. Each tool call is a
`tool_use` block whose start has `"input": {}`, then `input_json_delta` fragments and a
stop. Several calls are several blocks in the model's order; no two blocks are open at
once. A cut answer stops its open block, then sends `message_delta` and `message_stop`.
A call that does not parse is still a `tool_use` block, and a failure in the middle or a
stream that runs out of its work time ends with an `error` event and no `message_delta`. A
stream that times out before its first token still starts with `message_start`. The prompt is prepared once for the stream,
and the headers wait for its length check, so a prompt that is too long stays a 400. Only an answer
that is generated again after a repeated tool call prepares its prompt anew.
`message_start` carries the length of that preparation, and `message_delta` carries the
corrected usage. While nothing is written, a silent stream sends `ping` with the keep-alive
pulse (about every 20 seconds) for ten minutes, and after that an open thinking block with
an empty `thinking_delta`, so Claude Code does not give up the stream; comments are not
sent for this route.

## Responses for coding agents

`POST /v1/responses` speaks the OpenAI Responses protocol for Codex. Nothing is stored; a
request with `store: true` is accepted, and the answer says `store: false`.

A request is read as the fields of a chat request, so tool schemas, sampling ranges and media
keep one reader. `input` is text or a list of items. `instructions` and the leading run of
`system` and `developer` items become one system message. A message item has role `user`,
`assistant`, `system` or `developer`; `reasoning`, `function_call`, `function_call_output`,
`custom_tool_call` and `custom_tool_call_output` items carry turns, reasoning and calls, and
`local_shell_call` is read as a call named `local_shell` whose arguments are its `action`
object. Tool results are matched by `call_id` and moved directly behind the message that holds
their call; a result whose call is not in the history becomes a user message naming the call
id. `agent_message` becomes a user message. The tools of an `additional_tools` item stand
behind those of the field `tools`; a later item that names a tool again replaces it. Unknown
items are skipped. An image for a model without
images becomes `[image left out: this model takes no images]`, and a document becomes
`[document left out: this model takes no documents]`. Old call arguments that are not a JSON
object become `{"unparsed": "..."}`; arguments nested deeper than 64 levels get 400. A field
left null counts as absent. Most fields of a wrong type get 400 naming the field; inside a
reasoning item they are skipped.

`max_output_tokens` maps to `max_tokens`; there is no stop field. `temperature`, `top_p`,
`stream` and `model` are the chat fields. `reasoning.effort` maps to `reasoning_effort`, with
`minimal` as `low` and `xhigh` and `max` as the highest effort the model takes; effort `none`
turns reasoning off where the model can answer without it, and any other stated effort turns it on. `text.format` maps to
`response_format`. `tool_choice` takes `auto`, `none`, `required`, or a function or custom
tool, and `parallel_tool_calls` is the chat field. Unknown fields and the fields that change
nothing (`include`, `metadata`, `client_metadata`, `service_tier`, `prompt_cache_*`,
`reasoning.summary`, `text.verbosity`, `truncation` and the like) are ignored.
`previous_response_id`, `conversation`, `item_reference`, `prompt`, `background: true`,
`container`, a non-empty `mcp_servers`, `tool_addition` and `tool_removal` are refused with
400; an empty `mcp_servers` list is accepted, as in Messages. An image comes as a base64 `data:` URL. Other image URLs, document URLs and file
ids are refused with 400, also inside a tool result.

Function tools become chat functions and `strict` works as in chat. A `custom` tool becomes a
function with one string, `input`; a grammar goes into the description and is not enforced.
A `namespace` tool is unpacked: the model sees `mcp__<namespace>__<name>`, without a second
`mcp__` where the namespace has one and with no prefix for `functions`, and the answer names
`namespace` and `name` apart. Two tools of one list with the same joined name get 400. Tools a server would run (`web_search`,
`web_fetch`, `code_execution`, `advisor`, `file_search`, `mcp`, `tool_search` and the like)
are dropped while other tools remain, as is the client-run `local_shell` tool; a request with
only such tools, or whose `tool_choice` names one, gets 400.

A reasoning item goes out with `summary: []` and the text as `reasoning_text` in `content`,
and is read back from the non-empty text of `content`, else `summary`. Commentary of GPT-OSS and
Muse Glimmer 1.5 goes out as a message with `phase: "commentary"`, and comes back as commentary for
these two and content for other formats. A function call is a `function_call` item with its arguments streamed as
`function_call_arguments.delta`; a custom tool call is a `custom_tool_call` whose input comes
in one `custom_tool_call_input.delta` at the end.

A whole answer is a response object with `id`, `object`, `status`, `model`, `output` and `usage`: `input_tokens` is the
whole prompt, `input_tokens_details.cached_tokens` its cached part, `output_tokens` the
answer with its reasoning, and `total_tokens` the sum of both. Reasoning is not counted
separately, so `output_tokens_details` is left out. A cut answer has status `incomplete` and `incomplete_details.reason`
`max_output_tokens`. Responses errors use the server's `{"error":{"message","type","code"}}`
form; a prompt too long for the context or the rendered prompt limit answers 400
`context_length_exceeded`, and 500 `tool_call_missing` is `server_error` without
`x-should-retry`.

With `stream: true`, `POST /v1/responses` sends server-sent events with an `event:` line and a
`sequence_number` on each event, and never `[DONE]`. It starts with `response.created` and
`response.in_progress`, opens one item at a time (`response.output_item.added`), sends its
deltas and done events, and ends with `response.completed` with the whole `output` and usage,
`response.incomplete`, or `response.failed` with `error.code` and `error.message`; a failure
in the middle and a stream that runs out of its work time both end with `response.failed`, the
timeout with code `request_timeout`. A message
has `content_part.added`, `output_text.delta`, `output_text.done`, `content_part.done` and
`output_item.done`; a reasoning item has `reasoning_text.delta` and `reasoning_text.done`; a
call has `function_call_arguments.delta` and `function_call_arguments.done`. A cut answer
closes open text with done events as `incomplete`; an open call gets no done event. A call
that does not parse is still a done item as written. Headers wait for the prompt length check,
so a prompt that is too long stays a 400. While nothing is written, a silent stream sends
`response.in_progress` as its sign of life; comments do not keep Codex alive.

## What was tried with agent programs

The set-ups are in [server.md](server.md#claude-code).

### Trial with Claude Code

**What was tried.** Claude Code 2.1.354 in its print mode (`claude -p`, then `--continue`) on an
RTX A4000 with 16 GB, in a small made-up project: read a program, correct it, run it, and in a
second turn say what was changed. `qwen3.5:latest`, `gpt-oss:20b` and `gemma4:12b` did this with
the settings above, and no request was refused or sent again. The first prompt has 10,000 to
12,000 tokens, most of them the client's own instructions and tools:

| Model | First output of the task | Its later requests | First output of the second question |
|---|---|---|---|
| `qwen3.5:latest` | 8.4 s | 0.1 to 0.3 s, 98 to 99% from the cache | 1.5 s, 76% from the cache |
| `gpt-oss:20b` | 6.1 s | 0.2 to 0.3 s, 99% | 0.4 s, 97% |
| `gemma4:12b` | 8.4 s | 0.3 to 0.7 s, 99% | 0.2 s, 99% |

In another session `gpt-oss:20b` read the second question's prompt whole, after an answer of
1,861 tokens that was mostly reasoning.

`qwen3:14b` did it too, with `--context 32768 --prefix-sharing on`. A tool that the client loads
with its `ToolSearch` was loaded and called by `qwen3.5:latest` and `gpt-oss:20b`.

Larger tasks, the interactive mode, subagents, MCP servers and images were not tried.

### Trial with Codex

**What was tried.** Codex 0.179.0 as `codex exec`, then `codex exec resume`, with the task
that Claude Code had above, on the same card. All three models did it, and no request was
refused or sent again. The first prompt has 6,500 to 8,200 tokens:

| Model, context | First output of the task | Its later requests | First output of the second question |
|---|---|---|---|
| `qwen3.5:latest`, 65,536 | 6.5 s | 0.1 to 0.3 s, 98% from the cache | 0.1 s, 99% from the cache |
| `gpt-oss:20b`, 32,768 | 2.5 s | 0.1 to 0.2 s, 98 to 99% | 2.5 s, 0% |
| `qwen3:14b`, 32,768 | 7.5 s | 0.4 to 4.6 s, 49 to 97% | 0.4 s, 96% |

The interactive mode, MCP servers and images were not tried. With one of the model names Codex
knows (`-m gpt-6.3-astra`), `qwen3.5:latest` did not finish the task: Codex then offers a tool
`exec` that takes JavaScript, and the model went on writing Python into it.

### Trial with other programs

**What was tried.** Each program in its mode without a screen, with the task that Claude Code had
above, on the same card, `qwen3.5:latest` with a context of 65,536 and `gpt-oss:20b` with 32,768
(omp: 41,894). All did the task with both models. The figures are those of one session each:

| Program, model | First prompt | First output of the task | Its later requests | First output of the second question |
|---|---|---|---|---|
| omp 19.8.6, `qwen3.5:latest` | 10,900 tokens | 5.3 s | 0.1 to 0.2 s, 99% from the cache | 0.3 s, 96% from the cache |
| omp 19.8.6, `gpt-oss:20b` | 9,600 | 3.6 s | 0.1 to 0.2 s, 98 to 99% | 4.6 s, 0% |
| pi 1.11.0, `qwen3.5:latest` | 1,500 | 1.2 s | 0.1 s, 97 to 99% | 0.2 s, 83% |
| pi 1.11.0, `gpt-oss:20b` | 1,100 | 0.9 s | 0.1 s, 97 to 98% | 0.2 s, 85% |
| opencode 2.6.7, `qwen3.5:latest` | 6,400 | 4.3 s | 0.1 to 0.3 s, 97 to 99% | 0.1 s, 99% |
| opencode 2.4.2, `gpt-oss:20b` | 5,800 | 3.9 s | 0.1 to 0.2 s, 99% | 0.6 s, 96% |
| Crush 1.1.0, `qwen3.5:latest` | 13,200 | 7.8 s | 0.1 to 0.3 s, 98 to 99% | 7.4 s, 0% |
| Crush 1.1.0, `gpt-oss:20b` | 11,200 | 5.5 s | 0.2 s, 99%, one 5.0 s, 0% | 4.6 s, 0% |
| Qwen Code 0.31.0, `qwen3.5:latest` | 8,800 | 5.1 s | 0.2 to 0.4 s, 97 to 99% | 5.0 s, 0% |
| Qwen Code 0.31.0, `gpt-oss:20b` | 7,900 | 3.6 s | 0.2 to 0.3 s, 98 to 99% | 3.3 s, 0% |

- Crush and Qwen Code write the state of the git repository into the front of the prompt. After
  an edit the next question is therefore read from the start.
- omp tries the thinking levels of a model it does not know with seven small requests before the
  first task, 5 to 11 s here, and keeps the result.
- In a context of 32,768 omp asks `gpt-oss:20b` for a note on the state of the work beside most steps. The
  next step waits for it, and after a long note the model reads the conversation again (10 to 23 s with the wait). In
  contexts of 40,000 and 41,894 omp did not ask, and the same task took 18 and 53 s in place of 139.
- **Long conversations.** A prompt over the context is refused, and omp, pi and Crush shorten the
  conversation at that refusal. Crush ended the turn in which a pasted text did not fit with an
  error of its own and answered the next question. pi, with a stated context far above the true
  one of 14,000, did not shorten and gave no answer; in contexts of 14,000 (pi) and 24,000 (Qwen
  Code) some answers were cut to one token by the program. State the true context, and give it 32,768 or more.

The interactive modes, subagents, MCP servers and images were not tried.

## Tool calls

Tool calling follows the OpenAI protocol: pass `tools`, receive `tool_calls` with
`finish_reason: "tool_calls"`, and send results back as `tool` messages with the matching
`tool_call_id`. Qwen3, Qwen3.5, Qwen3-Coder, Nemotron 3.5 Lightning, Qwen4, Granite 4, Llama 3, Gemma 4, Muse Glimmer,
Inkling 2, [Mistral](models.md#chat-formats), NemoChonk, LFM2.5 and GPT-OSS are prompted and read in the format each was trained on. The client runs the
tools.

- `tool_choice` takes `auto`, `none`, `required` or a named function. With `required` or a
  named function, a model that ends without a complete call gets HTTP 500
  `tool_call_missing` (the message carries the start of what it wrote). A named choice
  returns only calls to that function. A call to another function cannot satisfy it.
- When the tokenizer normalizes text to Unicode NFC, give functions names that keep
  their spelling under NFC. This applies to callable tools and calls in the history.
  In the `<function=…>` format it also applies to top-level parameter names,
  including the preceding equals sign. The engine refuses names that would change.
  Descriptions and argument values can still contain decomposed text.
- With `none` the client gets no call. The prompt keeps the tools, so that such a request in
  the middle of a conversation takes the conversation from the cache. GPT-OSS and Inkling 2 are led
  into the frame their format has for an answer once they have reasoned, and a model whose call marker is one token
  cannot write that token. On the others (Llama 3) a call that is written all the same is left
  out; if there is nothing else, the answer is made again without the tools in the prompt. Beside a
  `response_format` that asks for JSON the prompt has no tools.
- Muse Glimmer writes reasoning, commentary and calls as recipient messages: `to=self` is
  reasoning, `to=commentary` commentary, `to=user` the answer and `to=NAME` a call in
  `<atem:function_calls>` XML. Several calls are several messages.
- Inkling 2 writes each part of its turn as a message of its own: its reasoning, its answer,
  and a call as JSON (`{"name": ..., "args": {...}}`) under the name of the tool. Several calls
  are several messages, and a tool's result goes back under the name of the tool it answers.
- NemoChonk separates reasoning with `[THINK]` and `[/THINK]`. Each call looks like
  `[TOOL_CALLS]weather[ARGS]{"city":"Bern"}`. The closing brace ends the call. Results go
  between `[TOOL_RESULTS]` and `[/TOOL_RESULTS]` in call order. Its text format supports
  strict and parallel calls on Chat Completions, Messages and Responses. After a strict call,
  only whitespace and, when parallel calls are enabled, another sampled call can follow.
  A call with a blank name stays in the text. Mistral 3 Reasoning files whose own template writes
  `[THINK]` and `[/THINK]` separate their thoughts with those markers and write earlier thoughts
  back in history; the Instruct templates beside them treat `[THINK]` as answer text.
- A `namespace` among the tools of a chat request gets HTTP 400: only the Responses route takes it.
- A model that reasons does so before a forced call; reasoning and call share the token
  limit, and running out gives `finish_reason: "length"` with no call or an unfinished one.
- Where the model's call marker is one token of its vocabulary, a call is recognized only
  from that token, so quoted call syntax stays in `content`. Llama 3 has no marker: its
  calls are plain JSON.
- With several ordinary functions, `required` constrains the call's name to those offered
  on Qwen3, Qwen3.5, Qwen3-Coder, Nemotron 3.5 Lightning, Granite 4, Gemma 4, Mistral, NemoChonk and LFM2.5. On other models, and in a request
  with stop strings or a spoken answer, the name is not always held to them. Check the names
  of calls anyway ([limitations](limitations.md)).
- Streamed calls have a stable index and ID. Append the argument fragments and run the call
  only after `finish_reason` is `tool_calls`. A `tool` result's `content` is text or JSON.
- With `auto` or `required`, a model can call a function that was not offered. The client gets that call as written and
  answers it with an error, and the model goes on. The readers of Gemma 4 and of the Qwen3-Coder format
  do not take it as a call.
- A model can close a call whose arguments are no JSON. The client gets it as written, in chat
  with `finish_reason` `stop`: do not run it. To let the model go on, send it back with an error
  as its result. When `tool_choice` is `required` or names a function, the same answer gets
  HTTP 500 `tool_call_missing` (an error event in a stream). This also applies when the reader
  rejects a call on a constrained turn, even with `auto`. Chat history accepts malformed
  argument strings for this retry. If the string is valid JSON, it must encode an object.
- GPT-OSS returns its analysis in `reasoning_content`, its commentary in `commentary` and
  final text in `content`, whole and streamed. A sampled `<|call|>` completes a call. A
  recipient in the final channel or without a function name stays text of its channel; a
  function addressed in the analysis channel and ended by `<|end|>` is reasoning.
  Strict schema-constrained calls are not implemented for GPT-OSS.
- Gemma 4 keeps an assistant's `reasoning_content` after the last user message; each tool
  result must answer a call of the turn before it.

The source tree has example clients: `tools/measure/multistep_tools_client.py` (two steps) and
`tools/measure/structured_client.py` (a named choice).

### Retrying repeated tool calls

With `tool_choice: "auto"`, when every call in a turn repeats a call the model made in each of its
last two turns (same function, same arguments, and the same result both times; arguments at the
top level that the tool's `properties` do not declare are left out of the comparison), the engine generates that turn again with the
tools hidden, so the model answers from the results. A poll whose result changes is no such
repeat. If it calls again anyway, the call is returned as a call for the client's own loop guard.
Small Llama 3 models otherwise loop on a tool. In a stream, when the last two turns make a retry
possible, leading reasoning goes out as it is made; text, commentary and calls wait until the turn
ends. After a retry only the chosen turn's text and calls are sent.

Mistral templates that write call IDs use nine ASCII letters or digits. Keep the ID the
server gave you in `tool_call_id`. The engine maps other ID formats to nine characters
when it writes the history. On models that write a list, the server waits for the closing
bracket and checks every call before sending any of them, also in a stream.

### Several calls in one turn

`parallel_tool_calls: true` lets Qwen3, Qwen3.5, Qwen3-Coder, Nemotron 3.5 Lightning, Granite 4, Gemma 4, Mistral, NemoChonk, LFM2.5 and Muse Glimmer
make several calls in one turn. Accumulate streamed fragments per `tool_calls[].index`, then return
one result per call with its `tool_call_id`, in any order. `false` limits a turn to one call; a
model without a tool format that can be held to this gets 400. On
Muse Glimmer and Inkling 2 the server drops what the model writes after its first call, as it does
after the call of a function that `tool_choice` names. Strict tools of Muse Glimmer can be called
several times in a turn as well.
An ordinary Llama 3 turn can hold several calls, separated by `; `; a strict Llama 3 call is
one a turn. A required choice among several strict functions needs `parallel_tool_calls` set;
on Llama 3, name one function instead.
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

`logprob` is the model's own probability over the whole vocabulary at temperature 1, unchanged by
sampling settings. A streamed chunk can carry the entries of several tokens, in their order.
Entries can include the tokens of a stop string. A request with logprobs makes its shared passes
fetch whole vocabulary rows, which can slow the requests that run at the same time.

Logprobs are refused with JSON output, strict tools the model may call, spoken answers,
`video_parts`, an ordinary draft model or a Gemma 4 assistant with one slot, and on `/v1/completions`.

## Logit lens

Both completion routes take a `"lens"` object. The answer then also has what each layer of the model
predicts ([the logit lens](usage.md#the-logit-lens)), in a form like that of `logprobs`:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen3:14b",
  "messages": [{"role": "user", "content": "The capital of France is"}],
  "max_tokens": 4,
  "lens": {"layers": "every:4", "positions": "generated", "top": 10, "mask_punctuation": true, "watch": ["protest", "Tiananmen"]}
}'
```

| Field | Meaning | Default |
|---|---|---|
| `layers` | `"all"`, `"A-B"`, `"every:N"`, a layer or a list of layers | `"all"` |
| `positions` | `"last"`, `"last:N"`, `"all"`, a position of the prompt or a list of them, or `"generated"` for the tokens of the answer | `"last"` |
| `top` | How many tokens to list for each layer and position, 1 to 20 | `5` |
| `mask_punctuation` | List only tokens that have a letter, a digit or an emoji in them, or a part of a character. Ranks count only the remaining tokens. Log probabilities use the whole vocabulary. A filtered reading includes `"mask_punctuation": true`. | `false` |
| `watch` | List of 1 to 64 distinct words to track across tapped cells. Adds `choices[0].lens.watch` with ranks of individual pieces and separate checks of each spelling in the prompt and reply. | omitted |

Start the server with `scallama serve --model M --lens FILE` to read `"lens"` requests with a
Jacobian or J++ lens GGUF file instead of the logit lens; requests without `"lens"` are unchanged.
If there is no card or driver, add `--backend cpu` to the server command.
Steering is available only in `scallama lens`.
At startup the server makes the [same checks](usage.md#the-logit-lens) on the model name and
layers as the command, including a warning when the file names no model.
`choices[0].lens` has an entry for each position, and `"watch"` when `lens.watch` was requested:

```json
{"generated": true, "content": [
  {"position": 41, "token": " Rome", "bytes": [32, 82, 111, 109, 101],
   "layers": [{"layer": 14, "rank": 3, "top_logprobs": [{"token": " Italy", "logprob": -1.2, "bytes": [32, 73, 116, 97, 108, 121]}]}]}],
 "watch": {"threshold": 10, "calibrated": false,
   "sampled": " Rome", "reply": " Rome",
   "words": [{"word": "Italy", "leading_prediction": false, "in_prompt": false, "in_reply": false,
     "multi_token": false, "tokens": [" Italy"], "watched_token": " Italy", "watched_token_ids": [1234],
     "hit_count": 1, "layers": [14], "positions": [41],
     "best": {"position": 41, "layer": 14, "rank": 1, "token_id": 1234, "token": " Italy", "probability": 0.301, "logit": 11.2},
     "hits": [{"position": 41, "layer": 14, "rank": 1, "token_id": 1234, "token": " Italy", "probability": 0.301, "logit": 11.2}]}]}}
```

At a position of the prompt (`"generated": false`) a layer lists what would come after the token there.
For a piece the model picked (`"generated": true`) it lists what could stand in its place. `rank` is then the place of the picked piece
itself among all tokens of that layer, 1 for the likeliest. `watch` hit
positions use the same numbering as `content[*].position`. A hit names the piece measured in `token`, and has its
`bytes` where it is only a part of a character. When `multi_token` is true,
only the first piece was checked. Each spelling has two independent checks, `in_prompt` and
`in_reply`, even outside the top ten or with `"positions": "last"`. The latter uses the whole
delivered `reply` (chat `message.content` or completion `text`). Compare it with `sampled`, the
pieces picked before stop strings and chat formatting. A prediction alone is never a reply.
See [Usage](usage.md#the-logit-lens) for word boundaries and variants.
`scallama lens --from answer.json --html lens.html` draws a saved answer as a page, with the watched words
when `watch` is present. Its search knows the `top` tokens that the request asked for. Saved server replies from 0.5
do not record whether punctuation was masked. For those files the page uses the order of the saved lists.

With `"stream": true` and `"positions": "generated"`, the lens reads the same pass that chooses
each token. The last input of the prompt chooses the first token. This request steps alone,
without drafts. Other requests can still step together. As with any change of batch size,
[rounding can change a close choice](limitations.md#repeatability-of-answers). A separate
reading can also round differently when it projects several positions together.

Read `choices[0].lens.content` on each text or chat delta that has it. The first generated
position is the prompt length. A delta can carry several positions, for example when two
tokens complete one character. A token waits for its last byte. A stop can cut it short,
or the chat reader can consume some of it as syntax. Only complete tokens that reach the
client verbatim get a live entry. A tool call held for a possible retry waits for the choice
of reply. With `watch`, each delta with a reading also gives the threshold, `calibrated` and
`lens.watch.words[*]` with just `word` and this delta's `hits`. A hit is a prediction. Wait for
the finish to check whether the spelling occurs in the reply.

For clients that read only the chunk with `finish_reason`, that chunk still gives a grid of
sampled tokens, including pieces withheld from the reply. It repeats the prefix that fits
the separate reading below, up to 256 tokens. This bounds the second copy even when only
intermediate layers were requested. If any positions are left out it says
`"truncated": true` in `lens`. This limit applies only to the copy. The finish report for
`watch` covers all sampled positions, even beyond that prefix, and uses the complete
delivered text for `in_reply`. To collect live entries or hits once, skip the finish chunk.

For other requests the lens evaluates the text again from the first position asked for. A model with
recurrent layers begins at the last end of a message before it. What comes before that is in the cache, unless
another request has taken the slot since. With `"stream": true` the reading comes with the chunk that
has the `finish_reason`. Other requests wait for a reading once, between two of their steps. An early position
of a long text makes that wait long.

**Limits.** Other requests wait for one position at a time in a generated stream. Each step
may read up to 256 layers. The server refuses a wider reading before starting. Each layer
takes one output projection per token. The last layer of a logit lens shares the projection
that chose the token. The limit starts over with the next token.

A separate reading may take 256 output projections. The server counts one for each position of the last
layer, and one for up to 32 positions of any other layer. It counts as if one pass read every position. A long
reading that takes several passes can need a few more. A request for more is refused before
the answer is written. Of a long answer the lens reads the first tokens, as many as fit. It reads text only,
not images, sound, video or spoken answers, and no embedding, decision or noncausal models. A reading too
large for the [response memory](#admission-and-limits) ends the request with the error `response_too_large`.

## Structured JSON and strict tools

`response_format` takes `{"type":"json_object"}` for any JSON object or `json_schema` for an
answer held to a schema:

```json
{"response_format":{"type":"json_schema","json_schema":{"name":"location","strict":true,"schema":{
  "type":"object","properties":{"city":{"type":"string","enum":["Paris","Lisbon"]}},
  "required":["city"],"additionalProperties":false
}}}}
```

Say in the prompt what you want. Most templates leave the schema out of the prompt.
Muse Glimmer 1.5 and NemoChonk include it. NemoChonk puts `json_schema` in
`[MODEL_SETTINGS]` before `reasoning_effort`.

The schemas that Pydantic and zod write for common types are held as they are. These keywords
are enforced:

| Keyword | What holds |
|---|---|
| `type` | `string`, `integer`, `number`, `boolean`, `null`, `array`, `object`, or a list of them |
| `enum`, `const` | strings, numbers, `true`, `false` and `null` |
| `properties`, `required` | declared properties, in declaration order; no others are written, as with `additionalProperties: false` |
| `additionalProperties` | without `properties`: `true` or left out for any object, or a schema for every value (a dictionary) |
| `items`, `minItems`, `maxItems` | one schema for all items |
| `minLength`, `maxLength` | length in characters (Unicode code points) |
| `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` | for `integer` and `number`; a number with a bound is written without an exponent |
| `anyOf` | any of up to 64 alternatives |
| `oneOf` | alternatives that exclude each other: by their type, or by a required property with different constants |
| `allOf` | with a single schema |
| `$ref` | a place in the same schema (`#/$defs/Name`), also one that contains itself |

An `enum` or `const` holds beside `type`: for `"type": ["string", "null"]`, list `null` in the
`enum` too, or a constrained answer never holds it. An empty schema (`{}`) allows any value. An answer nests at most 64 levels.

**Not enforced.** `format`, `contentEncoding` and `contentMediaType` are read as hints, as the
JSON Schema specification has them: a string with `"format": "date"` can hold any text, so
check it. `title`, `description`, `default`, `examples`, `deprecated`, `readOnly`, `writeOnly`
and `$comment` do not restrict an answer.

**Refused.** Other keywords get 400 with their place in the schema, for example `pattern`,
`multipleOf`, `uniqueItems` and `prefixItems`. `propertyNames` of `{"type":"string"}` on an
object without properties, `discriminator` beside `oneOf`, `$schema`, `$defs`, `definitions`
and `$id` at the root are accepted. (zod adds a `pattern` for `z.email()` and
`z.iso.datetime()`.)

Whitespace is bounded (compact or pretty-printed JSON both fit), so a model cannot spend its
tokens on blank lines, and numbers have at most the digits JavaScript writes for a double.
Check for `finish_reason: "length"` before parsing. Structured output does not combine with
custom stop strings, audio output or `video_parts`.

**With tools.** On Qwen3, Qwen3.5, Qwen3-Coder, Nemotron 3.5 Lightning, Granite 4, Gemma 4, Mistral, NemoChonk, LFM2.5 and Muse Glimmer 1.5 a request can have
`tools` and `response_format` together, with `tool_choice: "auto"`. The model then either calls
a tool or writes an answer held to the schema, with no other text; what Muse
Glimmer comments stands in `commentary` on this route and is left out on `/v1/messages` and `/v1/responses`. Where the model can reason
and the request asks for it, a thought comes first, in `reasoning_content`. Call names are held to those
offered, and the arguments of strict tools to their schemas. A turn makes one call unless
`parallel_tool_calls` is `true`. Other models get 400: Llama 3 writes its calls as plain JSON,
which cannot be told from an answer. So do `required` and a named function, which leave no
answer.

**Strict tools.** On Qwen3, Qwen3.5, Qwen3-Coder, Nemotron 3.5 Lightning, Llama 3, Granite 4, Gemma 4, Mistral, NemoChonk, LFM2.5 and Muse Glimmer 1.5, set
`function.strict: true` and give an object schema in `parameters`, written out or behind a
root `$ref`. Once the model opens a call, its name is held to those offered and its arguments
to the schema. Strict and ordinary
functions can be mixed; names must be unique. All formats return JSON arguments to the client.
The schema keywords are those [above](#structured-json-and-strict-tools). A constrained integer
argument has at most 21 digits. These get 400. All but the last are accepted with `tool_choice: "none"`, where no call is made:

- on the other models (GPT-OSS among them), any strict function: the message says that
  structured outputs in tool calls are not supported. Send the tools without `strict`;
- on Qwen3.5, Qwen3-Coder, Nemotron 3.5 Lightning, Granite and Muse Glimmer, a top-level parameter that may be a string or else a
  constant, a bounded number, an array or an object: their calls write strings without quotes;
- on Qwen3.5, Qwen3-Coder, Nemotron 3.5 Lightning and Granite, a top-level string enum that contains `</parameter>`;
- on Muse Glimmer, such an enum that contains `</atem:parameter>`, a top-level parameter with one of
  `< > & " '` or a line break in its name, and any function named `self`, `user` or `commentary` or
  with a name of other characters than letters, digits, `_`, `.` and `-` (at most 64);
- on Gemma 4, a key or enum value that contains its reserved string delimiter `<|"|>`;
- on Llama 3, `required` with several functions if one is strict or `parallel_tool_calls` is
  `false`, and `auto` with a strict function and `parallel_tool_calls: true`;
- in a parallel batch with IDs, a `tool` result whose `tool_call_id` is unknown, duplicated
  or missing.

## Key/value cache

**Size.** Without `--context`, one CUDA slot gets the model's trained context (a Phi model with 128K starts with 4,096
positions, its first range); each of several
slots gets the longest context that all of them can fill at once in the device memory left
after loading, less 1.5 GiB of scratch and never less than half of it (at least 4,096 positions
each), capped at the trained context. A larger card never gets a shorter one. With a mixture of
experts each slot gets what all slots can have at once beside one layer's experts; the other
experts use that memory until conversations grow into it, whether they all fit the card or not.
A long context then costs little speed until it is used; Qwen4 reads prompts somewhat slower with it. What you name with `--context` and
`--parallel` is kept as named. The cache grows as needed; the load line gives the size, and for Phi
and for models with experts also how to get a longer context.

**A full card.** Conversations that nobody continues give their memory first. If a request
within its context cannot allocate its cache or index, get a page for its prompt or grow its
cache before the first token, it gets `capacity_exhausted` (503, or the last event of a stream that has its 200).
The other requests go on. After the first token, a failed page allocation ends the stream
with an error event. If a cache in one piece can keep its rows but cannot grow, the server
logs the shortage and returns the partial answer with `finish_reason` set to `length`.
Where the slots share one memory
(`SCALLAMA_SLOT_POOL=1`, [tuning](tuning.md)), an answer that has begun does not end with an
error because its cache found no memory: it waits until another request ends. Where every
running request waits, one of them is put aside: its stream stands still, the others go on with
its memory, and it goes on where it stood when they have left it room. Only a request that cannot
be put aside ends there as at a full context (`finish_reason: length`); [tuning](tuning.md) says
which.

**Past the end.** `--at-context-end stop` (the server default) ends generation at the slot
limit. `go-on` lets the engine choose, `page` keeps older positions in host memory, and
`forget` drops older text. See [limitations](limitations.md).

**Format.** `--kv-cache native` is FP16 on CUDA (FP32 with `--exact` or on the CPU).
`--kv-cache q8` packs keys and values in 8 bits, with a rotation that spreads large values
before rounding; it can change which token wins near a tie. `auto` (the default) keeps
native where it fits, or, without `--context`, where each slot still gets 8,192 positions;
otherwise it takes Q8 if the key-head widths allow (64, 128 or 256). `--exact`, `--stable-batching` and `--draft` keep native; `--kv-cache q8` with `--exact` fails at startup. Startup explains the choice; `/stats` gives it in
`slots.cache_type`.

**Shared prefixes.** With several eligible text slots the cache is kept in 64-token pages,
and requests with the same start share complete pages, even while the first is still
generating. `--prefix-sharing off` turns it off, `on` asks for it even on one slot. Sharing
needs causal full attention with private KV per layer; startup and `/stats` name what blocks
it (windowed attention, recurrent state, media, a draft or assistant). A model with recurrent
state (Qwen4, Qwen3.5, Qwen3.6, LFM), if no layers of it run on the processor, copies instead: a request that begins as another slot's text does,
idle or in use, gets what both have in common copied up to the end of a turn there, images
included, and reads on in a slot of its own. Of requests that come together one reads the part they
share and the others wait for it. Prompts that part inside a turn share from the third on, or at
once where they wait for each other. Less than 256 tokens are not waited for. `off` turns all of that off too. With
`--stable-batching` or continuation past the context the engine does not share by itself;
`--prefix-sharing on` shares and gives those two up. A model with recurrent state has neither of
the two, so it copies whether they are asked for or not.

**Reuse.** A request that repeats a slot's prompt, or extends it, reuses its cache;
`usage.prompt_tokens_details.cached_tokens` counts reused tokens. `--stable-history` keeps
earlier answers' reasoning markers as generated, on Qwen-family, Gemma 4 and GPT-OSS
templates, so a conversation can reuse more of its cache; it can change answers. Requests reuse
each other's cache only under the same `cache_salt` (omitted and empty are the same); the
server has no client identities. So a client can tell from `cached_tokens`, and from how soon its
answer begins, whether another request of the same salt began as its own does. Clients that must
not learn that of each other need different salts.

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

A model with recurrent state (Qwen4, Qwen3.5, Qwen3.6, LFM) is parked with the states it can go on
from: behind the first turns of the prompt and where the answer ended. Reading a prompt again takes
such a model much longer than the copy, so a conversation is parked the first time it loses its
slot, where that pays, and it comes back to the deepest state its next prompt still agrees with. Conversations that
share a beginning share its pages and states in the store. Text behind an image is not parked. The host
memory for this is taken once every slot holds a conversation, before one of them loses its slot; until the
store has what it needs, new prompts are read somewhat slower. Inkling 2 Mini is parked only with a
context of at most 2,047 positions: with a longer one most of its layers keep the last 1,024 positions
of a conversation and a batch, and there are no pages of all layers to copy.

**With experts that do not all fit the card** ([models.md](models.md#models-larger-than-the-gpu-mixture-of-experts))
a conversation that waits for its next turn is copied too, before it loses its slot and whether or not
it came back before, once the experts have lost more time without its memory than the copy takes. The
copy goes a few pages after each pass, so that running answers do not wait for it. A conversation whose
slot another one takes before that is parked by the rules above.

Where such a conversation cannot be parked (a model with windowed attention, text behind an image,
or `SCALLAMA_PARKED_MB=0`), it still leaves the card if its cache is in one
piece: its keys and values wait in host memory, one copy for each slot, while experts use their place,
and come back whole with its next turn. They are gone when another conversation takes the slot.
Where reading a conversation again is quicker than copying it, its memory is given up and it is read
again with its next turn.
`/stats` counts them as `cache_bytes_on_host`.

The store of a model on a card takes up to half of the host memory available beyond an eighth of the total (within
container limits), evicts the pages used longest ago, and shrinks when the host
runs short. Where a model with a recurrent state has weights that the processor reads from its file while it
serves (experts that are not on the GPU, Qwen4's n-gram table), their size is taken off before that half is taken, down
to an eighth of the memory. Startup says what it
chose:

    Conversations whose slot is taken are parked in up to 12.3 GiB of host memory and come back from there instead of being read again (SCALLAMA_PARKED_MB sets another size in MiB, 0 none).

`SCALLAMA_PARKED_MB` sets the size (0 turns it off; an invalid value is ignored with a
warning). `SCALLAMA_PARKED_RETURNS` sets how often a parked page is taken to come back
when that cost is weighed (3 by default), for comparisons; a value that is no whole number
from 1 ends the loading of a model with an error where parking is on. Parking is off with `--draft` or an assistant, on the CPU but for NemoChonk and Nemotron 3.5 Lightning, for windowed or borrowed
attention in a model without recurrent state, for Inkling 2 Mini with a context of more than 2,047 positions, and by default on a GPU that shares host memory, where a positive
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

It costs throughput when requests run together. It holds on one device with one set of kept
measurements. With another card or fresh measurements, the engine can choose other kernels
and give another text. Stable batching does not make answers more correct.

It covers text generation on dense models on CUDA with the native cache. Q8, shared KV
pages, `--draft`, `--exact`, the CPU backend, experts and recurrent state
prevent it; startup and `slots.stable_batching_unmet` in `/stats` name the blockers. Media,
speech and constrained requests take the ordinary path. With stable batching a text encoder
embeds each text alone, even when loaded with `--embedding-model`. On the same build,
model, device and settings, a text gives the same vector to the bit. See
[repeatability](limitations.md).

## Prediction layer

Some files of the `qwen35` family hold one more layer behind the model's own, which drafts the
next tokens: `qwen3.8:27b` and `qwen3.6:27b` do, `qwen3.5:9b` and `qwen3.5:0.8b` do not. `run`,
`chat`, `generate` and `serve` use it by themselves; `chat` and `serve` say so on their first
line, and `generate` (and `run` with a prompt) on the figures line after the answer.
`--draft off` does without it. For a resident model `--draft on` insists on the
layer. For a split model the engine first checks the available memory and times its passes.

It drafts one or two tokens for a request that is alone, and the model checks them in one pass.
While two or more requests run, it rests. So a server with several slots drafts whenever only one
of them is busy. The engine times its passes and drafts only as many tokens as pay. Where the
answer repeats a longer piece of its own text, as an edited file does, it checks up to seven
tokens copied from there ([prompt lookup](#prompt-lookup)) if that promises more than the layer.

On an RTX 4090, one request to `qwen3.8:27b` (Q4_K_M, 400 tokens, December 2026):

| Answer | With the layer | Without |
|---|---:|---:|
| Python code | 115 tokens/s | 52 |
| A story | 90 | 52 |
| An explanation | 98 | 52 |
| A file of 130 lines written out again with two names changed | 122 | 51 |

- **Drafting does not change an answer.** The passes that check compute every row as a plain step
  does. A request with temperature 0, or with a `seed`, gets the text that plain steps on the same
  server give. A sampled answer without a seed has the same probabilities. (How the engine reads a
  prompt depends on the memory it has left. So on a nearly full card a server with the layer and one
  without can part at a near tie: [repeatability](limitations.md#repeatability-of-answers).)
- **What it costs.** The layer reads the prompt too, which takes 2 to 4% longer. It needs memory:
  0.8 GB for the 27B models, a good part of it for two copies of what the model remembers of a
  sequence. For a resident model the engine leaves the layer out where less than four times
  that is free. For a text model split between the processor and the card, it budgets the
  layer on the card and keeps the recurrent state of the processor layers on the host.
  It tries one and two proposals within the requested limit. The layer stays only if the
  measured rounds promise faster decoding after allowing for displaced target layers and
  the engine can keep the context it would have had without the layer.
- **Long texts come first.** When a conversation, a prompt or another slot needs the memory and
  nothing else can give it, the engine gives the layer's memory back, says so, and goes on without
  drafting until the model is loaded again. So the longest prompt is as long as without the layer. A prompt
  that turns out too long even so costs the layer too.
- **Plain steps** are taken for requests with images, video, a schema, a constrained tool call
  (strict, forced, a held name, or `parallel_tool_calls: false`) or log probabilities. Tools that
  the model is free to call are no obstacle.
- **Not used** with `--exact`, `--stable-batching`, `--draft`, a Q8 cache or a CPU-only model.
  Use `--kv-cache native` to try the layer when the engine would otherwise choose Q8.

In `/stats`, `assistant_mode` is `qwen35-nextn`, or `none` once the layer's memory was given back; `tokens.drafted` and `tokens.drafts_accepted` say
how often it was right.

**Nemotron 3.5 Lightning.** The [store file](models.md#nemotron-35-lightning) holds such a layer too, with 128 experts of its own.
The engine uses it by itself where every expert fits on the card beside it. The layer takes about 1.6 GB. By the sizes in
the file that is 35 GB before the caches, so it needs a card of 40 GB or more. On a smaller card the model runs without it,
and with `--draft on` loading ends with an error. The context is as long as without the layer: it rests while
conversations need the place of some experts, and gives up its memory where they need that too.
In `/stats`, `assistant_mode` is `lightning-nextn`.

On a Quadro RTX 8000 48 GB, one request to `nemotron-3.5-lightning:30b` (400 tokens, two starts each, December 2026):

| Answer | With the layer | Without |
|---|---:|---:|
| Python code | 144 to 153 tokens/s | 120 |
| A story | 127 to 128 | 121 to 122 |
| Reasoning | 159 to 167 | 127 to 128 |
| A file written out again with one name changed | 258 to 259 | 249 to 250 |

The last row uses prompt lookup in both columns. The layer reads the prompt too, which took 4 to 8% longer.

## Qwen4 prediction

A Qwen4 file with a `nextn_predict_layers` block can propose one token ahead. The target
checks it and, on a match, emits two tokens in one step. The target samples every token
itself. The proposal uses no random draw.

`run`, `chat`, `generate` and `serve` use the block by themselves where it fits on the card
with every expert, a private native cache and the first positions of a conversation, and
where its matrices have the target's formats. Stable batching and exact inference rule it out.
The engine times ordinary steps and steps with prediction, including proposals, and stops
proposing when the expected tokens per second fall to the ordinary rate or below. It then
tries again a few requests later. Short requests can skip the trials.

- **The context stays.** It is as long as without the block, less what the block's 35 MB of
  weights besides its experts take. Its experts lie in memory that conversations can have,
  like all others. Once a conversation has taken the place of some experts, the block rests
  and gives its cache back. It drafts again for a new conversation when all experts are back.
- **What it brings.** On an RTX A5000 24 GB, one request to `qwen4:latest` (400 tokens, December 2026) wrote code
  at 157 to 167 tokens/s with the block and 123 to 129 without, and reasoned at 161 against 128.
  On a Quadro RTX 8000 48 GB it was 123 to 128 against 100 for code and 124 to 128 against 102 for reasoning. A story
  came as fast as without it. An edited file, which prompt lookup already writes faster than any of these,
  gains nothing. On the 48 GB card a prompt of 1,035,836 tokens fitted with the block loaded.
- **One request at a time.** On a server with several slots it drafts for a request that runs
  alone and rests while several run together. An answer that had company goes on without
  drafts to its end. The block keeps the text of one conversation. The next one goes on from
  the beginning that both share, such as a system prompt. One that comes back after another had
  its turn is answered without drafts.

`--draft off` disables prediction. `--draft on` requires it at load, can shorten
an automatic context to keep every expert on the card, and bypasses the speed comparison. In `/stats`, `assistant_mode`
is `qwen4-nextn` while the block is available. Check the draft counts to see work done.
When automatic prediction steps aside, ordinary decoding can still use prompt lookup. It also
steps aside for the rest of an answer that has copied 32 tokens of its text, as an edited file
does: lookup checks up to seven tokens there at once, the block one.
The draft counts then include both sources and the lookup-only aliases are absent.

The block and its experts stay loaded. Its own cache and block index grow with the text.
If the target needs the memory of the cache, the engine gives it back and continues without prediction.
The 1.5 GiB left for scratch also applies when prediction is off. Only plain text with a shortlist is eligible.
Media, constrained output, log probabilities and seeded greedy requests skip prediction.

## Gemma 4 native assistant

A Gemma 4 whose store manifest has an assistant layer
(`application/vnd.ollama.image.draft`) uses it by itself in `run`, `chat`, `generate` and
`serve`; `chat` and `serve` say so on their first line, and `generate` (and `run` with a
prompt) on the figures line after the answer. `--draft off` does without it;
`--draft on` insists and fails where there is none. For separate files, use
`--model TARGET.gguf --draft ASSISTANT.gguf`.

A multi-slot server drafts for several plain-text requests in one pass; requests with a
schema, strict tools, `parallel_tool_calls: false` or log probabilities, and many with
a forced tool call, share the pass with ordinary steps. A request whose tools the model may
call freely is drafted, and so is one with an image or sound; with one slot, such a request takes
ordinary steps. The engine chooses the burst length at work, up to `--draft-length`.
Near a tie, a greedy answer can differ from one without drafting. Where the number of rows
in a pass affects rounding, seeded greedy requests and greedy requests under `--stable-batching`
skip drafting even with one slot. The same applies to a separate draft model.
With several slots, a sampled answer with a `seed` gets the draws that plain steps give it.
A separate draft beside a split target keeps those draws with one slot too. Other one-slot
drafts draw more often, so the same seed can give a different answer.
The engine does not take the assistant by itself with
`--exact`, a Q8 cache, shared pages, `--stable-batching`, the CPU, media on the command line,
a model split between the card and the processor, or too little free memory.

**Draft models.** `scallama list --drafts-for MODEL` lists candidates for `--draft D` by matching
vocabulary, even across families. A match still needs room for both models. The server defaults to
one slot with it. The engine checks that the ordinary tokens have the same text at the same
IDs and that the end token is the same. Reserved and added tokens, the padding ID and the chat
format may differ, since only the main model's are used. A named draft may leave out its tokens.
The list requires a complete vocabulary.

Run `scallama bench --model MODEL --draft D --parallel N` on an idle card with the server's
slot count and context settings. It compares one active request with and without the draft
in both orders. The target alone uses prompt lookup where the engine normally would. The
figures include reading the prompt. A win requires accepted proposals on both loads
with the draft. A loss can occur even without a proposal. For throughput under load, compare the main reports
with and without the draft at the number of requests you expect.

With `--parallel N` it drafts for all plain-text requests that run together, by
the rules of the assistant above. It cannot read an image or sound, so a request with one takes
ordinary steps, with any number of slots. An ordinary draft model in a model's package is used by itself
with one slot; with several, `--draft on` asks for it. `--draft-min-confidence` sets the
probability below which no token is proposed. At startup the server suggests a separate draft
only after a measured win for the same target, card and settings. With a named draft
it also reports a measured loss. The figure is for one active request. It says
nothing about throughput with every slot busy.

The small model reads every request too, and it follows every answer, even while the engine proposes
nothing because the text is hard to guess. That is one small step for each token. A draft pays when
the time saved by accepted proposals covers the draft and the wider target pass.
Its weights and a cache for each slot take memory, so the context can be shorter. Where a conversation finds no
memory at all, the engine gives the small model's memory back, says so, and goes on without drafting
until the model is loaded again.

On a split model the engine compares the draft on the processor and on the card where
each fits. With one slot it can go up to 31 proposals. With several slots it times the
requests together and reserves a draft cache for each. The target checks at most 32 rows
in all, including the next input of each request. Where a wider pass could change the
arithmetic, a greedy or seeded request keeps its ordinary steps. Two requests that run as
separate steps can still share a check using the same decode kernels.

In `/stats`, `assistant_mode` names the assistant, and `tokens.drafted`,
`tokens.drafts_accepted`, `tokens.verify_passes`, `tokens.draft_seconds` and
`tokens.verify_seconds` show how it ran.

## Muse Glimmer's draft

`muse-glimmer-1.5:30b` comes with a draft model of 1.9 GB, DFlash2. It proposes up to 15 tokens at once
from what the model has just computed, and the model checks them in one pass. `run`, `chat`, `generate` and
`serve` use it by themselves where the card has about 4 GB for it beside the weights. The context stays as long as
without it: where conversations or images need its memory, the engine gives the draft up, says so, and goes
on without drafting until the model is loaded again. `--draft off` does without it.

`--draft on` insists on it. The draft then keeps its place, and the context is chosen from what is left.
For separate files, name it with `--draft FILE`. With either option `serve` has one slot unless you give `--parallel N`.

With several slots it drafts for all plain-text requests that run together, as the Gemma 4 assistant does, with the
same rules for requests that take ordinary steps and for greedy answers near a tie. It drafts behind images too,
with any number of slots. The engine
times its passes and lets as many of the proposed tokens be checked as pays, or none. With many requests
the drafts get shorter, since a pass checks at most 32 tokens for all of them.
`--draft-length N` lowers the most for one request.

It needs the whole model on a CUDA card and the native cache, and cannot be combined with
`--exact` or `--stable-batching`. A conversation does not go on past its context
with it. In `/stats`, `assistant_mode` is `dflash2`, or `none` once the memory was given back.

## Inkling 2 Mini's draft

`inkling-2-mini` comes with a draft model of 0.75 GB, DSpark with a recurrent Markov head. It
proposes up to 7 tokens at once from hidden states of the target, and the target checks them in
one pass. `run`, `chat`, `generate` and `serve` use it by themselves where the card keeps room for
all experts and the chosen context beside it. The context stays as long as without it, and the
draft cache starts at 4,096 positions and grows on demand. Where conversations or experts need its
memory, the engine gives the draft up first, says so, and goes on without drafting until the model
is loaded again. `--draft off` does without it.

`--draft on` insists on it. For separate files, name it with `--draft FILE`. With either option
`serve` has one slot unless you give `--parallel N`.

It drafts only while a single request runs, behind images too. With two or more requests it
keeps its allocation but skips collecting target states, drafting and checking proposals.
The engine times rounds of 0, 1, 2, 4 or 7 proposals and measures acceptance afresh for each
answer. It tries a block occasionally even when ordinary steps are faster. These trials can
slow a short answer. `--draft-length N` lowers the most it can propose.

It needs the whole model on a CUDA card and the native cache, and cannot be combined with
`--exact` or `--stable-batching`. A conversation does not go on past its context with it. In
`/stats`, `assistant_mode` is `dspark`, or `none` once the memory was given back.

## Prompt lookup

The engine also proposes the request's own earlier text and checks it in
one pass. That helps where an answer repeats what it has read: an edited file, a quoted
passage, a tool call. It needs no second model. The engine learns at work which repeats are
worth a check, and tries the others ever more rarely. Free writing gains nothing and was up to 4%
slower.

- By default models without experts, with at most two requests in a pass. Two requests that both write freely
  were between 7% slower and 1% faster than without it in three rounds.
- Qwen4, Qwen3.5, Qwen3.6 and other models with linear attention, and LFM, on a card, while one
  request runs. This also works where a part of Qwen4's experts is not on the card. It takes 132 MB for
  Qwen4, when it first proposes something, and gives them back where memory is short. A check
  computes every row as a plain step does, with an 8-bit cache too, so drafting does not change an
  answer, one with a `seed` neither. (Where the processor computes experts, two plain runs can already
  part at a near tie. And the next turn of a conversation can begin to read a few tokens earlier than
  without lookup, which can turn a near tie in its answer.)
  A request whose check finds no memory goes on with plain steps.
- Beside a [prediction layer](#prediction-layer), in the rounds where a copy promises more.
- Requests with a schema, a constrained tool call or log probabilities take plain steps.
  Tools that the model is free to call are no obstacle, and neither are images, video or sound: the
  engine proposes from the words around them. A model with linear attention, and LFM, takes plain steps
  while no saved state lies behind the last image or sound, since only tokens can be read again.

One request, tokens a second without → with prompt lookup, December 2026. The rows are of different
requests, so compare within a row:

| | An edited file | An answer from pages | Free writing |
|---|---:|---:|---:|
| Qwen4 35B-A3B Q4_K_M, 69% of its experts on an RTX 4080 16 GB | 124 → 193 | 128 → 147 | 139 → 137 |
| The same, 64% on an RTX 4090 held to 16 GB | 124 → 208 | 138 → 151 | 144 → 147 |
| `qwen3.5:4b` on an RTX A4000 | 93 → 194 | 90 → 109 | 92 → 92 |
| `llama3.2:3b` on an RTX A4000 | 110 → 220 | 103 → 136 | 129 → 129 |
| `lfm3:1.7b` on an RTX A4000 | 203 → 297 | 199 → 295 | 205 → 202 |

`SCALLAMA_LOOKUP=0` turns it off, and `1` allows it in passes of any number of requests,
except for the models that draft only while one request runs ([tuning](tuning.md)). When lookup is the only source of drafts, `/stats` reports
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
A malformed request gets 400 naming the question or the field; a model that is not a decision model, 501.
On a card the server decides a small request of its own as soon as it listens, so that the first
caller does not wait for code to be loaded and compiled.

## Images, sound and video

**Images.** SmolVLM-256M, Gemma 3, Gemma 4, Qwen3-VL, Qwen3.5 9B, Qwen3.6 35B, Qwen4, MiMo V2.6,
LFM3-VL, LFM3-Omni, Nemotron 3.5 Bolt, Muse Glimmer 1.5, Inkling 2 Mini, NemoChonk and Mistral 3 take PNG or
JPEG as `image_url` parts with a base64 data URL. SmolVLM, Qwen4, MiMo V2.6, Muse Glimmer and NemoChonk need
their projector (`--projector`), and so do Mistral 3 files that are not from the
Ollama store. Large photos are sampled down to fit the request's memory allowance.

```sh
curl localhost:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": [
  {"type": "text", "text": "What is in this picture?"},
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'$(base64 -w0 photo.jpg)'"}}]}]}'
```

**Sound.** `{"type": "input_audio", "input_audio": {"data": "<base64>", "format": "wav"}}`
for the small Gemma 4 models, Nemotron 3.5 Bolt, LFM3-Audio and LFM3-Omni. WAV is read directly; other formats
need `ffmpeg` (the bytes decide, not `format`). A request carries up to 2.88 million samples
after resampling: three minutes at 16 kHz.

**Video.** `{"type": "input_video", "input_video": {"data": "<base64>"}}` or a `video_url`
data URL, for Gemma 3, Gemma 4, Qwen3-VL, Qwen3.5, LFM3-VL and LFM3-Omni. It needs `ffmpeg` and `ffprobe`
6.0 or newer on the `PATH` or in `SCALLAMA_FFMPEG_DIR`; only self-contained containers are
read (MP4/MOV, Matroska/WebM, AVI, MPEG-TS and the sound formats), not playlists. Ten seconds
take about 2,500 positions, 4,300 on Gemma 4 and 10,500 on Gemma 3. What needs more than three quarters
of the context is shown in smaller or fewer frames, from start to end.

**Long videos.** `"video_parts": true`, with one user message holding one video and a
question, looks at the video part by part, takes notes, revisits parts and answers in one
JSON response with `video_notes` and `video_looked`. It refuses streaming, tools, audio output
and sampling or length controls; answers are capped at 300 tokens. The notes of the
last eight videos are kept for follow-up questions. [How it works](models.md#video)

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

Speech defaults to WAV and a female English voice. `voice` takes `female` or `male`; any other name,
such as those of OpenAI's voices, is read in the female voice. `"response_format": "pcm"` gives bare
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
| Slots | configured, allocated, busy, positions used, bytes of the KV caches (`cache_bytes`), host memory of idle conversations whose place on the card experts use (`cache_bytes_on_host`), `cache_type`, `prefix_sharing`, `prefix_sharing_mode`, `prefix_sharing_unmet`, `prefix_sharing_leaves_out`, `prefix_copies` (slots copy what requests begin alike with), `stable_batching_unmet`, `paged_attention` |
| Passes | the scheduler's forward passes, tokens and sequences per pass, share of uptime busy |
| Device | free and total GPU memory |
| `expert_cache` | experts cached, found, loaded, used on GPU or CPU, bytes uploaded; `null` without an expert cache on a card |
| `parked_conversations` | host memory held and allowed, pages, lookups, hits, misses (in `/stats` only), tokens restored and parked, evictions (`scallama_parked_*`) |
| `choices` | whether the card is throttled by power or heat, which kernel set the engine chose at work, and the most scratch memory its passes held at once |

In `/metrics` series are named `scallama_` plus, among others, `info`, `uptime_seconds`,
`requests_total` (by `outcome`), `requests_active`, `requests_waiting`,
`prompt_tokens_total`, `prompt_tokens_cached_total`, `completion_tokens_total`,
`draft_tokens_total`, `draft_tokens_accepted_total`, `lookup_draft_tokens_total`,
`lookup_draft_tokens_accepted_total`, `tokens_per_second`, `slots_configured`,
`slots_allocated`, `cache_positions_used`, `cache_positions_total`, `cache_bytes`, `cache_bytes_on_host`,
`passes_total`, `pass_tokens_total`, `pass_sequences_total`, `device_memory_free_bytes`,
`device_memory_total_bytes`, and the `parked_*`, `expert_*` and `experts_*` groups.
Latencies are histograms: `queue_wait_seconds`, `prompt_evaluation_seconds`,
`time_to_first_token_seconds`, `request_duration_seconds`, `request_tokens_per_second`. In `/stats`, means cover the server's lifetime and
the 50th, 95th and 99th percentiles the last 1,024 observations. Time to first token
includes queue wait.

## Admission and limits

The server protects host memory by admitting a bounded number of requests and bounding
every upload, preparation and response. The limits on memory derive from `H`, half the Java
heap left free after loading, and startup prints them. Waiting for a slot is normal; when admission
or the queue is full, requests get 503 `server_busy` with `Retry-After` (normally 1 s). With
a queue wait set shorter than the work time, a request that waits longer gets 503
`queue_timeout`, also with `Retry-After`.

A request has no limit of age: it may run for hours as long as it makes progress. It ends
with 504 `request_timeout` when it made none for the work time (300 s by default). A stream
that has begun keeps its status 200 and gets the error as an event. Progress
is being taken up by the model, and after that each forward pass for the request: a piece
of the prompt, a token, a step of speech, an encoded image, a batch of embeddings, a
question of a decision. A request that waits for the others' pass, or for the beginning of
its prompt that another request is reading, moves on with that pass. A work time shorter
than the longest pass ends healthy requests: one pass over a long prompt can take several
seconds. Decoding its media and waiting for a slot are no progress, so together they have
one work time. Set `max_tokens` to bound the length of an answer. A long answer without
`stream` sends nothing until it is complete, and many clients give up after some minutes:
stream it. A stream whose client has gone ends with the next write. Without `stream` the request
ends when the client resets the connection, or when TCP keep-alive probes find that a fully closed
client has let go of the connection: about a minute on Linux (`tcp_fin_timeout`, 60 s by default)
plus up to ten seconds until the next probe. A client that does not answer the probes at all
has five minutes to come back. A client that has closed only its sending side still waits
for the answer, so its request runs to its end. A stream whose reader stalls for several
seconds (the write limit is 10 s) is cancelled with `output_backlog` or `write_timeout`. Model
progress during a write extends the work deadline. The write limit stays fixed. At the
default limits, `H = 512 MiB` admits 64 requests with 2 MiB bodies.

Some limits are fixed: 8 GET requests at the same time, `Retry-After` of 1 s, 256 buffered
parts of an answer for a slow reader, a look every 50 ms whether the client is still there, and
60 s plus one second for every 32 KiB for the transfer of an upload or a whole answer.

The defaults in this table can be overridden, and an override outside its range stops
startup with the name and range (`N` is the resolved POST count, `P` the preparation pool,
`C` the context, `F` one stream record):

| Environment variable | Default | Use |
|---|---|---|
| `SCALLAMA_SERVE_POST_PERMITS` | `max(1, min(64, H / 8 MiB))` | Concurrent inference requests |
| `SCALLAMA_SERVE_BODY_BYTES` | `min(32 MiB, H / (4*N))` | Largest upload (4 MiB for embeddings); never more than half of `P` |
| `SCALLAMA_SERVE_QUEUED_COMMANDS` | `N` | Requests waiting for the model |
| `SCALLAMA_SERVE_QUEUE_SECONDS` | work time (300) | Longest queue wait, within the work time |
| `SCALLAMA_SERVE_RESPONSE_BYTES` | `H / 2` | Shared response memory |
| `SCALLAMA_SERVE_PREPARATION_BYTES` | `H / 2` | Shared upload and preparation memory (`P`) |
| `SCALLAMA_SERVE_WORK_SECONDS`, `SCALLAMA_SERVE_STREAM_WRITE_SECONDS` | 300, 10 | Longest time without progress; write limit per stream transfer |
| `SCALLAMA_SERVE_HANDOVER_BYTES` | `max(F, 48 KiB, min(1 MiB, H / (8*N)))` | Output buffered per stream for a slow reader; raise the bytes for clients asking 20 log-probability alternatives |
| `SCALLAMA_SERVE_JSON_DEPTH`, `SCALLAMA_SERVE_PROMPT_UNITS` | 64, `min(max(256 Ki, 8 C), P / 64)` | JSON nesting; length of a rendered prompt in UTF-16 units |
| `SCALLAMA_SERVE_PIXELS`, `SCALLAMA_SERVE_SAMPLES`, `SCALLAMA_SERVE_VIDEO_PARTS` | `min(32000000, P / 16)`, `min(2880000, P / 16)`, 64 | Decoded pixels, sound samples and video part visits per request |
