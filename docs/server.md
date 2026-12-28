# The server

```sh
scallama serve --model qwen3.5:4b             # listens on 127.0.0.1:8080
curl localhost:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Name three primary colors."}]}'
```

`serve` speaks a subset of the OpenAI API (chat, completions and Responses) and of the Anthropic
Messages API. OpenAI clients take the address `http://localhost:8080/v1`, Anthropic clients
`http://localhost:8080`. This page shows how to start the
server and connect programs to it. Every route, field, limit and error is in the
[server reference](server-reference.md).

| Option | What it does |
|---|---|
| `--host`, `--port` | Where the server listens |
| `--parallel N` | How many requests decode together: 4 by default, 1 with `--draft` or `--assistant`, at most 32 |
| `--context N` | The positions (tokens) of a request, its answer included |
| `--embedding-model M` | Loads a text encoder beside the decoder |

At its start the server prints the context and the limits it runs with. All options are in
[usage.md](usage.md#options).

The server has no authentication and no encryption. Keep it on `127.0.0.1` or behind a proxy
that adds them.

On this page:
[Claude Code](#claude-code) ·
[Codex](#codex) ·
[other agent programs](#other-agent-programs) ·
[common problems](#common-problems) ·
[what else it can do](#what-else-it-can-do)

## Claude Code

```sh
scallama serve --model qwen3.5:latest --parallel 1 --context 65536

export ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=none
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536     # the context that serve prints at its start
claude --model qwen3.5:latest
```

No login is asked for. Anthropic does not support Claude Code with other models.

**Context.** The client shortens ("compacts") a conversation before its context is full, and keeps
room for an answer as long as `CLAUDE_CODE_MAX_OUTPUT_TOKENS`. In a small context that leaves
nothing for the work: with 37,888 tokens and answers of up to 16,384 it compacted after each step
and gave up, with answers of up to 8,192 it did the task. Without `--parallel 1`
four requests share the memory, and without `--context` each may then get less context. When a prompt no longer fits, the
server's refusal makes the client compact and go on; this was seen with `qwen3.5:latest` and
`--context 20000`. A result of a tool that does not fit beside the client's first prompt of
10,000 to 12,000 tokens ends the turn with "Prompt is too long".

## Codex

```sh
scallama serve --model qwen3.5:latest --parallel 1 --context 65536
```

In `~/.codex/config.toml`:

```toml
model = "qwen3.5:latest"          # the model that serve prints
model_provider = "scallama"
model_context_window = 65536      # the context that serve prints; Codex assumes 272,000
web_search = "disabled"
analytics.enabled = false         # without a network each `codex exec` otherwise ends 10 s late

[model_providers.scallama]
name = "scallama"
base_url = "http://localhost:8080/v1"
wire_api = "responses"
env_key = "LOCAL_KEY"
```

Then `LOCAL_KEY=none codex`. Set `model` too: without it Codex takes one of its own models
and writes its requests for that one.

## Other agent programs

omp (Oh My Pi), pi, opencode, Crush
and Qwen Code work with the server too.

```sh
scallama serve --model qwen3.5:latest --parallel 1 --context 65536
```

`--parallel 1` gives one conversation the whole memory; the first prompt of these programs has up
to 13,500 tokens. With `gpt-oss:20b` on a card with 16 GB leave `--context` out: the server then
takes what fits. Where a file
below asks for a context, write the one that `serve` prints. `localhost:8080` is the server's
default address.

**omp** needs no set-up: at its start it looks at `127.0.0.1:8080` and takes the model, its context
and whether it sees images from the server. For another address set `LLAMA_CPP_BASE_URL`, without `/v1`:

```sh
LLAMA_CPP_BASE_URL=http://localhost:9000 omp
```

**pi**, in `~/.pi/agent/models.json`; then `pi --model scallama/qwen3.5:latest`:

```json
{"providers": {"scallama": {
  "baseUrl": "http://localhost:8080/v1", "apiKey": "none", "api": "openai-completions",
  "models": [{"id": "qwen3.5:latest", "name": "qwen3.5:latest", "reasoning": true,
              "input": ["text", "image"], "contextWindow": 65536, "maxTokens": 8192}]}}}
```

**opencode** 2.6, in `~/.config/opencode/opencode.jsonc`. It reads the models and their context from the server:

```json
{"model": "scallama/qwen3.5:latest",
 "providers": {"scallama": {
   "name": "scallama", "package": "@opencode/ai/providers/openai-compatible",
   "settings": {"baseURL": "http://localhost:8080/v1"},
   "discovery": {"format": "openrouter"}}}}
```

Version 2.4.2 does not know `discovery`. Write in its place `"models": {"qwen3.5:latest": {"name":
"qwen3.5:latest", "capabilities": {"tools": true, "input": ["text", "image"], "output": ["text"]},
"limit": {"context": 65536, "output": 8192}}}`.

**Crush**, in `~/.config/crush/crush.json`. It reads the context from the server; the address has to end in `/v1`:

```json
{"providers": {"scallama": {"name": "scallama", "type": "llamacpp", "base_url": "http://localhost:8080/v1"}},
 "models": {"large": {"provider": "scallama", "model": "qwen3.5:latest"},
            "small": {"provider": "scallama", "model": "qwen3.5:latest"}}}
```

**Qwen Code**, in `~/.qwen/settings.json`. It does not ask the server for the context:

```json
{"env": {"LOCAL_KEY": "none"}, "security": {"auth": {"selectedType": "openai"}},
 "model": {"name": "qwen3.5:latest"},
 "modelProviders": {"openai": [{"id": "qwen3.5:latest", "name": "qwen3.5:latest", "envKey": "LOCAL_KEY",
   "baseUrl": "http://localhost:8080/v1", "generationConfig": {"contextWindowSize": 65536}}]}}
```

What these programs did with which models, and how fast, is in
[what was tried](server-reference.md#what-was-tried-with-agent-programs).

## Common problems

- **The prompt is too long** (400, `context_length_exceeded`). The message gives the context and
  the length of the prompt. Start the server with a larger `--context`, or with `--parallel 1`,
  so that one conversation has the whole memory. Where the message names another limit, such as the
  most a text encoder reads in one pass, a larger context does not help.
- **The first answer takes several seconds.** An agent program sends its own instructions and
  tools first, often 6,000 to 13,000 tokens, and the model has to read them. Later requests
  of the same task usually take most of the prompt from the cache.
- **Every new question is slow.** Some programs, Crush and Qwen Code among them, write the state
  of the git repository into the front of the prompt. When it changes, everything behind it is
  read again.
- **503 `server_busy`.** More requests came than the server takes at once. Try again after the
  time in `Retry-After`. The [limits](server-reference.md#admission-and-limits) can be changed.
- **504 `request_timeout`.** The request made no progress for 300 seconds. Waiting for a free
  place counts too.
- **Nothing arrives until the whole answer is there.** Ask with `"stream": true`.
- **404 for the model.** Beside an encoder, `model` has to be the decoder's name, or left out.
- **The model reasons, or does not, against your wish.** `"think": true` or `false` decides where
  the model leaves the choice ([reasoning](server-reference.md#the-protocol)).

## What else it can do

[Tool calls](server-reference.md#tool-calls) ·
[JSON and strict tools](server-reference.md#structured-json-and-strict-tools) ·
[log probabilities](server-reference.md#log-probabilities) ·
[embeddings](server-reference.md#embeddings) ·
[decisions](server-reference.md#decisions) ·
[images, sound and video](server-reference.md#images-sound-and-video) ·
[parked conversations](server-reference.md#parked-conversations) ·
[stable batching](server-reference.md#stable-batching) ·
[drafting](server-reference.md#prediction-layer) ·
[monitoring](server-reference.md#monitoring)
