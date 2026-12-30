# Using scallama

`run` is the command to learn: with a prompt it answers, without one it is a conversation.
A model is a GGUF path or the name of a model in a local store (one that `scallama pull`
fetched, or an existing Ollama store). In a clone, use `bin/scallama` in place of `scallama`.
Installing is in [install.md](install.md); the HTTP server in [server.md](server.md) and its
[reference](server-reference.md).

```sh
scallama pull qwen3:0.6b                           # fetch a model
scallama run qwen3:0.6b "Why is the sky blue?"     # one answer
scallama run qwen3:0.6b                            # a conversation
scallama run qwen3:14b --system "You are terse." --think --temp 0.2
scallama list                                      # the models that are here
scallama help                                      # the essentials; help all lists everything
```

## Commands

| Command | What it does |
|---|---|
| `run M ["PROMPT"]` | `generate` with a prompt, `chat` without one |
| `chat --model M` | A conversation in the terminal |
| `generate --model M --prompt P` | One answer |
| `serve --model M` | The OpenAI-compatible HTTP server ([server.md](server.md)) |
| `pull NAME` | Fetch a model into the local store |
| `list` | The models of the local stores |
| `embed --model M --prompt P` | The vector of a text (embedding models) |
| `decide --model M --request FILE` | Answers about a state, as probabilities (decision models) |
| `lens --model M --prompt P` | The logit lens: what each layer would have the model say next |
| `bench --model M` | What the engine chose for this GPU, and how fast the model runs; changes nothing |
| `tune --model M` | Measure anew and keep the faster choices (minutes; needs CUDA) |
| `stats` | The live figures of a running server |
| `tokenize --model M --prompt P` | The token IDs of a text |
| `inspect --model M` | The metadata and tensors of a model file |
| `version`, `help [all]` | The version, with the commit of a build from a git checkout; help (also `--help`, `-h`) |

A command refuses options it does not take, before loading anything, and names the
commands that do. `scallama help all` lists the options of each command.

## Options

**Model and device**

| Option | Meaning |
|---|---|
| `--model M` | GGUF path (of a split GGUF the first part) or store name |
| `--backend auto\|cuda\|cpu` | Device (auto: CUDA, with a CPU fallback for text encoders) |
| `--gpu N` | Which CUDA device (default 0) |
| `--projector F` | Image encoder file (default: the one the stored model comes with) |
| `--ngram-table F` | File or model with the n-gram table, for a Qwen4 file without one |
| `--exact` | FP32 reductions on CUDA for batch-independent logits (slower) |

**Context and cache**

| Option | Meaning |
|---|---|
| `--context N` | Most positions per request: prompt, history and answer together. Default: what the model takes, as memory allows. `bench` and `tune --paged-attention-at` take 4,096 by default, and ordinary `tune` never more than 1,024 |
| `--parallel N` | Requests decoded together, at most 32 (default 1; 4 for `serve`, `bench` and `tune --paged-attention-at`; 1 for `serve` with `--draft` or `--assistant auto\|FILE`) |
| `--kv-cache auto\|native\|q8` | Key/value format; auto takes 8 bits only where native does not fit ([details](server-reference.md#keyvalue-cache)) |
| `--prefix-sharing [on\|off]` | Share complete KV pages between requests, or copy them for a model with recurrent state (default: on where eligible) |
| `--at-context-end go-on\|page\|forget\|stop` | What a text does past the context (default `stop` for `serve`, `bench`, `tune`; go on otherwise) |
| `--stable-history [on\|off]` | Keep earlier answers as generated so the cache is reused in full; can change answers on Qwen, Gemma 4 and GPT-OSS (default off) |
| `--stable-batching` | The same text alone or beside other requests, at lower throughput ([details](server-reference.md#stable-batching)) |

**Generation**

| Option | Meaning |
|---|---|
| `--prompt P` | The prompt (`generate`, `embed`, `lens`, `tokenize`) |
| `--system TEXT` | System prompt |
| `--max-tokens N` | Most tokens of an answer (default: no limit) |
| `--think` | Let the model reason first |
| `--reasoning-effort minimal\|low\|medium\|high\|xhigh\|max` | GPT-OSS, Qwen3.8, Qwen4, Muse Glimmer, Inkling 2 and NemoChonk (default medium for GPT-OSS, high for Qwen4, Inkling 2 and NemoChonk, xhigh for Qwen3.8 and Muse Glimmer; minimal is low, max the model's highest; GPT-OSS and NemoChonk refuse xhigh) |
| `--temp T`, `--top-k K`, `--top-p P`, `--min-p P`, `--seed S` | Sampling (defaults 0.6, 20, 0.95, 0; no seed unless given) |
| `--raw` | Bypass the chat template (not with `--system`, `--think` or media) |
| `--logprobs [--top N\|all]` | Print the likeliest first tokens (default 10) |
| `--json` | JSON output for `list`, `stats`, `lens` and `generate --logprobs --top all` |

**Drafting**

| Option | Meaning |
|---|---|
| `--draft D` | Speculative decoding with a small model of the same vocabulary |
| `--assistant auto\|off\|FILE` | What the model comes with for drafting ([Gemma 4](server-reference.md#gemma-4-native-assistant), [Qwen3.8 and 3.6 27B](server-reference.md#prediction-layer), [Qwen4](server-reference.md#qwen4-prediction)) |
| `--draft-length N` | Most proposals per round (default 5; a prediction layer makes at most two) |
| `--draft-min-confidence P` | Minimum proposal probability (0 for assistants, 0.7 for standalone drafts) |

For a target split between card and processor the engine takes longer bursts (up to 31) and
no minimum probability, unless the two options are given.

**Media and speech** (`generate` and `run` with a prompt)

| Option | Meaning |
|---|---|
| `--image F` | A PNG or JPEG |
| `--image-tokens N` | Most positions an image takes on Qwen3-VL, Muse Glimmer 1.5, Inkling 2 Mini, NemoChonk and Mistral 3 (default 1280, 1 to 4096) |
| `--audio F` | A sound file (WAV; other formats with ffmpeg) |
| `--video F` | A video (needs ffmpeg and ffprobe) |
| `--video-parts` | With `--video`: look at a long video part by part |
| `--speak F` | Also speak the answer into the WAV file F |
| `--read-out F` | Read the prompt out into F, with `--voice female\|male` and `--language en\|de\|fr\|…` |

Only one of `--speak`, `--read-out`, `--video-parts` and `--logprobs` at a time.

**Server, bench and tune**

| Option | Meaning |
|---|---|
| `--host H`, `--port P` | Where `serve` listens and `stats` asks (default 127.0.0.1:8080; `serve --port 0` picks a free port) |
| `--embedding-model M` | `serve` a text encoder beside the decoder |
| `--watch N` | `stats`: refresh every N seconds |
| `--tokens N`, `--requests LIST`, `--runs N` | `bench`: tokens per request (200), simultaneous request counts (2,4,8,16,32, up to `--parallel`), samples per width (2) |
| `--paged-attention-at N` | `tune`: measure shared Q8 decode near N tokens at `--parallel` width |
| `--layers A-B\|all`, `--positions last\|all\|N`, `--top K` | `lens` (top default 5) |

## Conversations

A line is a message; an empty line or Ctrl-D ends the conversation. Lines pasted together
are one message. From a pipe or file, every line is a message or a command
(`printf 'one\ntwo\n' | scallama run M` is two turns). Commands:

```
/help      this list
/clear     forget the conversation and begin anew (the system prompt stays)
/context   how full the context is
/bye       end, as /exit, /quit, an empty line and Ctrl-D do
```

A command is a line whose first word is a slash and letters; a path such as `/etc/fstab`
can start a message. A full context ends the conversation's turns; `/clear` starts again.

## Reasoning

`--think` asks a model with optional reasoning to reason first. In the terminal, GPT-OSS,
Muse Glimmer, Inkling 2 and LFM3-Audio send reasoning to stderr and the answer to stdout; other
models print their reasoning before the answer on stdout. Over HTTP the same is `"think": true`, and reasoning
returns in `reasoning_content`. Some models, `qwen4:35b-a3b` and `inkling-2-mini` among
them, reason over HTTP unless a request turns it off ([which and how](server-reference.md#the-protocol)); in the
terminal they reason with `--think`.

## Models: pull and list

```sh
scallama pull qwen3.5:4b                           # Ollama's registry
scallama pull hf.co/unsloth/Qwen3-0.6B-GGUF        # Hugging Face: its Q4_K_M file
scallama pull hf.co/unsloth/Qwen3-0.6B-GGUF:Q8_0   # another quantization
```

`pull` accepts `hf.co` and `huggingface.co`, with or without `https://`. It prints the
source, the destination store ([store order](install-reference.md#getting-a-model)) and the
name to run, and names the model's license where it is given; keeping to it is yours.
Requests carry only `scallama/VERSION` as the client name: no account or token, so private
and gated repositories are not fetched.

`list` prints each model with its size, kind and state, from the file headers:

```
NAME                         SIZE  KIND                        STATE
gemma4:12b                 8.0 GB  text, images, audio         tested
kev:0.8b-q8_0              812 MB  decision                    tested
llama3.2:1b                1.3 GB  text                        tested
qwen3-embedding:0.6b       639 MB  embedding                   tested
```

`text` is for `run` and `serve`, `embedding` for `embed`, `decision` for `decide`; `images`
and `audio` mean the model comes with an encoder the engine runs. Other states are
`supported, not tested` and `not supported`. `--json` adds file paths and checks. Unreadable
entries are reported on stderr and skipped.

## Examples

```sh
# a server: 16 requests together, 2,048 positions each
scallama serve --model qwen3:14b --parallel 16 --context 2048

# keys and values in 8 bits for a longer context
scallama serve --model qwen3:14b --parallel 2 --context 24576 --kv-cache q8

# speculative decoding with a small draft of the same family
scallama serve --model qwen3:14b --draft qwen3:0.6b
scallama serve --model llama3.3:70b --draft llama3.2:1b --context 8192

# drafting that comes with the model: Gemma 4 (if its tag has an assistant) and Qwen3.8 27B use it by themselves; Qwen4's is asked for
scallama serve --model gemma4:e2b
scallama serve --model qwen4:35b-a3b --context 4096 --assistant auto

# images, sound and video (models.md says which models take what)
scallama run qwen3-vl:4b "What is in this picture?" --image photo.jpg
scallama run gemma4:12b "Write down what is said." --audio speech.wav
scallama run lfm3-omni:2b "What happens, and what is said?" --video clip.mp4
scallama run lfm3-vl:2b "What is on the slide at 12:45?" --video lecture.mp4 --video-parts

# speech (LFM3-Audio, LFM3-Omni)
scallama run lfm3-audio:2b "Good morning." --read-out said.wav
scallama run lfm3-audio:2b "What is the capital of France?" --speak answer.wav

# embeddings, decisions and the logit lens
scallama embed  --model qwen3-embedding:0.6b --prompt "The sky is blue."
scallama decide --model kev:0.8b-q8_0 --request questions.json   # as /v1/systemone takes it
scallama lens   --model qwen3:14b --prompt "The capital of France is" --raw

# speed on this GPU, and choosing anew
scallama bench --model qwen3:14b --tokens 1500 --requests 1,2,4 --runs 5
scallama tune  --model qwen3:14b
```

`bench` times plain decoding: its requests write past the model's end, where text repeats, so the
engine drafts nothing from it there. An answer that quotes or edits its own prompt can be faster
([prompt lookup](server-reference.md#gemma-4-native-assistant)). With `--draft`, `--assistant` or
`SCALLAMA_LOOKUP=1` the figures include drafts, and a line above the last one says so. A draft
model and Qwen4's `--assistant auto` serve one request, so they need `--parallel 1` here.

On a model split between CPU and GPU, the first load with `--draft` measures the draft on
each device that can hold it and keeps the better, or does without it if it does not pay; `SCALLAMA_DENSE_DRAFT_DEVICE=cpu` or `cuda` forces one.
`--draft` does not combine with media input, speech output or `--logprobs`.

## Limits and messages

- **The figures after an answer.** `run` ends with a line such as
  `[cuda:NVIDIA RTX A4000] prompt 14 tokens (0 cached) in 90 ms | 16 tokens, 110.6 tokens/s | drafts accepted 1/6`.
  `cached` counts prompt tokens that were still in the cache, as the earlier turns of a
  conversation are. `drafts accepted` is there when the engine proposed tokens ahead and the
  model checked them (here it took 1 of 6): from a draft model, the model's assistant or prediction layer, or
  the prompt's own text ("Prompt lookup" in [server reference](server-reference.md#gemma-4-native-assistant)).
- **Answer length.** No cap by default. When `--max-tokens` or the context cuts an answer,
  a line says which, and how to lift it if that is possible.
- **Context.** A `--context` above the model's trained length is lowered, and the command
  says so (`bench` and `tune` lower it without a line). With a mixture of experts, automatic sizing takes what all slots can have at once in the memory
  there is, and experts use that memory until conversations need it. The startup line gives the
  chosen size. `bench` uses 4,096 positions, ordinary `tune` at most 1,024.
- **Speech.** Spoken answers and read-outs have at most 2,000 steps; a cut is reported and
  the WAV kept. `--video-parts` answers are capped at 300 tokens.
- **Sampling.** `--temp` is a finite number ≥ 0 (0 takes the likeliest token), `--top-p`
  and `--min-p` are from 0 to 1, `--top-k` a whole number ≥ 0 (0 means no limit). `--min-p`
  keeps tokens whose probability is at least that fraction of the highest probability; 0
  turns it off. The limits act in the order top-k, temperature, min-p, top-p: min-p compares
  probabilities after temperature scaling, and top-p counts its share among the tokens that
  min-p kept. Values are checked before the model loads.
- **Early checks.** A missing input file, a taken port and a destination that cannot take a
  sound file are reported before the model loads. `decide --request` checks its JSON
  (at most 64 levels deep) first.
- **Prompts that start with dashes.** After `run M`, a word starting with `--` is an
  option. Quote such a prompt as `run M -- "--think is a word"` or `--prompt=--think`.
- **CPU backend.** With `--backend cpu`, `serve`, `chat` and `bench` start with the JDK's vector module; its
  incubator warning is expected ([tuning.md](tuning.md)).
- **After a code change** in a clone, pass `--rebuild` as the first argument.
