# Release notes

## 0.5.1

In this release our objective was to finish what 0.5.0 began. Inkling 2 Mini now uses the draft model it comes with, and
you can find out whether a draft model of your own is worth it.

**Inkling 2 Mini drafts by itself.** Its package comes with a small draft model that guesses up to 7 tokens at once. On a
Quadro RTX 8000 with one request, Inkling now reasons at 105 instead of 85 tokens/s, edits a file at 113 instead of 95 and
writes code at 85 instead of 78. Stories do not get faster. With several requests at once the draft model rests, and the
context stays as long as before.

**Bring your own drafter, and know what it does.** `scallama list --drafts-for MODEL` shows which of your models can draft
for another. `scallama bench --model MODEL --draft D` measures the model with and without it on your card and remembers
the result. After a clear gain, scallama suggests the drafter at the next start. It says so too when a drafter you named
made things slower, and it never switches one on by itself.

**When a program hangs up, the work stops.** If a client closed its connection without waiting for the answer, the engine
used to write that answer to its end. Now it notices, usually within about a minute, and the card is free for the next
request.

**Also new**
- Nemotron 3.5 Lightning reads long prompts a little faster on cards older than the RTX 30 series: 95,000 tokens in 167
  instead of 184 seconds on the RTX 8000. That is still slow, and we now know where the time goes.

## 0.5.0

In this release our objective was to make answers faster without making them worse, and to let you see more of what a
model does on the way to its answer.

**Faster answers.** A language model writes one token at a time. Speculative decoding lets a small draft model guess
the next few, and the large model checks them in one pass. We had this for some models already. Now it reaches
further, and where we can, it works without being asked.

Muse Glimmer 1.5 shows it best. Its package comes with a draft model that guesses up to 15 tokens at once, and
scallama now uses it by itself if the card has room. On an RTX 3090 with one request, Muse writes code at 91 instead
of 48 tokens/s, reasons at 128 instead of 56 and tells a story at 68 instead of 48. We did not want to pay for that
with context, so your conversations come first: when they need the memory, the engine gives the draft model up and
carries on without it.

You can also bring a draft model of your own, and it now serves several requests at once. With `--draft qwen3:0.6b`,
`qwen3:14b` reasons at 157 instead of 78 tokens/s for one request, and at 229 instead of 132 for two together. This
one does cost context: with four slots, 12,000 tokens instead of 21,500.

Some models have a layer built in that predicts the next token. Qwen4 and Nemotron 3.5 Lightning now use theirs by
themselves, and the context stays as long as before. On an RTX A5000 with 24 GB, Qwen4 writes code at 157 to 167
instead of 123 to 129 tokens/s and reasons at 161 instead of 128. Lightning needs a card of 40 GB or more for it. On a
Quadro RTX 8000 with 48 GB it writes code at 144 to 153 instead of 120 and reasons at 159 to 167 instead of 127.
These layers draft while one request runs and rest while several do. Stories gain little or nothing, and neither do
answers that mostly repeat a text you gave, such as an edited file. Those were already fast, because the engine copies
from the text. It now does that beside the layers too.

All of this now sits behind one option, `--draft on|off|MODEL|FILE`. Leave it out and the engine decides. The old name
`--assistant` still works.

**A look inside.** The logit lens shows which words each layer of a model leans towards before the answer is written.
Until now it was a table in the terminal. Now `--html` draws it as a page for the browser, and the server can return
it with an answer. It also reads with the Jacobian lens, a recent research method that brings out words a model has in
mind but may not say. The matrices for it are published by others, and we thank them in the NOTICE.

**More models, less handiwork.** Large models often come in several files. `scallama pull hf.co/OWNER/REPO:Q4_K_M` now
fetches all of them, checks each one and picks up where it left off after an interruption. More files of NemoChonk
Nano load, including mixed formats, and if the engine cannot read a format, it says so before loading.

**Good to know**
- With a draft, an answer can differ slightly where two words are almost equally likely.
- In the terminal (`run`, `chat`), a conversation with Muse now ends when its context is full, where it used to go on
  without its oldest part. `--draft off` brings that back.
- The files of Qwen3.8 Flash Next, Nemotron 3 Super and Mistral 5 Flash are accepted, but we have not been able to run
  these models yet.

## 0.4.1

A release for maintenance, mostly about memory and prompts.

- **Less memory.** Mixture-of-experts models that fit whole on the card no longer hold room for experts that never move:
  `gpt-oss:20b` takes about 400 MiB less (RTX 5060 Ti, four requests of 4,096 tokens). And several requests keep the
  full-precision cache as long as it fits, for example `qwen3:8b` with four requests of 12,288 tokens on 16 GB.
- **Prompts as the publishers write them.** The prompts for Qwen3 Instruct, Qwen3.5, Qwen3.6, Qwen3.8 and Ornith were
  compared with the templates of their publishers. Qwen3.8 and Ornith now see the thoughts of their earlier answers if the
  client sends them back (`reasoning_content`), and Qwen3.8 is told how much effort to make: the highest, unless the
  request says less.
- **More files of Muse Glimmer load**, such as the low-bit ones by Ora Computing.
- **`scallama tune` is gone.** The engine measures your card at the first start and goes on comparing while it serves.
  `tune` took over 20 minutes and made Qwen3 14B 2 % faster on an RTX A4000 and 7 % on a Tesla T4, with two to four
  requests at once. That is too little for the wait, so we took it out and will rework it for a later version.

The first start after the update measures the card once more.

## 0.4.0

A release for maintenance: the same models and features as 0.3.6, on code and pages that are easier to read.

- **New README, and pages checked against the code.** The server page is split into a short page and a
  [reference](server-reference.md).
- **Tidier code.** The scheduler, the server, the prompt formats and the memory code are split into named steps, and the comments
  are written for readers who do not know the project.
- **Fewer settings.** 14 environment variables and three values of `SCALLAMA_EXPERTS` are gone; the engine uses what was
  their default ([tuning.md](tuning.md)). If `SCALLAMA_EXPERTS` is still set to `host`, `slots` or `by-use`, the engine
  stops at the start and lists the values it accepts.
- **Fixes.** `lfm2.5:8b` from the Ollama store can chat again, and large seeds and whole numbers in tool calls keep all their digits.
  Smaller ones came with the clean-up.

The ten models that every release is checked with answered correctly on an RTX 3090, about as fast as with 0.3.6.

## 0.3.6

**Fixed**

- Embeddings of Korean, Hindi, Bengali, Tamil and similar text with BERT models (all-minilm, mxbai-embed-large,
  nomic-embed-text) lost letters. Make stored vectors of such text anew.
- Falcon 3 read a few signs differently from its publisher's tokenizer: a blank before ½ or Ⅷ, and Arabic, Bengali
  and Thai digits.

## 0.3.5

**New**

- **Mistral 3** by Mistral AI (`mistral3`): Ministral 3 (3B, 8B, 14B), Devstral Small 2 and Mistral Small 3.2. They run on CUDA:
  text, tool calls, and PNG and JPEG images (on the processor only the 3B was tried); the Reasoning files of Ministral 3 think first. The files
  of the Ollama store bring their picture encoder; the publisher's need the projector file. On an RTX 3090 Ministral 3
  writes about 275 (3B), 134 (8B) and 90 (14B) tokens/s, the 24B models about 55. They take no video, and the 3B
  Reasoning file is weak at tools ([models.md](models.md#mistral-3), [figures](model-validation.md#ministral-3)). How
  the model is computed was learned from [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp).

## 0.3.4

**New**

- **LFM2.5** by Liquid AI (`lfm2moe`), the 8B and the 24B-A2B. They run on CUDA and on the processor: text, reasoning and tool calls.
  The files have 5.2 and 14.5 GB (`Q4_K_M`). On an RTX 3090 the 8B writes about 380 tokens/s for one request and
  about 900 for four together, the 24B about 260 and 570. Both reason before every answer, so leave room for it in
  `max_tokens`. The models take no images ([models.md](models.md#lfm25)). How the model is computed was learned from
  [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp).

**Corrected**

- **Credits.** `NOTICE` now names the sources of NemoChonk, Nemotron 3.5 Lightning, Muse Glimmer, LFM2.5 and SmolVLM's
  pictures, which were missing, and says which functions were rewritten step by step from
  [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp).
- **The README claims less.** Some sentences said more than was checked, and the speed table had no date.

## 0.3.3

**New**

- **Nemotron 3.5 Lightning** (`nemotron-3.5-lightning`, 30B with 128 experts and Mamba-2 layers). It runs on CUDA and on the processor:
  text, reasoning and tool calls. A 24 GB card holds the 18.9 GB `Q4_0` file whole, with room for a context of 262,144 tokens.
  On an RTX 3090 it writes about 170 tokens/s for one request and about 400 for four together, and reads a prompt at up to
  4,500 tokens/s. The model has no image input, and the engine does not read files with its prediction layer
  ([models.md](models.md#nemotron-35-lightning)).

## 0.3.2

**New**

- **NemoChonk Nano Preview** (`mistral-5-nano`, 95B with 512 experts). It runs on CUDA and on the processor: text, reasoning
  with an effort you choose, tool calls, and PNG and JPEG images with the projector file. On an RTX 3090 (24 GB) with most of
  its experts in the host's memory it writes 60 to 67 tokens/s for one request and 120 to 134 for four together. The file has
  53 GB: the host needs that much free memory. It takes no video and no sound
  ([models.md](models.md#nemochonk-nano-preview)).
- **Bonsai 2.5 27B**, the `Q2_0` file, runs. 0.3.1 refused it.
- **Compare two runs layer by layer.** For people who work on the engine: a tool writes what a model holds after each block and
  names the first block where two runs part ([testing.md](testing.md#comparing-layer-states)).

**Fixed**

- **Failed requests with a mixture of experts on a full card.** Ornith 1.5 35B on a 24 GB RTX 3090 answered 9 of 16 test requests
  with an error (`cublasGemmEx failed`), because the experts left too little memory for the matrix library. All 16 pass now.
- **Slow answers from models that run partly on the processor.** After some starts, mostly on machines with few cores, one piece of
  processor code stayed many times slower than it should be. It affected dense models split between card and processor.
- A request that names a function (`tool_choice`) no longer succeeds with a call to another one.
- When memory runs short, an idle conversation that frees nothing no longer stops the search: the next one is asked, and the
  running request goes on.
- A shortage of card memory in a shared step is answered with HTTP 503 and no longer with 500, and an error before the first
  sound of speech no longer comes as 200.
- Memory lent, copied or parked stays whole when a step fails, and cancelled requests give theirs back.
- Inkling 2 refuses damaged files (routing values that are no numbers, tokens the model does not have) by name.

**Smaller**

- Qwen4 keeps less beside a long conversation: by calculation 320 MiB less at 65,536 tokens. The answers are the same to the
  last bit.

## 0.3.1

**New**

- **Inkling 2 Mini.** The looped mixture of experts runs on CUDA and on the processor: text, reasoning with an effort you
  choose, tool calls, and PNG and JPEG images (tried on the card only). A 24 GB card holds it whole. On an RTX PRO 4000,
  started without options, it reads a prompt of 18,000 tokens at about 2,900 tokens/s and writes 61 to 77 tokens/s. A
  16 GB card runs it with some of its experts in the host's memory: about 50 tokens/s on an RTX A4000. It takes no video
  and no sound ([models.md](models.md#inkling-2-mini)).

## 0.3.0

**New**

- **Pictures for Muse Glimmer 1.5.** The model takes PNG and JPEG images on a card that holds all of it
  with its image encoder (2.3 GB). On a smaller card it runs on text as before and says so. Video is
  not supported ([models.md](models.md#muse-glimmer)).
- **Strict tools for Muse Glimmer 1.5.** `strict: true` holds its calls to your schema, and a request can
  have an answer schema together with tools ([server reference](server-reference.md#structured-json-and-strict-tools)).
- **Agent programs.** omp (Oh My Pi), pi, opencode, Crush and Qwen Code work with the server;
  omp finds it by itself ([server.md](server.md#other-agent-programs)).
- **Model list.** Each model says whether it takes images, sound and video, and whether it gives text,
  speech or embeddings.

**Faster**

- **Decisions in about half the time.** One decision of d1:3b takes 44 to 57 % less time on seven cards from the RTX 3060
  to the RTX 5080 (RTX 4090: 10 ms instead of 22, RTX 3060: 40 instead of 76), and eight at once 36 to 54 % less. The first
  request after a start no longer takes half a second.
- **Very long prompts** of models with wide attention heads are read faster: Qwen3.5 4B with 38,000 tokens by 7 to 22 % on
  four cards, Gemma 3 4B with 20,000 tokens by up to 11 % on six, least on the RTX 5080 (corrected with 0.3.4). Short
  prompts and the speed of writing are about as before in the middle of the runs.
- **Quick from the first seconds.** A mixture of experts larger than the card no longer crawls after its start. On an
  RTX 4080 with 16 GB, six requests to Gemma 4 26B got 8 to 15 tokens a second through the first minute where the host
  cannot lock the model's file; now they get 16 to 250, and the server is ready after 13 s instead of 25.

**Longer**

- **Many models get a longer context by default**, and a larger card no longer gets a shorter one than a smaller card.
  Tokens for each of four requests, without `--context`:

  | Model | Card | 0.2.1 | 0.3.0 |
  |---|---|---:|---:|
  | qwen4:35b-a3b | 24 GB | 13,944 | 188,613 |
  | gemma4:12b | 16 GB | 23,296 | 62,976 |
  | gemma4:12b | 24 GB | 89,088 | 194,560 |
  | qwen3:14b | 16 GB | 9,984 | 15,616 |

  Where 0.2.1 already chose well, nothing changes (Gemma 4 26B; Qwen4 on 16 GB).
- **Long prompts are no longer refused too early.** With a mixture of experts the server turned away prompts of more than
  262,144 characters, also where its context had room for them.
- Several long requests at once no longer run out of memory because of a workspace the engine kept (seen with gemma4:12b
  on 16 GB).

**Changed**

- `tool_choice: "none"` keeps the tools in the prompt, so the conversation stays cached, and the
  client gets no call. In 0.2.1 the tools left the prompt.
- `enable_thinking` beside the other fields and `reasoning.effort` are read too.

## 0.2.1

- **Muse Glimmer reads its prompts right.** In 0.2.0 a model that lay whole on the card misread every
  prompt of more than 32 tokens: it answered short questions, but not what a longer text said. If you use
  Muse Glimmer, please update. Other models were not affected.

## 0.2.0

### New

- **Coding agents.** Claude Code connects over `POST /v1/messages` and Codex over
  `POST /v1/responses` ([server.md](server.md)). Streams send keep-alives while nothing is
  written, and a request that makes no progress for 300 s ends.
- **Models.** Muse Glimmer 1.5 30B (text, reasoning, tool calls), Qwen3.6 35B-A3B and
  deepseek-r1:8b ([models.md](models.md)). Qwen3.5 35B-A3B and Ornith 1.5 35B have the layers of
  Qwen3.6 35B-A3B and are supported, but were not tested; they load with a warning.
- **Files.** GGUF models in several parts load when given the first part, with all parts in one
  folder. IQ1_M, IQ2, IQ3, IQ4 and NVFP4 weights run as they are stored.
- **Prompts that start the same** are read once with Qwen4, Qwen3.5, Qwen3.6 and LFM too: a slot
  copies the beginning from another. Their idle conversations wait in host memory and come back
  from there.
- **Long contexts on small cards.** A mixture of experts that does not fit the card uses the memory
  of the context for its experts until conversations need it.
- **Drafting.** Dense Qwen3.6 and Qwen3.8 27B files use their prediction layer by themselves while
  one request runs. Qwen4, Qwen3.5 and LFM draft from the text at hand, which helps where an answer
  repeats it, such as an edited file.
- **JSON and tools.** More schema keywords are enforced, and a schema can stand beside tools on
  Qwen3, Qwen3.5, Qwen3-Coder, Granite 4 and Gemma 4.
- **`min_p`** on the command line and in requests; `reasoning_effort` also takes `none`, `minimal`
  and `max`.
- **Model list.** `GET /v1/models` says how long a request can be (`context_length`), and
  `GET /v1/models/{id}` answers for one model.

### Faster

Mixtures of experts larger than the card gain most. Measured on an RTX 4080 with 16 GB, 0.1.0 and this
version in turn, two rounds each (tokens a second; the last two rows in seconds):

| | Qwen4 35B, 6 slots of 65,536: 0.1.0 | Now | Gemma 4 26B, 6 slots of 16,384: 0.1.0 | Now |
|---|---:|---:|---:|---:|
| Writing, one request | 56–63 | 120–125 | 27–33 | 128–145 |
| Writing, six requests together | 99–118 | 351–356 | 38–42 | 354–378 |
| Reading a prompt of 9,000 tokens | 694–739 | 3,538–4,057 | 506–593 | 4,451–5,103 |
| Reading a prompt of 36,000 tokens | 727–735 | 3,945–4,148 | | |
| Six agents that start on one long system prompt | 77–79 s | 2.0 s | 92–122 s | 8 s, once 39 s |
| Their second turn | 2.8–3.3 s | 0.6–0.7 s | 7.5–10.7 s | 0.9 s |

### What behaves differently from 0.1.0

- **Refused instead of ignored.** A request with `n` other than 1, a `suffix`, a `logit_bias`, or a
  `presence_penalty` or `frequency_penalty` other than 0 gets 400 `unsupported`. Before, the
  field was ignored and the answer was not what was asked for.
- **Error code.** A prompt over the limit for rendered prompts gets `context_length_exceeded`, no
  longer `invalid_input`.
- **Reasoning.** On a model with optional reasoning, a `reasoning_effort` other than `none` now turns
  reasoning on; 0.1.0 did so only with a forced tool call. `"think": false` keeps it off. Spoken
  answers and JSON output without tools still begin at once ([server reference](server-reference.md#the-protocol)).
- **Streams** usually send HTTP 200 when the model begins to read the prompt, not with the first
  token. A prompt that is too long and a full queue keep their own status. An error after the 200,
  such as memory running out or the time limit, is the last event of the stream: look for it there.
- **GPT-OSS.** A system or developer message later in the conversation stays where it is; 0.1.0 moved
  it to the front. In a request with tools, a call of a function you did not offer, or with arguments
  that are no JSON, now reaches the client; 0.1.0 dropped it. Do not run a call unless
  `finish_reason` is `tool_calls` ([server reference](server-reference.md#tool-calls)).
- **Time limit.** The 300 s of a request count from its last progress, not from its start.
- **Context by default.** Without `--context`, each slot of a mixture of experts that does not fit
  the card gets the longest context that all slots can have at the same time. 0.1.0 took at most
  32,768 tokens.
- **Host memory.** With such a model the engine locks the experts in host memory where there is room,
  and other programs cannot use that memory meanwhile: 19.5 GB for Qwen4 Q4_K_M on a host with
  64 GB, nothing on one with 32 GB. An eighth of the host's memory and room for the model's files stay
  free. A line in the log gives the amount
  ([tuning.md](tuning.md#batches-with-a-partial-expert-pool)).
- **Drafting is on by default** where the list above says so. `--assistant off` turns the prediction
  layer off, `SCALLAMA_LOOKUP=0` drafting from the text.
- **Files.** A file with a scale beside a matrix that is not NVFP4 is refused, where 0.1.0
  could leave the scale out and compute wrongly. The two scales of Gemma 4's experts are read, as
  before. GPT-OSS files with YaRN values that the engine does not support are refused too.
- **Java heap.** A dense model split between card and processor restarts once with a larger heap
  when it needs one. A heap you set stays the limit.
- **First start.** The engine measures the use of experts again; what 0.1.0 had kept is mostly not used.

### Known limits

- Models in several parts cannot be pulled; download the parts yourself.
- Muse Glimmer takes no pictures yet, and no strict tools.
- A schema together with tools works only on the families named above. Others, such as Llama 3,
  GPT-OSS, Qwen4 and Muse Glimmer, take one or the other.
- Everything else is in [limitations.md](limitations.md).

## 0.1.0

The first public version. What scallama is, and what to know before you leave it running, is in
the [README](../README.md).

### What runs

- **Families:** Qwen 2.5, 3, 3.5, 3-VL and 4; GPT-OSS; Llama 3 and models in its format (Mistral,
  SmolLM2); Gemma 2, 3 and 4; Granite; Phi 3 and 4; LFM3; embedding models (BERT, Nomic,
  Qwen3-Embedding, EmbeddingGemma 2); decision models. The models that were checked, and how,
  are in [models.md](models.md#which-models-work).
- **Runs, not on the tested list:** gpt-oss:120b, gemma2:27b, gemma4:26b, phi3:medium and
  Flint 1.1. They load with a warning that tool calls, reasoning or the chat format may not
  behave as expected.
- **Opt-in:** Qwen4's prediction layer, which proposes the next token for the model to check
  (`--assistant auto`, one request at a time, the whole model on the card;
  [server reference](server-reference.md#qwen4-prediction)).
- **Refused:** Inkling 2, in a sentence that says it has no engine pass yet; every
  family not named above, in one sentence that names the families the engine runs; the first
  `embeddinggemma:300m`; and a file whose vocabulary splits text in a way the engine does not
  know ([limitations.md](limitations.md#model-families-and-chat-formats)).

### Cards, drivers and toolkits

- Linux on x86-64 or Arm64, with an NVIDIA card from Maxwell (compute capability 5.0) to
  Blackwell and GB10 (DGX Spark). Without a card, `--backend cpu` runs slowly.
- NVIDIA driver 525.60.13 or newer (the CUDA 12 driver interface).
- CUDA toolkit 12 or 13: the engine compiles its kernels at start with the toolkit's NVRTC.
  (11.8 also ran, on an RTX 4090.) Maxwell, Pascal and Volta need 12.x; Blackwell's own code needs 12.8 or newer. The table is
  in [install-reference.md](install-reference.md).
- The cards that ran each release candidate, with their results and speeds, are in
  [tested.md](tested.md).

### Java and building

- Java 22 or newer; Java 25 is recommended, since it also keeps a start-up cache.
- An unpacked release needs no build tools. Building from the source needs [sbt](https://www.scala-sbt.org/download/);
  `install.sh` does both ([install.md](install.md)).
- A release builds without `-Werror`, so a newer JDK or Scala that adds a warning does not stop
  the build.

### The first start on a card

- **Kernels:** the first start compiles the GPU kernels for the card and says so (7 to 67 s on
  the machines tested); later starts take a few seconds ([tested cards](tested.md#the-cards)).
- **Measurements:** the first load of a model times the ways to compute its products and
  attention on the model's own matrices, and keeps the choices. A new driver, toolkit or
  version of the engine may measure again. `scallama tune` measures more, once, for a model
  that will serve many requests together ([tuning.md](tuning.md)).
- Compiled kernels and measurements live in `~/.cache/scallama` (or `$XDG_CACHE_HOME/scallama`,
  or `SCALLAMA_CACHE_DIR`). The directory is safe to delete; the next start measures again.

### Known limits

The full list, with what to do, is in [limitations.md](limitations.md). The main ones:

- The server has no sign-in and no encryption; it listens on `127.0.0.1` unless told otherwise.
- The same prompt can give a different answer when it is decoded together with other requests.
- A mixture-of-experts model split between card and processor does not repeat a greedy answer
  exactly.
- A model larger than the card reads long prompts slowly.
- Some models cannot call tools, and JSON schemas support only some rules.
- One model runs on one machine; several machines are planned.
- The code was written by language models and has not been audited for security.
