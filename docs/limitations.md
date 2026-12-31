# Limitations

Find what you ran into: what you see, why, and what to do.

| What I see | Where to look |
|---|---|
| An error about `libnvrtc` | [Hardware and installation](#hardware-and-installation) |
| The card runs out of memory | [Hardware and installation](#hardware-and-installation) |
| A model behind a sign-in cannot be pulled | [Hardware and installation](#hardware-and-installation) |
| A long prompt is slow on a big model | [Models that are larger than the card](#models-that-are-larger-than-the-card) |
| My model file is refused | [Model families and chat formats](#model-families-and-chat-formats) |
| The model cannot call a tool, or a schema is rejected | [Tool calls and structured output](#tool-calls-and-structured-output) |
| An image URL is rejected, speech requests wait | [Images, sound and video](#images-sound-and-video) |
| No sign-in, wrong model name, answer cut short | [The server and its API](#the-server-and-its-api) |
| The same prompt gives a different answer | [Repeatability of answers](#repeatability-of-answers) |

## Hardware and installation

### The CUDA compiler library is missing

**You see** `error: could not load any of: libnvrtc.so, libnvrtc.so.13, ...` on the first run.
**Why:** the engine compiles its kernels with NVRTC, which comes with the CUDA toolkit.
**Do:** install the toolkit or point the engine at it ([which CUDA](install-reference.md#which-cuda)).

Only NVIDIA cards are supported. Without one, `--backend cpu` runs, slowly.

### The card runs out of memory after the model loads

**You see** a memory error on a long prompt, e.g. with `--parallel 4 --context 8192`.
**Why:** every slot needs room for its keys and values, and the cache grows with the text.
**Do:** lower `--parallel` or `--context`, or use `--kv-cache q8`
([when it fails](install-reference.md#when-it-fails)).

### A split model has missing or ambiguous parts

**You see** `pull` report a missing part or several sets for one quantization.
**Why** All parts must have the same folder, base name and part count, with numbers from
`00001` through that count. **What to do** Choose another listed quantization. If the
repository has several sets, you can download one complete set into a folder yourself
and give `run` its first file ([files and formats](models.md#files-and-formats)).

### Gated models cannot be pulled

**You see** `pull hf.co/OWNER/REPO` reports the model as missing when the page asks you to
sign in. **Why:** downloads are anonymous. **Do:** download the GGUF file yourself and
give its path ([getting a model](install-reference.md#getting-a-model)).

## Models that are larger than the card

### A split model reads long prompts slowly

**You see** a long wait before the first word, e.g. `llama3.3:70b` on a 24 GB card.
**Why:** the layers that do not fit run on the processor; experts that do not fit run there too or
are copied to the card when they are needed.
**Do:** shorten the prompt or pick a file that fits the card
([models larger than the GPU](models.md#dense-models-larger-than-the-gpu)).

## Model families and chat formats

### Some families do not run

**You see** `error: 'deepseek2' is a family of models this engine does not run:` followed by
the families that do. **Do:** pick a model from the [tested list](models.md#which-models-work).
A model of a supported family that is not on the list loads with a warning: its tool calls,
reasoning or chat format may not work.

### Nemotron 3.5 Lightning

The [store file](models.md#nemotron-35-lightning) ends with a
[prediction (MTP) layer](server-reference.md#prediction-layer), which drafts only on a card of
40 GB or more. With it the store file has written code, prose and reasoning on one 48 GB card.
The checks of tool calls used the published `Q4_0` file.
Very long prompts can still be slow. Six blocks attend to the entire prefix. On cards
where the engine uses cuBLAS for this, it now fits more queries into a product while
the prefix is short, even if the cache already has room for the whole prompt. As the
prefix grows, fewer queries fit and each reads more keys. On the 48 GB card a prompt of
35,000 tokens takes 37 seconds, and one of 95,000 takes 167.
Lightning has no image input. A projector, a separate draft model, grouped routing
and extra branches are refused.

### NemoChonk Nano takes no video, no drafter and no small cache format

It takes still images only, in messages of the user and of tools, and only with the
[projector file](models.md#nemochonk-nano-preview) loaded. A video, or a picture in another
message, gets HTTP 400. A prediction (MTP) layer at the end of a file is left alone: the only
guesses are those from text already in the conversation (prompt lookup). On CUDA leave out `--kv-cache q8`.
The decoder needs native KV storage and uses a separate float32 index.
Foresight, which begins the next step before the last one has been read, is off for this model.
The engine refuses changes to the preview's normalization, activation and routing
rules and unknown `nemochonk.*` parameters. Some of the smallest files have experts in the format IQ1_S,
which it does not read. The loader names the tensor and `IQ1_S` (ggml type 19). Take a larger file.

If loading warns about host RAM, free enough for the [mapped file](models.md#nemochonk-nano-preview)
or use a smaller model. Reading the same missing experts repeatedly from disk
can make generation extremely slow. The model was tried on a 24 GB card in a machine with 251 GB of
RAM; smaller cards and machines with less RAM than the file were not tried.

### Muse Glimmer takes still images only, and only where all of it fits the card

**You see** a video is refused on a Muse Glimmer model; `runs without its encoder for images: the
card has no room for it beside the model`; or an encoder of a kind the engine does not know
(`muse-glimmer`), or a `dflash` file other than Muse Glimmer 1.5's or Inkling 2 Mini's, is refused by name. **Why:** the
engine does not have the pooling and the marks of its video frames; layers cannot be shared with the
processor while an image encoder is on the card; and the encoder of release 1.0 and other kinds of
`dflash` drafts are not read. **Do:** send single frames as images; use a card with more than 16 GB for
images; use the 1.5 projector and the 1.5 [draft](server-reference.md#muse-glimmers-draft).

### Inkling 2 Mini takes no video and no small cache format

**You see** HTTP 400 for a request with a video, and for one with an image in a system or assistant
message; `--kv-cache q8` is refused. **Why:** the model was made for still images, in messages of the
user and of tools; and its layers read keys and values in the native format only. **Do:** send single
frames as images, and leave the cache format to the engine. Its bundled
[draft](server-reference.md#inkling-2-minis-draft) runs by default for a single request where the card
keeps room for all experts and the context.

### Inkling 2 Mini writes slower as a conversation grows

**You see** on an RTX PRO 4000 (24 GB) the speed of the start of a conversation still after 3,700
tokens, and about nine tenths of it after 18,000. **Why:** every token it writes reads the
conversation behind it, the last 1,024 positions in most of its layers and all of them in some.
Where several long conversations need more memory than the card has beside the model, some of its
experts leave and come back from the host's memory when they are chosen. **Do:** give
`--context` the length you need, so that the experts keep their places.

### EmbeddingGemma 300M is refused

**You see** `this is a Gemma 3 embedding model` when `embeddinggemma:300m` (also `:latest`)
loads. **Why:** its file calls itself Gemma 3, but it reads a text in both directions and has
two more layers behind the pooling, which the engine does not run. **Do:** use
`embeddinggemma-2:740m` or another [embedding model](models.md#embeddings).

### A file is refused for the way it splits text

**You see** `tokenizer.ggml.pre is 'minicpm5', a way to split text that this engine does not
know`. **Why:** the family is one the engine runs, but the file's vocabulary was made for text
that is cut into words by other rules. Read with the wrong rules, a prompt would be
misread without a sign of it. Files of MiniCPM5 2B, Minerva 7B, Viking, Seed-Coder and Bilge 9B are
refused for this, and newer conversions of DeepSeek LLM and DeepSeek Coder.
**Do:** pick a model from the [tested list](models.md#which-models-work).

### Mistral's default system message with dates is not written

**You see** a conversation with an Instruct file of Mistral 3 and no system message has no system
block, while the publisher's template writes a long default system message with today's and
yesterday's dates. **Why:** the engine leaves this default message out. **Do:** pass the system message you want
([chat formats](models.md#chat-formats)).

### A Mistral 3 embedding, rerank or decision model is refused

**You see** `this is a mistral3 model with attention.causal=false` when a non-causal `mistral3`
file loads. **Why:** those models read a text in both directions and the engine does not run
them yet. **Do:** use a causal Mistral 3 text model, or another family
([models](models.md#which-models-work)).

### Ministral 3 3B Reasoning makes up an answer instead of calling a tool

**You see** an invented result, or a long thought without an answer. **Why:** the model is weak at this. With a tool on
offer it called it for one of ten questions here, and for six with a system text of our own; its probabilities agree
with a double-precision reference. **Do:** use the Instruct file of the 3B or a larger model for tools
([figures](model-validation.md#ministral-3)).

### Mistral 3 takes still images only

**You see** a picture is refused with `its image encoder is a separate file that was not loaded. Name it with
--projector FILE.`, or a video is refused. **Why:** the publisher's files keep the encoder in a projector file
of its own, and these models read no video. **Do:** name the projector with `--projector FILE`, or take the model
from the Ollama store, whose files have the encoder inside.

### Phi 128K files default to 4,096 positions

**Why:** these files have two sets of rotary factors and the engine cannot switch sets under
a kept cache. **Do:** pass `--context` for a longer text; the whole conversation then uses the
long set ([Phi](models.md#phi)).

## Tool calls and structured output

### Some models cannot call tools

**You see** HTTP 400 `tools_not_supported` for a request with `tools`.
**Why:** the engine has no tool format for that model: DeepSeek R1, Gemma 2 and 3, Granite 3.3,
Mistral v0.1 and v0.2, Mistral files without a [recognized tool template](models.md#chat-formats),
Phi 3 (Medium included) and
Phi 4 Mini, LFM3, MiMo, and any model whose chat format is only recognized by its markers.
**Do:** use a model checked for tool calls ([tested models](models.md#which-models-work)).

### Muse Glimmer 1.0 takes no tools

**You see** HTTP 400 for a request with `tools` on a Muse Glimmer 1.0 file. **Why:** it has another
chat template than 1.5; the engine recognizes it and refuses tools for it. **Do:** use Muse Glimmer 1.5.

### JSON schemas support only some rules

**You see** HTTP 400 for a schema with, for example, `pattern` or `uniqueItems`.
**Why:** output is constrained token by token, and only some rules can be enforced that way.
A rule that would not hold is refused; `format` is only a hint.
**Do:** drop the rule and check the value in your app
([supported rules](server-reference.md#structured-json-and-strict-tools)).

### Llama 3, GPT-OSS, Qwen4 and Inkling 2 take a schema or tools, not both

**You see** HTTP 400 for `response_format` together with `tools`.
**Why:** a turn has to show with its first token whether it is a call or an answer. Llama 3 has
no such token, and GPT-OSS, Qwen4, Inkling 2 and others have no constrained tools here.
**Do:** offer the tools first, then ask for the answer in a request without them
([models that take both](server-reference.md#structured-json-and-strict-tools)).

## Images, sound and video

### The server needs the image itself

**You see** an image given by `https://` URL is rejected. **Why:** the server does not fetch
from the web. **Do:** send the bytes in a `data:` URL
([image requests](server-reference.md#images-sound-and-video)).

### Speech requests run one at a time

**You see** a second `/v1/audio/speech` request waits for the first. Text requests still run
beside it. **Do:** queue spoken answers in your app ([speech](models.md#speech)).

### Video needs ffmpeg

Videos are read with `ffmpeg` and `ffprobe`; install them. A video that does not fit the
context is shown in smaller or fewer frames, so brief details can be lost; use
`--video-parts` for long videos ([video](models.md#video)).

## The server and its API

### The server has no sign-in

**Why:** it is meant to listen on the local address. **Do:** for remote access put it behind
an HTTPS proxy that checks who connects ([server](server.md)).

### A different model answers

**You see** the loaded model answers whatever `model` a completion request names. With a
second model loaded for embeddings, any name other than the decoder's gets HTTP 404.
Omitting `model` or sending `null` selects the decoder in either case.
**Do:** check `GET /v1/models` or start the server with the model you want.

### A full conversation cuts the answer short

**You see** `The answer was cut because the context of 1024 positions is full: ...`.
**Why:** the context holds the conversation and the answer being written.
**Do:** start a new chat with a summary, or raise `--context` if memory allows
([usage](usage.md)).

## Repeatability of answers

### The same prompt can give different answers

**You see** a greedy request (`temperature` 0) gives different text alone and beside other
requests, or between runs. **Why:** batches, drafted tokens checked several at a time, and the
first time a card is seen throttled change the order of sums; two nearly equal scores can
then swap. **Do:** start the server with `--stable-batching` and send `temperature` 0 or a
fixed seed: on the models it covers, plain text without media or a schema then repeats exactly,
alone and beside other requests ([stable batching](server-reference.md#stable-batching)). A seed alone does not ensure that.
Keep the build, model, device and settings the same. For Granite 3.3, give a fixed system
message (the default holds the date).

### Expert choices can change the next word

**You see** on qwen3:30b, GPT-OSS or Qwen4 fast mode picks a different word than full
precision now and then. **Why:** each layer picks a few experts by score; a small rounding
difference can change the pick, and later layers amplify it. **Do:** use `--exact` for a
full-precision comparison.

### A mixture of experts split between card and processor

**You see** the startup line `experts: 5448 of 10240 on the card`, and the same greedy request
gives different answers in a row. **Why:** recent requests decide which experts stay on the
card, and card and processor sum in different orders. A seed or stable batching does not fix
the placement. **Do:** use `--exact` (slower: every expert runs on the card in full
precision). The length of a pass counts too: a long prompt goes through each layer in
several batches, for which the card may take another product than for one, so a conversation
that is taken up again in passes of other lengths can end in slightly other probabilities.
A smaller `--context` or fewer `--parallel` slots keep more experts on the card in
long conversations; in short ones the experts use the memory kept for the context anyway.

### Gemma 4 12B trades prompt speed for precision

On gemma4:12b fast mode keeps 16-bit matrix inputs so rounding does not grow over 48 layers
(where every quantized matrix is Q4_K, Q6_K, Q4_0, Q8_0, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
IQ4_NL, IQ4_XS or NVFP4; other mixes keep 8-bit inputs);
long prompts read a little slower ([tuning](tuning.md#gemma-4-12b-on-cuda)). Close choices can
still differ from `--exact`.

### Extreme values in selected-block attention

Qwen4's sparse attention computes in FP32, also with `--exact`. If a score or sum overflows
with finite inputs, CUDA repeats that head in FP64; with an FP32 cache it does so too where a
weight falls below the normal FP32 range. The rows of a longer prompt go another way where neither `--exact` nor `--stable-batching`
is given and the card has compute capability 8.0 or later: their queries and attention weights
are rounded to FP16. With an 8-bit cache their keys and values are rounded to FP16 too. There
only a head whose query is beyond the FP16 range is repeated in FP64, and a weight too small
for FP16 counts as zero. FP16 and Q8 caches can still lose very small weights. For a wider
reference use `--backend cpu`.

## Planned

Running one model across several machines.
