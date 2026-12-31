# Models

Which models run and what each can do. The table answers most questions; the sections after
it say what a user must know about each family. Larger checkpoints and runs on rented cards
are recorded in the [model validation library](model-validation.md).

Speeds below are for one request on a warm card unless a line says otherwise. They show the
order of magnitude; another host of the same card can differ.

## Tested, supported, not supported

`scallama list` shows one of three states for every model in the local stores:

- **tested**: the model is on the engine's list
  (`model/TestedModels.scala`) with what was
  checked of it. It loads without the warning that the next state gives.
- **supported, not tested**: the family is one the engine runs, but this checkpoint was not
  checked. It usually works; at load the engine warns that tool calls, reasoning or the chat
  format may not behave as expected.
- **not supported**: the engine does not run the family and refuses the file in one sentence
  that names the families it does run. A file of a family it runs is refused too where its
  vocabulary splits text in a way the engine does not know, or where it is the first
  EmbeddingGemma, which calls itself Gemma 3 ([limitations](limitations.md#model-families-and-chat-formats)).

The listing also flags larger variants whose architecture name matches a
smaller supported model. Nemotron Super and Ultra project rows to a smaller
width for the routed experts, and the loader refuses them. Mistral 5 Flash
(422B, or 434B with the prediction block) has the architecture of NemoChonk Nano
with other settings for its decay and its router. The engine reads them, but it
has not run the real weights yet. The listing reads only a summary and cannot
check individual tensor formats.

A model is known by its family and its name: the Ollama store name when loaded by name
(`qwen3:14b`; a quantization tag such as `qwen3:14b-q8_0` is the same model), otherwise what
the file calls itself. So another quantization of a tested model counts as tested, and a
fine-tune that kept its base's name and size counts as the base. Lightning with a
prediction layer is listed separately as untested. A few files from the
Ollama store name nothing in their header (some gemma2:9b, gemma3:4b, gemma4, qwen3-vl, qwen3.5
and qwen3.6 files); loaded by path, they show the untested warning.

## Which models work

"Checked" lists what was compared with a reference implementation or by `verify.sh` (fast
kernels against exact mode, known answers, JSON, tool calls, four requests at once).

| Model | Family | Checked | Notes |
|---|---|---|---|
| qwen3:0.6b, 1.7b, 14b | qwen3 | text; tools on 14b | `verify.sh` on many cards ([tested.md](tested.md)) |
| qwen3:30b | qwen3moe | text; first-token log probabilities checked against a reference implementation | Mixture of experts; [larger than the card](#models-larger-than-the-gpu-mixture-of-experts) |
| qwen3-coder:30b | qwen3moe | text, tool calls; checked against a reference implementation | all experts fit on a 24 GB card |
| qwen3-vl:4b, 8b | qwen3vl | text, images, video; checked against a reference implementation | |
| Qwen3 Instruct of July 2025 (4B, 30B), Qwen3-VL Instruct | qwen3, qwen3moe, qwen3vl | chat format matches the publisher's templates | never reasons; not on the tested list |
| qwen3.5:0.8b, qwen3.5:latest (9B) | qwen35 | text, reasoning; 9B also images and video; checked against a reference implementation | [Qwen3.5](#qwen35) |
| qwen3.5:4b | qwen35 | text, tool calls; checked against a reference implementation | [Qwen3.5](#qwen35) |
| qwen3.6:35b | qwen35moe | text, images, reasoning, tool calls (`verify.sh`); checked against a reference implementation | Mixture of experts; [Qwen3.5](#with-a-mixture-of-experts-qwen35moe) |
| qwen3.8:27b | qwen35 | text, tool calls; checked against a reference implementation | needs a 24 GB card to run whole; [Qwen3.5](#qwen35) |
| qwen4:35b-a3b | qwen4exp | text, images, reasoning, tool calls; checked against a reference implementation (images: one picture) | [Qwen4](#qwen4-qwen4exp) |
| Qwen4 35B-A3B tunes without their n-gram table | qwen4exp | one coding tune checked against a reference implementation | needs `--ngram-table`; [Qwen4](#qwen4-qwen4exp) |
| muse-glimmer-1.5:30b | muse-glimmer | text, reasoning, tool calls; checked against a reference implementation | images on a card that holds the whole model, no video: checked against a reference implementation; about 56 tokens/s on an RTX 4090; [Muse Glimmer](#muse-glimmer) |
| inkling-2-mini (26B, 128 experts) | inkling2_loop | text, reasoning, tool calls (`verify.sh`), images; checked against a reference implementation | no video or sound; a 24 GB card holds it whole; 64 to 77 tokens/s on an RTX PRO 4000, about 52 on an RTX A4000 (16 GB); [Inkling 2 Mini](#inkling-2-mini), [figures](model-validation.md#inkling-2-mini) |
| mistral-5-nano (NemoChonk Nano Preview, 95B, 512 experts) | nemochonk | text, reasoning, tool calls (`verify.sh`), images; the MXFP4 file checked against a reference implementation | no video, no drafter; images need the projector file; about 60 tokens/s on an RTX 3090 with most experts in host memory; [NemoChonk Nano](#nemochonk-nano-preview), [figures](model-validation.md#nemochonk-nano-preview-mistral-5-nano) |
| lfm2.5:8b | lfm2moe | text, reasoning, tool calls ([figures](model-validation.md#lfm25)) | 32 experts; a file from Hugging Face, given by its path; about 380 tokens/s on an RTX 3090; [LFM2.5](#lfm25) |
| lfm2.5:24b | lfm2moe | text, reasoning, tool calls ([figures](model-validation.md#lfm25)) | 64 experts; a file from Hugging Face, given by its path; about 260 tokens/s on an RTX 3090; [LFM2.5](#lfm25) |
| nemotron-3.5-lightning:30b | nemotron_h_moe | text, reasoning, tool calls (`verify.sh`) | 128 experts. The [Q4_0 file](#nemotron-35-lightning) fits on a 24 GB card and writes about 170 tokens/s on an RTX 3090 ([figures](model-validation.md#nemotron-35-lightning)). The store file skips MTP and is untested. |
| qwen2.5:3b | qwen2 | text; checked against a reference implementation | |
| qwen2.5-coder:7b | qwen2 | text; checked against a reference implementation | no tool calls |
| deepseek-r1:1.5b | qwen2 | text, reasoning (before every answer); checked against a reference implementation | |
| deepseek-r1:8b (also `latest`) | qwen3 | text, reasoning (before every answer), 39,000 tokens of prompt; checked against a reference implementation | no tool calls; finds less in very long texts ([figures](model-validation.md#deepseek-r1-8b)) |
| qwen3-embedding:0.6b | qwen3 | vectors (last-token pooling); checked against a reference implementation | [Embeddings](#embeddings) |
| gpt-oss:20b | gpt-oss | text, Harmony reasoning, function calls; checked against a reference implementation | [GPT-OSS](#gpt-oss) |
| gpt-oss:120b | gpt-oss | text, Harmony reasoning, function calls; checked against a reference implementation | not on the tested list; [GPT-OSS](#gpt-oss) |
| llama3.2:1b, 3b | llama | text; tools on 1b (`verify.sh`) | |
| llama3.1:8b | llama | text, tool calls; checked against a reference implementation | can call a function that was not offered |
| smollm2:1.7b | llama (ChatML) | text; checked against a reference implementation | |
| mistral:7b (Instruct v0.3) | llama | text; checked against a reference implementation | [Chat formats](#chat-formats) |
| mistral-nemo:12b | llama (Tekken) | text; checked against a reference implementation | 114 tokens/s on an RTX 4090; tool calls with a file from Hugging Face ([figures](model-validation.md#ministral-3)), not with the store's |
| ministral-3:3b | mistral3 | text, tool calls (`verify.sh`), images; checked against a double-precision reference | 9.7 GB of the card with four contexts of 16,384; about 275 tokens/s on an RTX 3090; the Reasoning file often makes up an answer instead of calling a tool; [Mistral 3](#mistral-3), [figures](model-validation.md#ministral-3) |
| ministral-3:8b | mistral3 | text, reasoning, tool calls, images; checked against a reference implementation | the publisher's Reasoning file was tried, not the store's; about 134 tokens/s on an RTX 3090; [Mistral 3](#mistral-3), [figures](model-validation.md#ministral-3) |
| ministral-3:14b | mistral3 | text, tool calls (`verify.sh`), images; reasoning with the publisher's Reasoning file, which was checked against a reference implementation | about 90 tokens/s on an RTX 3090; [Mistral 3](#mistral-3), [figures](model-validation.md#ministral-3) |
| devstral-small-2:24b | mistral3 | text, tool calls (`verify.sh`), images; checked against a reference implementation | 17.2 GB of the card; about 55 tokens/s on an RTX 3090; [Mistral 3](#mistral-3), [figures](model-validation.md#ministral-3) |
| mistral-small3.2:24b | mistral3 | tool calls (`verify.sh`), images; text compared with a reference only for a `llama` file from Hugging Face | about 55 tokens/s on an RTX 3090; [Mistral 3](#mistral-3), [figures](model-validation.md#ministral-3) |
| mistral:7b-instruct-v0.2 | llama | chat format matches the publisher's tokenizer library | not on the tested list |
| granite3.3:2b | granite | text; checked against a reference implementation | no tool calls; give a system message (the default holds the date) |
| granite4.2:3b, 8b | granite | text; checked against a reference implementation | |
| granite4.2:30b | granite | text, tool calls; checked against a reference implementation | |
| gemma2:2b, 9b | gemma2 | text; checked against a reference implementation | [Gemma](#gemma) |
| gemma2:27b | gemma2 | text checked against a reference implementation | not on the tested list; 53 tokens/s on an RTX 4090 |
| gemma3:1b | gemma3 | text; checked against a reference implementation | no tool calls |
| gemma3:4b | gemma3 | text, images; checked against a reference implementation | no tool calls |
| gemma4:12b | gemma4 | text, images, sound, video; checked against a reference implementation | [Gemma](#gemma) |
| gemma4:e2b | gemma4 | text, images, sound, video; checked against a reference implementation | |
| gemma4:e4b | gemma4 | text, tool calls; checked against a reference implementation | its images and sound were not checked |
| gemma4:31b | gemma4 | text, tool calls, images ([figures](model-validation.md#ornith-15-35b-bonsai-25-27b-and-gemma-4-31b)) | needs a card with 24 GB; not held against `--exact` there, for which the memory is short |
| gemma4:26b | gemma4 (experts) | text checked against a reference implementation | not on the tested list; [Gemma](#gemma) |
| nemotron-3.5-bolt:e4b | gemma4 | text, images, sound, video; checked against a reference implementation | |
| ornith:9b, ornith-1.5:9b | qwen35 | text; checked against a reference implementation | |
| ornith-1.5:35b | qwen35moe (experts) | text, tool calls, images ([figures](model-validation.md#ornith-15-35b-bonsai-25-27b-and-gemma-4-31b)) | [With a mixture of experts](#with-a-mixture-of-experts-qwen35moe) |
| bonsai-2:2b | qwen35 (Q2_0, turned basis) | text; checked against a reference implementation | 180 tokens/s, 2.3 GB on an RTX A4000 |
| bonsai-2.5:27b | qwen35 (Q2_0, turned basis) | text, tool calls; checked against a reference implementation | a file from Hugging Face, given by its path |
| mimo-v2.6:9b | qwen35 | text, images (with its Qwen3-VL projector); checked against a reference implementation | no tool calls |
| lfm3:1.7b | lfm3 | text; checked against a reference implementation | no tool calls; [LFM3](#lfm3) |
| lfm3-vl:2b, lfm3-omni:2b | lfm3 | text, images, video; Omni also sound and speech; checked against a reference implementation | no tool calls; [LFM3](#lfm3) |
| lfm3-audio:2b | lfm3 | text, sound, speech; checked against a reference implementation | no tool calls; [Speech](#speech) |
| phi4-mini | phi3 | text; checked against a reference implementation and Microsoft's tokenizer | no tool calls; [Phi](#phi) |
| phi3:mini (128K) | phi3 | text; checked against a reference implementation | [Phi](#phi) |
| phi4 (14B) | phi3 | text; checked against a reference implementation | [Phi](#phi) |
| phi3:medium (128K) | phi3 | text checked against a reference implementation | not on the tested list; [Phi](#phi) |
| all-minilm | bert | vectors (384 dimensions); checked against a reference implementation | [Embeddings](#embeddings) |
| mxbai-embed-large | bert | vectors (1,024 dimensions); checked against a reference implementation | |
| bge-m3 | bert (XLM-RoBERTa) | vectors (1,024 dimensions); checked against a reference implementation | |
| nomic-embed-text | nomic-bert | vectors (768 dimensions); checked against a reference implementation | |
| embeddinggemma-2:740m | gemma-embedding2 | vectors; checked against a reference implementation | [Google's model card](https://ai.google.dev/gemma/docs/embeddinggemma/model_card_2) gives a context of 8,192 tokens; the first `embeddinggemma:300m` is refused |
| kev:0.8b-q8_0 | qwen35, decision `kev` | decision probabilities checked against a reference implementation | [Decision models](#decision-models) |
| tev1:0.8b, 4b | qwen35, decision `pplx-decider` | decision probabilities checked against a reference implementation | |
| nimble:9b | qwen35, decision `nimble` | decision probabilities checked against a reference implementation | |
| d3:2b | qwen35, decision `vllm-d3` | decision probabilities checked against a reference implementation | |
| d1:3b | lfm2, decision `lfm2-d1` | decision probabilities checked against a reference implementation | |
| d1-omni:600m | lfm2, decision `lfm2-d1-omni` | decision probabilities with text, images and sound; checked against a reference implementation | |
| clef-flash:9b | clef (qwen35 + joint head) | decision probabilities for text; checked against a reference implementation | |

Flint 1.1 ([Flint](#flint-11)) is supported and was run on an RTX 4090
([figures](model-validation.md#flint-11)). It is not on the tested list.

## Files and formats

- **GGUF** versions 2 and 3.
- **Split GGUF** (`…-00001-of-00003.gguf`): give the first part. The others are found beside
  it by their names, so keep the names and put all parts into one folder. The reader names
  missing, doubled or incomplete parts. It checks the part numbers, counts and tensor names.
  If the writer pads every tensor to four dimensions, the reader recognizes the padding
  across all parts, including a part that holds only expert matrices.
  Where parts give a model name or architecture, these must agree apart from case.
  A blank name or the placeholder `Source` does not count. Parts that give only
  counts and numbers can be indistinguishable from those of another model.
  [Pulling from Hugging Face](install-reference.md#getting-a-model) checks each part
  against its SHA-256 digest and keeps all parts under one model name.
- **Damaged files.** Loading fails if a tensor name occurs twice or its data lies outside
  the file or starts at an unaligned offset. The message names the tensor. For repeated
  metadata keys the last value counts. Other checks cover sizes that overflow, missing
  normalization tensors, and bad image or audio metadata.
- **Token types.** Each token needs an entry in `tokenizer.ggml.token_type`. Extra entries
  beyond the vocabulary are ignored. Several tokens can have the same text.
- **Decoder norms.** A gain needs one value per coordinate of the row being normalized.
  For query and key norms this is the width of one head in that layer. For the input,
  post-attention and final norms it is the model width.
- **Unused weights.** The decoder warns about some weights it cannot apply, including
  biases on the output and dense feed-forward projections, a fused attention bias and
  a learned gain on attention values. Check the named tensors before relying on the
  answers. The tensor table cannot tell whether a bias is zero or a gain is one.
- **Rotary positions**: unscaled, linear and YaRN. YaRN is refused for text encoders, for models
  that turn only part of a head, and, outside GPT-OSS, for models with windowed layers. Other
  scaling types are read only where the file gives no factor or a factor of 1. Mistral 3 files also
  scale their queries by position past the original context (`attention.temperature_scale`, or
  `rope.scaling_beta` in files from the Ollama model store; both are read and must agree).
- **Parts beside the weights.** A draft layer in Ollama's manifest of the model (a Gemma 4
  assistant, or an ordinary model with the same vocabulary) is used as a draft. A part the engine does not
  know (an unknown draft, encoder or voice) is left out with one line, and a request that
  needs it is refused. An unknown decision head refuses the model. A copy pulled before the
  registry added an assistant says so at load; `scallama pull NAME` fetches it.

### Weight formats

The kernels read F32, F16, BF16, Q8_0, Q4_0, Q2_0, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
IQ4_NL, IQ4_XS, MXFP4, NVFP4 and Q2_K through Q6_K as stored. Q5_0 and Q1_0 become Q8_0 (exact).
Q4_1 and Q5_1 become F32, with two exceptions. The Q4_1 matrices of Muse Glimmer 1.5's image
encoder stay as stored. In gated experts, down matrices become Q8_0 where the card cannot use
them as stored: Gemma 4 26B's Q5_1 matrices, which come with a factor for each expert, and the Q5_0
ones of some Qwen3.8 Flash Next files. The card rewrites them, except
for the codebook formats IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S, which the processor
rewrites. An NVFP4 matrix is
multiplied by the scale that the file keeps beside it, one for each expert. A file with such a scale
beside a matrix of another format is refused, except for the two that Gemma 4's experts have
and the single F32 scale of an F8_E4M3 token table.
NVFP4 files with blocks of 40 bytes, written before the format was settled, are refused. Bonsai 2
stores weights times signs and a Hadamard transform; the engine turns the inputs the same way.
For Ternary Bonsai 2.5 27B choose `Ternary-Bonsai-2.5-27B-Q2_0.gguf`. The engine refuses
the PQ2_0 and PTQ1_0 files. This model groups the value heads by key before turning the
input to the output projection of linear attention. On the processor the engine keeps
its matrices in the mapped file and decodes rows as it needs them.

### Chat formats

Each family has its own template. A model without one is recognized by the marker tokens of its
format (ChatML, DeepSeek, Mistral, Phi) and gets plain turns without tool calls; one whose format
is not recognized still loads and continues raw text (`--raw`). Mistral instruct models are
written as Mistral's own tokenizer library writes them, by the generation their vocabulary shows
(V1 for v0.1/v0.2 and Mixtral 8x7B, V3 for v0.3, Mixtral 8x22B, NeMo and Small 22B,
V7 for Large 2411, Small 24B and later). Tools need a recognized template
and the controls for it in the vocabulary. In Mistral Large 2411 chat, each nonempty turn
gets one leading space. When the V7 SentencePiece file leaves that space to the template,
the engine adds it there. Raw text keeps the file's prefix setting.

One conversion of Mixtral 8x22B lost the scores of its tokens and the control tokens of its chat format. Such a
file is refused, as every prompt would be split wrongly. Other files of the model are read.

The engine reads three forms of `[TOOL_CALLS]`.

- [Ministral 3](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512/blob/main/chat_template.jinja)
  and [Devstral Small 2](https://huggingface.co/mistralai/Devstral-Small-2-24B-Instruct-2512/blob/main/chat_template.jinja)
  write `name[ARGS]{…}` after each opener. Results follow in call order. A call that lacks `[ARGS]` is
  read too where the name is an offered function: Ministral 3 3B Reasoning often writes it so.
- [Small 3.2](https://huggingface.co/unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF)
  writes `name[CALL_ID]id[ARGS]{…}`; a call whose ID it left out is read too. Its [V11 tokenizer](https://mistralai.github.io/mistral-common/code_reference/mistral_common/tokens/tokenizers/instruct/#mistral_common.tokens.tokenizers.instruct.InstructTokenizerV11)
  puts the same ID before `[TOOL_CONTENT]` in the result.
- [Small 2501](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501/blob/main/chat_template.jinja)
  and Small 3.1 write one JSON list of calls with names, arguments and IDs. Their results
  use `[TOOL_CONTENT]`. [NeMo](https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407/blob/main/tokenizer_config.json)
  and [7B v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3/blob/main/tokenizer_config.json)
  write the list with a result object containing `content` and `call_id`. A call without an ID is read too. The
  list forms were checked against the publisher's templates, not with a running model.

The templates in the files supply
a long default system message with today's and yesterday's dates; the engine does not write it,
so a conversation without a system message has none, and one that needs it passes it.
The [Ministral 3 GGUF template](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF)
can list tools immediately after the system message. Templates that list them at the first
user message require one. When merging adjacent assistant messages the engine leaves
each call next to the text that preceded it, even if more assistant text follows.

The tokenizer also reads `tekken-num3` from [NemoChonk Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/tekken.json).
It groups numbers in threes from the right, so `1234567` splits into `1`, `234` and `567`
before byte-pair encoding.

NemoChonk (`nemochonk`) has a separate template. It writes the tools and model settings
once, before the first user turn. Offering tools requires a user message unless calls are
disabled. For other decoders the engine checks that both the template and the vocabulary
have the controls for messages, settings, thoughts, tools, calls and results.
Its [GGUF template](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF)
sets the reasoning effort to `low`, `high` (default) or `max` and has no switch to turn reasoning
off. The Scala API and command line write `medium` as `high`. See
[tool calls](server-reference.md#tool-calls) for the HTTP format.

## Nemotron 3.5 Lightning

`scallama pull nemotron-3.5-lightning:30b` fetches a 25.4 GB
[GGUF](https://ollama.com/library/nemotron-3.5-lightning:30b). The engine uses the
first 52 blocks. The final multi-token prediction (MTP) layer
[drafts](server-reference.md#prediction-layer) where the card has room for it and is skipped elsewhere. The file
declares a context of 1,048,576 tokens. The [memory requirements](tuning.md#q8-kv-attention)
differ from Q4_0. The store file has run on a 48 GB card
([figures](server-reference.md#prediction-layer)), without the checks below. The startup message says `MTP layer not used` where the layer was skipped.

The checks for text, reasoning and tool calls on CUDA and on the processor
([figures](model-validation.md#nemotron-35-lightning)) used the 18.9 GB
[`Q4_0` file](https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF). A 24 GB card holds it whole
beside a context of 262,144 tokens. An RTX 3090 writes about 170 tokens/s for one request and about 400 for four together, and reads a prompt at up to 4,500 tokens/s.
The same `nemotron_h_moe` decoder also loads larger models of the family whose routed experts run at a narrower latent width (`moe_latent_size`, such as Nemotron 3 Super 120B, 3.5 Super VL 120B text and 3 Ultra 550B); those models have not yet been run on a card with full weights.

Lightning (`nemotron_h_moe`) uses the `pixtral` tokenizer. Its chat
starts with a system turn even when empty. HTTP chat enables thinking by
default. On the command line, use `--think`. Both
`</s>` and the header's end token stop generation. It calls tools
([chat formats](#chat-formats)): the tool list, past calls and results are written
as the template in the published file writes them.

## NemoChonk Nano Preview

Text, reasoning, tool calls and still images, on CUDA and on the processor, checked against a reference
implementation ([figures](model-validation.md#nemochonk-nano-preview-mistral-5-nano)). An RTX 3090 writes about 60 tokens/s
for one request and about 120 for four together, and reads a prompt at about 310 tokens/s.
`mistral-5-nano` from the Ollama store is this model (53.0 GB, `Q4_K_M` with MXFP4 experts). It comes without a
projector and ends with a prediction block, which the engine leaves alone. The 53.4 GB MXFP4 file has 44.6 GiB of routed experts. Keep enough host RAM free
for the mapped file and the engine. A 24 GB card keeps only part of
the experts; smaller cards were not tried. The engine uses the processor or brings missing weights to the card.
With `--exact` the card computes every expert, uploading missing ones on demand.

Other published files mix formats within a layer and between layers. The CUDA products read MXFP4,
Q2_K, Q3_K, Q4_K, Q6_K and IQ1_M through IQ3_S experts as stored, and can read IQ4_NL projections.
The loader widens BF16 vectors, routers and convolution taps to F32. These combinations still need
checking on a card. If CUDA cannot read an expert's up matrix (for example Q5_0), the loader names
the tensor and format before uploading weights. Use `--backend cpu` for that file. Neither backend
reads [IQ1_S](limitations.md#nemochonk-nano-takes-no-video-no-drafter-and-no-small-cache-format).

Each sequence needs about 30 MiB for its recurrent state and another copy per
mark. The CUDA cache grows by 8 KiB per token (16 KiB with `--exact`), plus
4 KiB for the index if the context exceeds 2,048 tokens. The index must then
cover the whole prefix. See [limitations](limitations.md#nemochonk-nano-takes-no-video-no-drafter-and-no-small-cache-format).

**Still images** need the projector, a file of its own beside the text model (1.8 GB,
`mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`):

```sh
scallama serve --model NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --projector mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
```

Without it the model runs on text and refuses a picture, naming the option. A picture keeps its
place among the words of a message or tool result, and there can be several. A long side of more
than 1,540 pixels is brought down to that, and each side is rounded up to a multiple of 28.
A picture takes one position for each 28 by 28 pixels, one more between two rows: 431 for 640 by 480.
Its rows take at most 1,280 unless `--image-tokens` says otherwise, and a larger picture is made smaller to fit.
The largest, 1,540 by 1,540, needs `--image-tokens 3079`. The encoder stays on the card with
0.2 GB of buffers (0.5 GB for the largest picture), which leaves less room for experts.
Where the card has no room for it a packaged projector is left out, which is said at load, and one
named with `--projector` is refused.

## Qwen3.5

Covers Qwen3.5, Qwen3.6, Qwen3.8 and Ornith (all `qwen35`).

- **Reasoning**: `--think` leaves the `<think>` block open; without it the engine closes it so
  the model answers directly. The prompt tells Qwen3.8 its [effort](server-reference.md#http-server): `xhigh` unless
  the request says `medium` or `low`, which make it think less.
- **Earlier reasoning**: the prompt repeats the reasoning of the steps since the last question, as
  the models' own templates do. Qwen3.8 and Ornith get the reasoning of every earlier answer. A client
  sends it back as `reasoning_content`.
- **Memory**: three of four layers keep a fixed-size state (1 MB a layer on 0.8B, 2 MB on 9B)
  instead of a growing cache. That state cannot be wound back, so a session keeps a few
  snapshots (after the first turn or two, the last complete turn, the end) and resumes a shared
  prefix from them. A separate draft model (`--draft`) cannot be used.
- **Prediction layer**: the files of Qwen3.8 27B and Qwen3.6 27B hold a layer that drafts for a
  request that is alone. The engine uses it by itself: 1.7 to 2.4 times the speed on an RTX 4090.
  The model checks every drafted token, so the text is that of plain steps on the same server
  ([server reference](server-reference.md#prediction-layer)). On a split text model the
  engine times the layer on the card before deciding whether to keep it. A packaged image
  encoder that prevents the split is left out. An explicitly named projector must fit.
- **Speed** (RTX A4000): 0.8B about 240 tokens/s; 9B (Q4_K_M) 57 tokens/s, prompts at
  about 2,200 tokens/s, 162 tokens/s in total for four requests.

### With a mixture of experts (qwen35moe)

Qwen3.6 35B-A3B, Qwen3.5 35B-A3B and Ornith 1.5 35B have the layers above with 256 experts in place
of the dense block, of which a token uses 8, and one shared expert that every token uses. Chat,
reasoning, tool calls and the fixed-size state are as in Qwen3.5.

- **Memory**: a Q4_K_M file has 22 GB. On a smaller card part of the experts stays on the
  processor ([larger than the card](#models-larger-than-the-gpu-mixture-of-experts)).
- **Speed** (qwen3.6:35b): on an RTX A4000 with 5,778 of 10,240 experts on the card about 85
  tokens/s for one request and 180 in total for four; on an RTX 4090, which holds them all, about 214
  and 580, prompts at about 11,000 tokens/s.
- **Context**: without `--context` each slot gets what all slots can have at once in the memory beside
  one layer's experts; the other experts give way as conversations grow
  ([server reference](server-reference.md#keyvalue-cache)).
- The prediction layer some files bring is not used.

## Qwen4 (qwen4exp)

Qwen4 35B-A3B: a mixture of experts (3B active) with linear-attention layers, a 160-million-row
n-gram table and sparse attention that reads only the best blocks of a text longer than 2,051
tokens.

- **Memory**: of the 36 GB file, about 22 GB go to the GPU (19.5 GB are experts); the n-gram table stays in the mapped
  file. On a 24 GB card all experts fit; on smaller cards the rest run on the processor, which
  reads them from the file, so the host should have about 18 GB of RAM for them.
- **Smaller files**: experts in the IQ formats that the engine reads ([weight formats](#weight-formats)) run as stored. ISTA-DASLab's
  `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` has 11.3 GiB of experts, and a 16 GB card holds all of them until
  long conversations need the room. Unsloth's `UD-IQ3_XXS` has 13.2 GiB; about seven in eight of
  them fit there. Both files were checked against a reference implementation on prompts of up to
  1,200 tokens, called a tool and read a picture; neither is on the tested list.
  [Ora Computing's files](https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF) with 2.6 and 3.5 bits
  per weight keep every expert on a 16 GB card at a context of 4,096 (RTX 5060 Ti, 92 tokens/s with the first).
  They have had a short check only.
- **Context**: without `--context` each slot gets what all slots can have at once in the memory beside
  one layer's experts (on a 24 GB card about 188,000 tokens for each of four requests); the other experts
  give way as conversations grow. `--kv-cache q8` halves the cache per token.
- **Speed**: RTX 4090 about 170 tokens/s and about 7,200 tokens/s prompt reading; RTX A4000
  (16 GB, experts split) about 60 tokens/s; with no expert on the card about 18 tokens/s on 12
  cores.
- **Reasoning and tools**: reasoning with `--think` in the terminal and over HTTP unless a
  request says `"think": false`; `--reasoning-effort` (`reasoning_effort`) maps to the
  model's low, high and xhigh; over HTTP `none` turns reasoning off.
- **Images and video**: name the model's projector with `--projector mmproj-….gguf`. Video
  is read as pairs of frames. If a large picture runs out of memory beside the expert pool,
  lower `--image-tokens`.
- **Prediction** on one CUDA slot is automatic when it fits at the ordinary context and
  measured decoding gains speed. Use `--draft on` to insist on loading the layer or
  `--draft off` to disable it ([server reference](server-reference.md#qwen4-prediction)).
- **Tunes without the n-gram table** (13 to 22 GB, often left out): name a file or model that
  has it, `--ngram-table qwen4:35b-a3b` or `--ngram-table PATH`. Of a split Qwen4 the part
  with the table is enough here unless an F8_E4M3 table has its scale in another part.
  In that case keep the full split together. A model that has its table needs no `--ngram-table`.
  A Q4_K_M coding tune with a
  Q8_0 table answered at 182 tokens/s on an RTX 4090.

Qwen3.8 Flash Next uses the same architecture with the chat template of Qwen3.8. The
reader recognizes it by the effort instructions and the line breaks around reasoning.
With thinking on, the command line and HTTP default to xhigh. The Scala
`Prompt.Chat` default is medium, which leaves the system message alone.
Low adds a shorter instruction. High and max map to xhigh. The byte-level
tokenizer applies NFC when the file requests it. Flash Next also uses NFC
when the file leaves out the setting, as in the publisher's tokenizer. The processor
decodes the F8_E4M3 n-gram table of the ggml-org NVFP4 file and applies its scale,
including when supplying rows to a card. The card rewrites the Q5_0 expert down matrices of the
Unsloth UD-IQ4_XS and Vultr Q4_K_M files as Q8_0, with the same values and more memory.
Only headers, synthetic weights and prompts were checked. No variant has an inference result here.

`--backend cpu` runs Qwen4 exactly and slowly, for checks.

## Models larger than the GPU: mixture of experts

A model with experts keeps attention, routers and the cache on the GPU, and as many experts
as fit; the rest stay in host memory (the mapped file) and run on the processor or are
uploaded as needed. Where all experts fit, they load at start and the GPU picks each token's
experts. `scallama stats` shows the pool; the startup line says how many experts are on the
card.

| qwen3:30b (Q4_K_M, 18 GB) | Generation, 1 / 4 requests |
|---|---|
| RTX 4090 (24 GB, all experts on the card) | about 260 / 640 tokens/s |
| RTX A4000 (16 GB, experts split) | about 107 / 214 tokens/s |

Experts also use the memory that is kept for the context until conversations need it: a long
`--context` costs speed only once conversations are long. The startup line says how many of the experts
on the card are in that memory.
Mixtral-style Llama files are read too. How the pool works: [design.md](design.md#experts-beyond-the-card).

## Dense models larger than the GPU

A dense model that does not fit puts its first layers on the processor and the rest on the
GPU. This works for Llama, Granite, Qwen2/2.5, Qwen3, text-only Qwen3-VL, Gemma 3/4 and
Muse Glimmer. Gemma 4 E2B and E4B cannot split, because their layers have inputs of their own.
Nor can models with recurrent state (Qwen3.5, LFM2/3) or decision heads, or a model whose image or
sound encoder is in use. They say why at load.

Tested pairs: `llama3.3:70b` (42 GB) on a 24 GB RTX 4090, about 2.4 tokens/s alone and about
4 with `llama3.2:1b` as a draft; `qwen3:32b` (20 GB) on a 16 GB RTX A4000, where the engine declines the
`qwen3:0.6b` draft.
Long prompts read slowly on such a split.

## GPT-OSS

`gpt-oss:20b` uses the Harmony format: reasoning and function calls are parsed from sampled
marker tokens. About 190 tokens/s on an RTX 4090 and 73 on an RTX A4000. `gpt-oss:120b`
(65 GB) runs on a 24 GB RTX 4090 with about a quarter of its experts on the card and the rest in
host memory: 32 to 37 tokens/s in the first answers, 53 to 61 once the experts in use are on the
card, and 67 to 86 after a restart, which starts with the experts used before. Four fixed prompts gave the
same tokens as a reference implementation
([record](model-validation.md#gpt-oss)).

## Gemma

- **Gemma 2** (2B, 9B, 27B): windowed and global layers in turn, soft-capped scores. Q4_0
  stays as stored on the GPU: gemma2:27b writes 53 tokens/s on an RTX 4090.
- **Gemma 3**: no tool calls. Every image is brought to 896 × 896 (256 rows).
- **Gemma 4**: gemma4:12b and gemma4:e2b take images, sound and video, gemma4:31b images.
  gemma4:12b writes about 168 tokens/s with its assistant on an RTX 4090 at 300 W (27 November
  2026). A Gemma 4 that ships an assistant uses it by itself on CUDA, with the native KV cache and
  without `--exact` (`--draft off` disables it). On gemma4:12b fast mode keeps 16-bit inputs to
  hold precision over 48 layers, so long prompts read a little slower; files with
  [some other formats](limitations.md#gemma-4-12b-trades-prompt-speed-for-precision) keep 8-bit inputs.
- **Gemma 4 26B** (experts): text; runs on a 24 GB RTX 4090, and on a 16 GB card with its
  experts split between card and host.
- Gemma 2 and 3 have no system turn: instructions go at the start of the next user turn.

## Phi

`phi3`, `phi4-mini` and `phi4` share one family (`phi3`); the engine reads the fused
projections without copying.

- **Long contexts**: the 128K files (phi3:mini, phi4-mini) have two sets of rotary factors.
  The engine's own context is 4,096 positions; a larger `--context` runs the whole
  conversation on the long set, and such a conversation does not continue past its context.
- **Phi 3 Medium** has no system turn: instructions go into the next user turn.
- **No tool calls** on Phi 4 Mini yet.
- **Speed** (RTX 4090): phi4-mini 225 tokens/s, phi3:mini 260, phi4 82, phi3:medium 100.

## Mistral 3

`mistral3` is the family of Ministral 3 (3B, 8B, 14B), Devstral Small 2 and Mistral Small 3.2.
It has Llama's layers with YaRN positions and a query scale that grows with position past the
original context (`attention.temperature_scale`, or `rope.scaling_beta` in files from the
Ollama model store; both are read and must agree; 0.1 in the published files). Text runs. A `mistral3`
file with `attention.causal` false (embedding, rerank or decision models) is refused at load. It
calls tools ([chat formats](#chat-formats)). In Reasoning files whose own template writes
`[THINK]…[/THINK]`, thoughts are separated into `reasoning_content` and written back in history
between those markers; the Instruct templates beside them leave `[THINK]` as ordinary text. A Reasoning file
thinks because its template's system text asks for it. The engine writes that text where a conversation
has no system message and reasoning is on; a system message of your own takes its place, and the model
then thinks only if yours asks for it. Some
uploads of Mistral Small 3.2 and Devstral Small 2507 are `llama` files, with neither YaRN nor the
query scale.

The files in the Ollama model store (`ministral-3`, `devstral-small-2`, `mistral-small3.2`) are `mistral3`
files with the picture encoder inside, so `scallama run ministral-3` needs no projector. They name YaRN's
settings as the publisher's configuration does (`mscale`, `mscale_all_dim`, `beta_fast`, `beta_slow`), and call
their vocabulary `default` or `llama-bpe`; the engine splits text as Tekken does for every `mistral3` file. The
form of a tool call is read from the template beside the file, so a file of the store that is opened by its path
has no tools.

The publisher's files on Hugging Face come with a separate Pixtral projector (`--projector FILE`: a `clip` file
with `clip.projector_type=pixtral`). Its output width is taken from its `mm.2.weight` tensor and checked against
the decoder's width, not from `clip.vision.projection_dim`. Matrices in BF16, F16, Q8_0, Q4_K, Q6_K or F32 are
read. Without an encoder a picture is refused, naming `--projector`.

Pictures are PNG or JPEG, in user messages and in tool results. A picture keeps its place between the words of the
message and becomes `[IMG]` rows, `[IMG_BREAK]` after each row of cells but the last, and `[IMG_END]` at the end. The
longest edge is at most 1,540 pixels, rounded up to whole merged cells. A picture takes at most 1,280 positions
unless `--image-tokens` allows more, and a larger one is made smaller to fit. The models take no video
([figures](model-validation.md#ministral-3)).

## LFM2.5

Text, reasoning and tool calls, on CUDA and on the processor ([figures](model-validation.md#lfm25)).
Tested are Liquid's `Q4_K_M` files of the [8B](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF) (5.2 GB) and the
[24B-A2B](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF) (14.5 GB). The models take no images.
On an RTX 3090 the 8B writes about 380 tokens/s for one request and about 900 for four together, the 24B about 260
and 570. Both mix attention layers with short convolutions. The
first feed-forward blocks are dense. In the others, each expert's sigmoid probability
plus `exp_probs_b.bias` determines its rank. Only the original probabilities of the winners
are normalized and multiplied by `expert_weights_scale` (1 if absent). A file that specifies
another gating function or turns off normalization is refused.

For chat the engine looks at the assistant opening in the generation block. The 8B model
writes `<think>` itself. The 24B prompt supplies it. Both keep nonempty reasoning only after
the last user turn and reason before a JSON answer. If the template is missing, a clear 8B
or 24B label or name can identify the format (`32x959M` also identifies 8B). The 8B file of the
Ollama store has none of these, and is known by its 24 layers and 32 experts. An ambiguous
size without a template or an unrecognized template leaves only raw text completion.

Tools are listed at the end of the system turn and calls use the native
`<|tool_call_start|>[...]<|tool_call_end|>` block with Python keyword arguments. Required
and named choices, strict schemas, parallel calls and a JSON answer beside tools are held by
a grammar. Both sizes reason before a call or a JSON answer, and the reasoning counts toward
`max_tokens`: with too small a limit the answer is empty and `finish_reason` is `length`.

## LFM3

Liquid's LFM3 mixes short-convolution layers with attention, so like Qwen3.5 it keeps a fixed
state and resumes from snapshots. lfm3:1.7b: 155 tokens/s on an RTX A4000. No LFM3 model takes
tool calls.
lfm3:1.7b, lfm3-vl and lfm3-omni reason unless a request turns it off, lfm3-audio only when a
request asks for it. Told not to think, lfm3:1.7b may still reason and repeat its answer. lfm3-vl and lfm3-omni read images and video; Omni and lfm3-audio hear
sound and speak.

## Decision models

A decision model answers questions about a state with probabilities from one reading of the
prompt: yes or no (`noul`), one of several options (`choice`) or a level (`score`). Use
`POST /v1/systemone` ([server reference](server-reference.md#decisions)) or `scallama decide --request FILE`.
The file names its kind (`<architecture>.decision.type`); seven kinds run, five on Qwen3.5
(`kev`, `pplx-decider`, `nimble`, `vllm-d3`, `clef`) and two on LFM2 (`lfm2-d1`,
`lfm2-d1-omni`). Other kinds are refused at load. Only D1 Omni reads images and sound (its
scores for them are uncalibrated); its prompt is cut to 4,096 positions. The other kinds
refuse a request with images or sound. d3:2b reads its prompt both ways, in one pass of at
most 1,024 tokens. The kinds that read only forwards read the state once per request and keep it
for the next request about the same state.

On an RTX A4000, kev:0.8b answers three questions about a short state in 39 ms and eight
about a 1,400-token state in 124 ms.
On an RTX 4080 SUPER, d1:3b answers a question of 160 tokens with its state in 13 ms (eight such
requests at once in 82 ms) and one of 2,000 tokens in 93 ms.

## Embeddings

An embedding model returns one unit-length vector per input, pooled as the model says
(first token, last token or mean). `POST /v1/embeddings` takes strings or token-ID arrays (up
to 2,048 inputs, 300,000 tokens); `POST /api/embed` is the compatible route with `truncate`.
Both accept `dimensions` for Matryoshka checkpoints. `scallama embed` prints one vector. BERT
encoders use CUDA when a card is there and the processor otherwise (`--backend` chooses).
Details: [server reference](server-reference.md#embeddings).

## Muse Glimmer

Muse Glimmer 1.5 (`muse-glimmer`) is a dense 30B model: 52 layers, three with a 2,048-token
window and then a full one, with QK norms, a gate on every attention output, sandwich norms
and no rotation on the full layers. Checked with Unsloth's UD-Q4_K_XL file, 15.7 GB
([figures](model-validation.md#muse-glimmer-15-30b)). On an RTX 4090 it writes about 56 tokens/s
for one request, 195 for four and 260 for six, and reads a prompt of 9,000 tokens at about 3,150 tokens/s.
Its package holds a [draft model](server-reference.md#muse-glimmers-draft), which the engine uses by itself where it fits.

A 16 GB card holds it only just. By default four requests share it with 4,096 positions each,
too few for a coding agent, and the first layer may run on the processor: an RTX 5080 wrote 53
tokens/s for one request and 167 for four with every layer on the card, an RTX 4080 34 and 107 with
one layer on the processor. Name the context there, `--parallel 1 --context 40960` or
`--parallel 4 --context 12288`: no slower on the RTX 5080, and 41 tokens/s for one request on the
RTX 4080 with either, 136 for four with the second.

[Ora Computing's files](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF) with 2.5 and 3.1
bits per weight run too, as text; both were run on a 24 GB card
([figures](model-validation.md#muse-glimmer-15-30b)). They are not on the tested list.

With the projector of its package, or one named with `--projector FILE`, it takes still images. A
picture becomes one position for each 28 by 28 pixels and keeps its proportions: 391 positions for
640 by 480, at most 1,280 unless `--image-tokens` allows more (up to 4,096). The encoder takes
2.3 GB on the card from a Q4_K_M projector. Where the card has no room for it beside the model, a
16 GB card among them, the packaged encoder is left out, which is said at load, and the model runs
on text. The same applies when the encoder prevents a requested split. Other device errors
do not trigger this retry. A projector named with `--projector` is required to fit. Its rows were
compared with those of the publisher's encoder ([figures](model-validation.md#muse-glimmer-15-30b)).

It takes no video. The projector of Muse Glimmer 1.0 is of another kind and is refused by name, and
so is a `dflash` draft other than Muse Glimmer 1.5's or Inkling 2 Mini's.

The model names a recipient for every message it writes: `to=self` is reasoning, `to=commentary` a
remark beside the answer, `to=user` the answer and `to=NAME` a call in `<atem:function_calls>` XML. `<|eom|>` ends a message and
`<|eot|>` the turn. The system turn states the reasoning effort as `Reasoning strength:` with
low 8, medium 32, high 256 and xhigh 512, defaulting to xhigh; `think: false` and
`reasoning_effort: none` select low. Tools work with every `tool_choice`: a demanded call follows
the reasoning, under a name that was offered. Strict tools are held to their schemas, and an answer schema can
stand beside tools. Muse Glimmer 1.0
has another template: its system turn is the caller's text and states the effort as a word,
`high` by default. The engine writes that turn and refuses tools for 1.0. See [server reference](server-reference.md#tool-calls).

## Flint 1.1

A 49-block mixture of experts (256 experts, 6 per token, one shared). Supported, not on the tested list.
It runs on the processor (`--backend cpu`) and on CUDA in fast and exact mode; the processor
pass was checked against a reference implementation. Fast CUDA refuses a weight without a
supported reader and refuses `--draft`; use `--exact` or `--backend cpu` then.

## Inkling 2 Mini

A looped mixture of experts (`inkling2_loop`): 24 blocks, of which 12 run three times for
every token, with 128 experts of which a token uses 8. `inkling-2-mini` (17.6 GB) runs text on
CUDA in fast and exact mode, and on the processor (`--backend cpu`) at about 12 seconds a token.
A 24 GB card holds it whole:
a conversation there can reach 135,273 positions without `--context`, and as it grows it takes
memory back from the experts, which then come from host memory (four conversations of 18,000 tokens leave all of them on the card, four of 57,000 about two thirds). So do experts the card has no room for: on an RTX A4000 (16 GB)
2,369 of the 3,072 are on the card, and a conversation can reach 72,087 positions. Its 0.75 GB DSpark [drafter](server-reference.md#inkling-2-minis-draft) runs by default for a single request where the card keeps room for all experts and the chosen context, and costs nothing with two or more requests. Its keys and values stay in the native format: `--kv-cache q8` is refused for
it.

Its tokenizer must have exactly as many entries as the unpadded vocabulary. A file
with an extra token is refused at load, even if its embedding table has room in the padding.

On an RTX PRO 4000 (24 GB), started without options, it writes 64 to 77 tokens/s for one request at
the start of a conversation and 61 to 69 after 18,000 tokens. It reads a prompt of 1,100 tokens at
about 2,600 tokens/s and one of 18,000 at about 2,900. With four conversations of 57,000 tokens each
the card is full: it then writes 39 to 55 tokens/s, and reads each of them in about 25 seconds.

On an RTX A4000 (16 GB, limited to 140 W), which cannot hold all of it, it writes about 52 tokens/s at the start of a
conversation and 48 after 11,300 tokens, and reads a prompt of that length at about 1,350 tokens/s.

It takes still images with the projector of its package (0.64 GB), in messages of the user and in
tool results, several in one message too. A picture becomes one position for each 40 by 40 pixels:
192 for 640 by 480, at most 1,280 unless `--image-tokens` allows more (up to 4,096). A larger one is
sampled down to fit, which a full HD screenshot (1,296) just is; the rest are read at their own
size. It takes no video and no sound. Transparent pixels are read as the colour the file gives them.
Its rows and answers were compared with the publisher's encoder and a reference implementation
([figures](model-validation.md#inkling-2-mini)).

The chat format is the model's own: every part of a turn is a message of its own, reasoning in
`<|content_thinking|>`, the answer in `<|content_text|>` and a call as JSON under the name of its
tool, and `<|content_model_end_sampling|>` ends the turn. A system message states the reasoning
effort as a number: low 0.2, medium 0.7, high 0.9 (the default), xhigh 0.99, and 0 where a request
turns reasoning off; the model writes a short thought even then. The engine's prompts were checked
against the template the model file carries. See [server reference](server-reference.md#tool-calls) and the
[figures of the comparison](model-validation.md#inkling-2-mini).

## Images

Models that read images: Gemma 3 and 4, Qwen3-VL, Qwen3.5 9B and Qwen3.6 35B (encoder in the
model file), Inkling 2 Mini, LFM3-VL and Omni, Nemotron 3.5 Bolt, MiMo (with its projector),
Mistral 3 (from the Ollama store, else with `--projector`), and Qwen4, Muse Glimmer and NemoChonk (with
`--projector`). The encoder comes from the Ollama store; `--projector` names another. A
repeated image is found in the cache by its content. Qwen3-VL takes 256 to 1,280 positions a
picture by default (`--image-tokens`, up to 4,096).

The markers a model puts around a picture, a recording or a video in a prompt (Gemma 4's
`<|image>` and `<audio|>`, for one) are no text: where a model writes one into an answer, the
answer is given without it. A request for log probabilities still names the token.

On an RTX A4000 gemma4:12b reads a 640 × 488 photo with its prompt in 0.47 s, qwen3-vl:4b in 0.4 s.

## Sound

Gemma 4 (small models), Nemotron 3.5 Bolt, LFM3-Audio, LFM3-Omni and D1 Omni read sound
through an encoder on the GPU. On an RTX A4000 Gemma 4 reads an 11-second recording with its
prompt in about 0.25 s. Gemma 4 hears in stretches of 30 seconds; LFM3 takes long recordings in
overlapping parts.

## Speech

LFM3-Audio and LFM3-Omni speak (24 kHz):

- `generate --read-out` or `POST /v1/audio/speech` reads a text aloud, female or male voice,
  in one of eighteen languages (English with an American or a British voice).
- `generate --speak` or a chat completion with `"modalities": ["text", "audio"]` writes and
  speaks an answer.

Speech streams in half-second blocks (`"stream": true`): on an RTX A4000 the first sound arrives
after about 0.15 s, and ten seconds of speech take about two. Speech requests run one at a time; text
requests are served beside them.

## Video

Videos need `ffmpeg` and `ffprobe`. Qwen3-VL, Qwen3.5 and LFM3 sample two frames a second as
pairs with their time; Gemma 3 and 4 sample four a second as still images; LFM3-Omni also
hears the sound track. A video may use three quarters of the context: if it needs more, frames
get smaller (down to 64 rows, 70 on Gemma 4) and then fewer; Gemma 3 has one frame size, so
there they only get fewer.

### A long video, part by part

`generate --video-parts` (or `"video_parts": true`) cuts a long video into parts that fit,
writes a note on each, then looks again at the parts a question points to (named times, rare
words, or the model's choice). On a generated 15-minute test video, lfm3-vl:2b answered 12 of 13
questions this way. Reading it whole it answered 0 of 6 at the default context and 3 of 6 with eight
times the context. Notes are kept for eight videos; the first pass took about two minutes, then 3 to
8 s a question (RTX A4000).
