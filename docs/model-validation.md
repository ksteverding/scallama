# Model validation

How scallama's outputs are checked, and what each model family showed. Which models
work, in short, is in [models.md](models.md); which cards ran them is in [tested.md](tested.md).
The suites and tools named here are in the source tree, under `src/test` and `tools`.

## How outputs are checked

**Against a reference implementation.** The same GGUF file runs in scallama and in an
independent implementation. The check compares prompt token IDs first (tokenizer and chat
template), then next-token log probabilities, then greedy text. `tools/model_survey.py`
does a much shorter check for every model in a local store: whether a greedy continuation and a
chat turn begin like the reference's.

**Against an FP64 forward pass.** `tools/reference/logits.py` reads
the GGUF, decodes each quantized matrix with ggml and does the rest in double precision over the
whole prefix, with no cache and no scallama code. It is exact for the weights as stored, so it
separates engine error from quantization error. Memory grows with the square of the prompt, so
keep inputs to a few thousand tokens.

```sh
python3 tools/reference/logits.py model.gguf --save logp.npy 760 6511 314 9338 369
```

It prints the five most likely next tokens with their natural log probabilities (include any
start token yourself). The fixed prefixes: the Granite 3.3 and Qwen3 0.6B rows are recorded
measurements, the others are checked by suites.

| Checkpoint | Prefix in token IDs | Next token | Log probability |
| --- | --- | ---: | ---: |
| Qwen4 | `760 6511 314 9338 369` | 11751 | −1.167557026 |
| Granite 3.3 2B | `1318 18926 432 45600 438` | 2716 | −0.077684211 |
| Qwen3 0.6B (five files below) | `785 6722 315 9625 374` | 279, 7407 or 12095 by file | see [below](#qwen3) |
| DeepSeek R1 0528 8B | `785 6722 315 9625 374` | 264 | −1.105602158 |
| DeepSeek R1 0528 8B | 1,189 IDs in `DeepSeekLogitsSuite` | 24 | −0.035288322 |
| Qwen3.5 0.8B | 68 IDs in `Qwen35LogitsSuite` | 1654 | −1.195093324 |
| Qwen3.6 35B A3B | the same 68 IDs | 13159 | −2.103296658 |
| Qwen3 30B A3B | 29 IDs in `Qwen3MoeLogitsSuite` | 24081 | −0.004839297 |
| GPT-OSS 20B | 111 IDs in `GptOssLogitsSuite` | 48724 | −0.288515438 |

On five of these prefixes the reference, on the CPU and with `--device cuda`, was compared with an earlier
FP64 calculation: the log probabilities of all vocabulary entries agree to within 4.4 × 10⁻⁸.

**Exact and fast paths.** `--exact` computes in FP32 with an FP32 cache. For most families
checked, its KL divergence from the processor or from the FP64 pass is below 10⁻⁹ nats; the sections
below name the exceptions, such as [Flint 1.1](#flint-11). The fast path rounds inputs of
products to 8 or 16 bits, keeps the cache in FP16 or Q8 and picks kernels by timing trials, so
it is checked against a bound instead of for equality.

**The bound for fast predictions.** At every position they check, the suites allow a KL divergence
from the reference over the whole vocabulary, in nats, of at most **0.10** for a dense model and
**0.25** for a model of experts. Other texts can go beyond it ([Qwen4](#qwen4) has examples). The top token must agree unless the fast winner has at least half the
reference winner's probability (a gap of at most ln 2 = 0.693 nats, reported as a near tie).
Many card suites use the processor as reference; others, such as those of Gemma 4, Qwen4, Qwen3.6
and LFM2 with experts, and `tools/measure/verify.sh` use exact CUDA on the same card. Both read the shared bounds in
`tools/measure/fixtures/verify-logprobs.json`.
`verify.sh MODEL` also checks known answers, a JSON schema, a tool call, two equal greedy
runs and four requests together.

Models of experts get the wider bound because a router picks its top experts by score: when
two scores nearly tie, an 8-bit rounding can swap one expert and the change grows through later
layers. 0.25 is about twice the largest such drift measured ([Qwen3-MoE](#qwen3-30b-and-qwen3-coder)).
`SCALLAMA_TEST_STRICT_KL=1` holds a suite to the dense bound.

Gemma 4 12B is checked with each release prompt as one user turn in its chat template, not as
raw text: as raw text its prediction moves between arithmetic routes by more than the bound on
every card tried (the medium prompt's top two are 0.047 nats apart), so a raw check measured the
prompt, not the route. As chat turns, 18 of 20 longer prompts gave the same greedy answer as exact
CUDA on an RTX A4000 (the other two part at a tie) and 20 of 20 on an RTX 2080 Ti. The fixture's
`templated` list names the model.

**Before blaming the engine.** Look at the reference's own top-two gap. On Flint 1.1 the
reference's card and processor runs differ from each other about as much as scallama differs from
either ([Flint 1.1](#flint-11)), and on one prompt of [Gemma 4 26B](#gemma-4) its two best tokens are
0.04 apart. A different first token at such a near tie is not a fault.

**Adding a record.** Give the model revision, the GGUF and projector hashes, backend, hardware,
reference build, context, workload and result. Record skipped checks (missing files, unsupported
operations, capacity) too, so they stay visible.

## Standard benchmarks

Through the OpenAI-compatible server, with the model's own chat template, on an RTX 4090
(December 2026, the build with the kernel lookup fix). GSM8K and IFEval run with
[lm-eval](https://github.com/EleutherAI/lm-evaluation-harness) (`local-chat-completions`, four requests
at once, up to 6,144 new tokens); tool calls with [BFCL v3](https://gorilla.cs.berkeley.edu/leaderboard.html)
through its chat-completions handler.

| Model | GSM8K (5-shot, flexible) | IFEval (prompt / instruction, loose) | BFCL v3 |
|---|---:|---:|---|
| qwen4:35b-a3b Q4_K_M | 96.0% (all 1,319) | 83.7% / 87.9% | simple 93.8%, multiple 94.5%, parallel 90.0%, parallel multiple 87.0%, live simple 81.0%, multi-turn 60.5% |
| gemma4:12b | 93.7% (300) | – | – |
| gpt-oss:20b | 88.8% (400) | – | – |
| qwen3:30b | – | – | simple 94.8%, multiple 95.0%, parallel 94.0%, live simple 90.3% |

Numbers in brackets are the questions asked where not the whole set.

## Cards

Qwen3 0.6B Q4_K_M with `--exact` must give the ten likeliest tokens of the RTX A4000 for
`The capital of France is`, with the same log probabilities at the four decimals the program prints.
These cards were held against it, and all matched. Sustained speeds are in [tested.md](tested.md).

| GPU | Memory (MiB) | Compute capability | Also shown, in FP16 and in Q8 |
|---|---:|---|---|
| GeForce GTX 1060 (3 GB) | 3,072 | 6.1 | four slots with shared pages |
| GeForce GTX 1080 Ti | 11,264 | 6.1 | two prompts of 314 tokens together |
| Quadro P4000 | 8,192 | 6.1 | the same |
| Quadro P2000 | 5,120 | 6.1 | four slots of 1,024: 146 / 124 tokens/s together |
| Tesla P100-PCIE-16GB | 16,384 | 6.0 | the same: 391 / 222 |
| NVIDIA TITAN V | 12,288 | 7.0 | the same: 495 / 403 |
| GeForce GTX 1650 | 4,096 | 7.5 | the same: 129 / 97; LFM2-350M and LFM2-2.6B with two requests in 2.5 GB |
| Quadro RTX 5000 | 16,384 | 7.5 | two prompts of 314 tokens together |
| GeForce RTX 3060, 3070, 3080 | 12,288, 8,192, 10,240 | 8.6 | the same |

Larger models on one card:

| Model | Card | Result |
|---|---|---|
| Qwen2.5-32B-Instruct Q4_K_M | DGX Spark (GB10, compute capability 12.1) | FP16 and Q8 caches agree on 95 of 96 tokens |
| Qwen2.5-72B | ASUS GX10 (the same chip) | valid JSON, and the right answers to two prompts at once |
| Qwen2.5-72B-Instruct Q4_K_M, 44 GB | CMP 170HX, 64 GB | about 23 tokens/s; the right codes from two prompts of 4,260 tokens at once |
| Qwen3 32B Q4_K_M | RTX A6000, 48 GB | the right codes from two prompts of 3,792 tokens at once, FP16 and Q8. Sharing the pages of a common beginning of 337 tokens cut the cache from 12 GiB to 112 MiB |

## Models

In the tables, *exact* is `--exact` and *fast* the default. KL is the divergence over the whole
vocabulary, in nats, the largest of all prompts unless said otherwise. `verify.sh` asks for known answers,
a JSON schema, a tool call, a repeated answer and four requests at once, and holds fast against exact.

### Qwen3

`qwen3:0.6b` is the common file of the suites and of the cards above. `qwen3:14b` passed a tool call in `verify.sh`.

| Check | Result |
|---|---|
| Five files of Qwen3 0.6B in Q2_K, Q3_K_S, Q3_K_M, Q5_K_S and Q5_K_M ([Unsloth](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/tree/50968a4468ef4233ed78cd7c3de230dd1d61a56b)), 15 prompts of 5 to 1,727 tokens each, against the FP64 pass of the same file, RTX 4090 | the FP64 winner in all 75 cases, exact and fast; KL exact below 10⁻¹¹, fast at most 0.0116 |
| Blocks of these formats | decode to the bits of ggml (`LowBitKSuite`) |

The weights themselves move the prediction: after `The capital of France is` Q2_K and Q3_K_S put
token 279 first, Q3_K_M token 7407 and the Q5 files ` Paris` (12095).

### DeepSeek R1 8B

`deepseek-r1:8b` (R1 0528, a Qwen3 of 8B, Q4_K_M, file `e6a7edc1a4d7`) was trained on 32,768 positions and
stretched to 131,072 by YaRN with a factor of 4.

| Check, RTX A4000 | Result |
|---|---|
| Exact against FP64, 5 and 1,189 tokens (`DeepSeekLogitsSuite`) | the three likeliest tokens, within 0.0002 and 0.0005 |
| Fast against a reference implementation, 37,794 tokens | the same next token, −0.062 and −0.075 |
| The same, 39,244 tokens | the same next token, −0.565 and −0.645 |

**It finds less in very long texts.** YaRN also multiplies queries and keys, here by 1.1386. The publisher's
`config.json` has a number, `attn_factor` 0.8782, that makes this 1, but the GGUF file does not carry
it, and the engine does as the file says. In one trial with 24 questions about numbered facts, whole
answers right / first digits right:

| Facts | Scale of the file, 1.1386 | Publisher's scale, 1 |
|---:|---:|---:|
| 700 | 18 / 20 | 20 / 20 |
| 2,800 | 2 / 5 | 7 / 13 |

A file that carries the number as `rope.scaling.attn_factor` gets it applied.

### Qwen3 30B and Qwen3-Coder

| Check | Result |
|---|---|
| `qwen3:30b`, exact against FP64, 22 prompts of 5 to 4,100 tokens | every winner; KL at most 10⁻⁹ |
| Fast against the processor, RTX 4090 and RTX A4000 | all 53 winners; KL at most 0.118 |
| The 66 prompts of the [table below](#models-of-experts-on-66-prompts) | 2 misses; mean KL 0.0032 |
| Qwen3-Coder-30B-A3B Q4_K_M, RTX A6000 | the right function of two, answers from results, streamed and whole calls with strict schemas |
| The same, RTX A4000 with experts in host memory, and RTX 3090 Ti | strict calls in two steps |

**Why models of experts have a wider bound.** The 0.118 is the first prediction after `The capital of France
is`. Forcing each kernel in turn gave 0.0004 to 0.118 there, by the order in which float32 terms are
added, and 1,000 runs on the processor that moved every dense result by one float step gave 0.0003 to
0.124, always with the same winner. In 28 of 240 layer rows the eighth expert leads the ninth by less than
0.005, so a tiny difference swaps an expert.

### Models of experts on 66 prompts

Eleven lengths from 16 to 4,096 words, 49,752 tokens a model, RTX 4090, fast against the FP64 pass. A miss
is another likeliest token.

| Model | Mean KL | Largest KL | Misses of 66 |
| --- | ---: | ---: | ---: |
| qwen3:30b | 0.0032 | 0.012 | 2 |
| gpt-oss:20b | 0.00064 | 0.0069 | 2 |
| Qwen4 | 0.0044 | 0.046 | 0 |

Exact matched every winner on qwen3:30b (largest KL 6 × 10⁻⁸) and Qwen4 (0.0004).

### Qwen2.5

Qwen2.5-Coder-7B Q4_K_M chose the same token at 144 positions in code, prose and other languages with an
FP16 and with a Q8 cache. The 32B and 72B models are under [Cards](#cards).

### Qwen3.5 and Qwen3.8

| Check | Result |
|---|---|
| `qwen3.5:0.8b` against an FP64 pass that takes one token at a time, 22 prompts of up to 4,100 tokens | every winner; KL exact 3 × 10⁻¹⁰, fast 0.0011 to 0.0027 |
| A prompt of 68 tokens whole, as 64 + 4 and as 37 + 31 (`Qwen35LogitsSuite`) | the FP64 pass's three likeliest tokens each time, exact within 0.0002 and fast within 0.15, so no state is lost between passes |
| The prediction layer on a small made-up model, 60 positions (`PredictionLayerSuite`) | the FP64 winners |
| Logits of a pass that checks two or three rows: 3,840 rows of qwen3.8:27b, 240 each of qwen3.5:9b and tev1:4b | those of plain steps, bit for bit |
| Six greedy answers of 400 tokens with and without the layer, three rounds | the same text |

In two later, shorter runs one answer parted from that of the server without the layer. The likely cause, not
shown for that answer, is the way the prompt was read, which depends on the memory that is left
([server reference](server-reference.md#prediction-layer)).

Share of the drafted tokens that qwen3.8:27b kept, greedy, 400 tokens an answer, two tokens ahead:

| Answer | scallama | Reference |
| --- | ---: | ---: |
| Python code | 255 of 286 (89%) | 256 of 284 (90%) |
| A story | 216 of 365 (59%) | 211 of 375 (56%) |
| An explanation | 232 of 333 (70%) | 231 of 334 (69%) |
| German | 237 of 320 (74%) | 241 of 316 (76%) |
| Review of a source file | 238 of 321 (74%) | 239 of 320 (75%) |
| A source file written out again | 266 of 266 | 266 of 266 |

### Qwen3.6 35B

`qwen3.6:35b`, Q4_K_M, SHA-256 `d372de8e…`.

| Check | Result |
|---|---|
| The processor and exact against FP64, 68 tokens whole and in two parts, RTX A4000 (part of the experts on the card) and RTX 4090 (all) | the three likeliest tokens in order, within 0.0002 |
| Fast against exact, 27 texts, RTX A4000 | 25 of 27 winners; mean KL 0.0008, largest 0.0074. The others were near ties of at most 0.15 |
| Six plain texts of up to 40 tokens against a reference implementation | the same on the RTX A4000; three of six on the RTX 4090 |
| Six chat prompts against it | the same, or parted where exact has two tokens within 0.25 |

Its products take 16-bit inputs. With 8 bits 23 of the 27 winners were the same and the mean KL was 0.0053.
At each place where exact and the reference parted, the FP64 pass gave the values of exact.

### Qwen4

The Q4_K_M decoder, SHA-256 `daea797e…`.

| Check | Result |
|---|---|
| Against FP64, 22 prompts, 13,557 tokens, RTX 4090 | every winner, exact and fast; KL exact 2 × 10⁻¹¹, and 0.0002 on the two prompts long enough to skip blocks; fast 0.088 |
| Where the 0.0002 comes from | with the reference's choice of experts it falls to 10⁻⁹; its choice of blocks changes nothing |
| 64 steps after each of 24 prompts, fast against exact | mean KL 0.0033; 14 of 1,536 winners differ |
| 64 steps after each of 30 excerpts of source code | mean KL 0.0102; 66 of 1,920 winners differ |
| The target's logits with a drafted token checked beside it, 5,637 rows | those of plain steps, bit for bit |
| One picture through the projector, 336 rows, against a reference implementation | mean cosine 0.99985; the full model read the ticket right |
| A coding tune whose file has no n-gram table (`--ngram-table`), five prompts | its first token is among the reference's first two (`Qwen4TuneSuite`) |

**16-bit inputs, and routers in FP32.** With 8-bit inputs Qwen4 missed 11 of the 66 prompts above (mean KL 0.033).
Errors of the dense and of the expert products add up, so both take 16 bits now. The router keeps both of its
operands in FP32: in FP16 the scores 1 and 1 + 2⁻¹³ become equal, and the wrong expert wins
(`ExpertRouteSuite`).

**Chat texts are more sensitive than the 66 prompts.** On 120 of them (RTX 4080 SUPER) the mean KL from exact was
0.38, the median 0.18, and 33 first tokens differed. The cause is the choice of experts: with those that
exact chose, fast answers as exact does. The eighth and the ninth expert are often closer than float16
rounding, and later layers carry a swap on.

### Qwen4 files with IQ1, IQ2 and IQ3 experts

ISTA-DASLab's `GSQ-RCO-IQ3_XXS` and Unsloth's `UD-IQ3_XXS`, December 2026.

| Check | Result |
|---|---|
| Up to five tensors of each type, a million weights of each | decode to the bits of the `gguf` Python package |
| First token of eight prompts of 5 to 1,200 tokens against a reference implementation | the same on both files, exact and fast |
| `verify.sh`, RTX 4090, the first file also on an RTX 4080 | passes |
| Two rail tickets with the BF16 projector, RTX 4090 | both towns read right on both files |

KL over the 100 likeliest tokens:

| File, card | Exact against the reference on the card | The reference's processor against its card | Fast against exact |
|---|---|---|---|
| GSQ-RCO-IQ3_XXS, RTX 4080 | 0.0001 to 0.078 | 0.0001 to 0.050 | at most 0.021 |
| UD-IQ3_XXS, RTX 5070 Ti | 0.0005 to 0.03 | 0.0004 to 0.11 | at most 0.007 |

### Granite 3.3 2B

| Check | Result |
|---|---|
| 15 raw prompts and five conversations against [IBM's tokenizer and template](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct/tree/9815bc71876c8c06aa9c5115db290e0a1163d34e) | the same token IDs |
| Against FP64 | every winner; KL processor 2 × 10⁻¹¹, exact 3 × 10⁻¹², fast 0.002 to 0.005 |

### Gemma 2

`gemma2:2b` and `gemma2:9b` (Q4_0), context 8,192, RTX A4000: the prompt tokens are those of a
reference implementation, and the greedy answers are the same up to near ties of at most 0.16, also for a
prompt of 5,748 tokens, past the window of 4,096.

### Gemma 4

| Model, card | Check | Result |
|---|---|---|
| E4B with its assistant, RTX A4000 | four answers with `--exact`, one across the window of 512 | the target's own; six of six proposals kept in each |
| E4B | strict tool calls, one after the other and in parallel | right |
| 31B with its assistant, RTX A6000 | four answers with `--exact`, one across the window of 1,024 | the target's own |
| 26B A4B, RTX 4090 | the processor against a reference implementation, five prompts | the same first token on four; on the fifth the reference's first two are 0.04 apart |
| | exact against the processor; fast against exact | KL at most 0.006; at most 0.054 |
| 26B A4B, RTX A4000, about 1,500 of 3,840 experts on the card | `verify.sh` | passes; KL at most 0.007 |

The experts of the 26B take 16-bit inputs; with 8 bits a short prompt failed (KL 0.36). When experts are split
between card and processor, two answers with one seed can differ at a near tie, because experts move between them.
Gemma 4 31B on a card of 24 GB is [below](#ornith-15-35b-bonsai-25-27b-and-gemma-4-31b).

### LFM2.5

Liquid's `Q4_K_M` files, SHA-256 `4923ec14…` (8B) and `d3334405…` (24B-A2B), RTX 3090, 27 December 2026.

| Check | 8B | 24B-A2B |
|---|---|---|
| The processor and exact against double precision | leading IDs, within 0.0002 | the same |
| Fast against exact, one expert in eight on the card | the same next token at 25 of 27 positions; the others near ties of 0.09 to 0.36 | the same |
| Tool calls: automatic, required, strict, without thinking, after a result, none needed, streamed | 7 of 7 | 7 of 7 |
| JSON after a schema, with room for 3,000 tokens | 6 of 6 | 6 of 6 |
| Experts capped at 1,200 and 3,000 MiB: memory of the card, answers, speed | 4.2 GB, 3 of 3, about 70 tokens/s | 6.5 GB, 3 of 3, about 45 |
| Speed, one request / four together | about 384 / 906 tokens/s | about 261 / 573 |

- 22 conversations match the text of the publisher's templates.
- **`verify.sh` fails its JSON check:** the reasoning uses up the tokens it allows. Its other checks pass.
- A number that the model wants to write with commas (`37,000,000`) ends at the first one, as JSON has none.
- `Lfm2MoePassSuite` holds every position of a small model against a double-precision pass.
  `Lfm2MoeLogitsSuite` checks the next token of a real file: put it at `target/lfm2.5-8b.gguf` or `target/lfm2.5-24b.gguf` and
  write the reference with `tools/reference/logits.py FILE --fixture target/lfm2.5-24b-fp64-short.json IDS`.

### Ministral 3

Ministral 3, Devstral Small 2 and Mistral Small 3.2, RTX 3090, 27 December 2026. `R` is the publisher's Reasoning file
(`Q4_K_M`), `S` the file of the Ollama store.

| Check | 3B | 8B `R` | 14B | Devstral Small 2 | Mistral Small 3.2 `S` |
|---|---|---|---|---|---|
| Exact against double precision | `R`: five digits on 10 and 154 tokens; `S`, on the processor with a short prompt: every printed digit | – | – | – | – |
| First token as in another engine, ten chats | – | 8 | `R`: 10 | 10 | not compared |
| First 48 tokens as there | – | 6 | `R`: 6 | 7 | not compared |
| `verify.sh` | `S`: passes | – | `S`: passes | `S`: passes | passes |
| Eight questions about pictures | `S`: 8 | 8 | `R` and `S`: 8 | `S`: 8, read by hand | 8 |
| Seven cases of tool calls | `S`: 7 | 6 | `R` and `S`: 7 | 7 | 7 |
| 14 questions with thinking | – | 13 | `R`: 14 | – | – |
| Tokens/s, one request / four | 275 / 938 | 134 / 470 | 91 / 273 | 55 / 169 | 55 / 169 |

- Log probabilities of likely tokens differ from the other engine's by up to 0.30, 0.36 and 0.19, with `--exact` by about as much.
  The reason was not traced. Where the first token differs, the best ones are within 0.13 of each other.
- Of Mistral Small 3.2 the text of another file was compared, a `llama` file from Hugging Face (`Q4_K_M`, unsloth; RTX 3090,
  28 December 2026), on ten short texts: the first token agrees on 9, with the best two 0.006 apart on the tenth, and the first
  48 tokens on 7. Log probabilities differ by up to 0.54, with `--exact` by up to 0.36.
- Mistral NeMo 12B (`Q4_K_M`, bartowski, same card and day) is right on the seven cases of tool calls and makes all six calls that
  were demanded. The store's file has no tool calls here.
- After a tool's result 8B `R` once ended in its thought without an answer. On one question it ran out of 2,500 tokens.
- **3B `R` is weak at tools:** of ten questions about the weather it called the tool once, and made up the weather or ran out
  of tokens on the others. With a system text of our own it called it on six of ten.

### Flint 1.1

The Q4_K_M file of 24 GB.

| Check | Result |
|---|---|
| Tokenizer against a reference implementation | 23 texts and the chat prompt ID for ID |
| Exact on an RTX 4090 against the processor | four decimals on short prompts, a few hundredths at 800 tokens |
| Fast against exact | KL at most 0.0006; `verify.sh` passes |
| A small made-up model at 128, 641 and 642 tokens (`FlintCudaSuite`) | fast below 0.1% of the largest logit, exact below 0.00005% |

- **It is unusually sensitive to arithmetic.** The reference's own card and processor runs differ about as much as
  scallama differs from either (KL 0.84 on the short prompt).
- **8-bit inputs are not enough.** With them the fast path put ` stakes` first after `The capital of France is`. Experts on
  the processor must not round to Q8 either: that gave KL 1.76 and another winner. The engine takes 16 bits on
  the card and Float32 on the processor by itself, at no measurable cost in speed (about 165 to 180 tokens/s for one request).

### GPT-OSS

| Check | Result |
|---|---|
| `gpt-oss:20b` on the processor against a reference implementation: four probes, 235 prompt IDs | the same prompts, reasoning, answer and function call; three of the four continuations are the same, the other parts at its fourth token, a near tie of at most 0.07 in both |
| Exact against the processor, RTX A4000 and RTX 4090 | all 53 winners; KL at most 1.3 × 10⁻¹¹ |
| Fast against the processor | 52 of 53, the other a near tie of 0.067; KL at most 0.0092 |
| Exact against FP64, four prompts of 111 to 858 tokens | the same four experts at all 42,288 places; KL at most 2.6 × 10⁻¹⁰ |
| Fast against FP64, the same prompts | all four winners; KL 0.0005 to 0.22 |
| `gpt-oss:120b` on an RTX 4090 with 1,256 of 4,608 experts on the card, four inputs against a reference implementation | every token the same (4, 4, 15 and 32); log probabilities, compared on the processor, within 0.12 |
| The same, card against processor | exact KL below 10⁻¹¹; fast all 53 tokens, KL at most 0.0036; `verify.sh` passes |

`gpt-oss:20b` writes about 190 tokens/s on the RTX 4090 and 73 on the RTX A4000. A card of 16 GB typically gets a context of
65,000 to 87,000 with all experts on it. `gpt-oss:120b` writes 32 to 37 tokens/s in the first answers of a first
load, and 67 to 86 after a restart with what it learned about its experts. To find where a position goes wrong:

```sh
sbt -batch 'Test / runMain scallama.model.MoePrecision gpt-oss:20b tool 29 experts halfkv fast card-pair'
SCALLAMA_TEST_GPT_OSS=gpt-oss:120b sbt -batch 'testOnly scallama.model.GptOssHeaderSuite scallama.cuda.GptOssLogitsSuite'
```

### Seven recent checkpoints

qwen3.8:27b, qwen3.5:4b, qwen3-coder:30b, granite4.2:30b, gemma4:e4b, llama3.1:8b and qwen2.5-coder:7b on an RTX 4090,
each against a reference implementation on the same file, 21 December 2026.

| Check | Result |
|---|---|
| Number of tokens, ten prompts each, five of them chats | the same for all |
| Text at temperature 0 | the same to the end on 3 to 8 of ten. Where they part, the first two tokens are almost always within 0.4. One case is wider: qwen3-coder:30b, 1.38, where the reference asked afresh turns its own order round |
| `verify.sh` | passes for all; qwen2.5-coder:7b has no tool calls to check |
| Tools: a call, an answer from its result, one function of two, no call where none is needed | right on five; llama3.1:8b called a function that was not offered in the last case |

Images, sound and reasoning of these checkpoints were not compared.

### Shorter checks

| Model | Check | Result |
|---|---|---|
| deepseek-r1:1.5b, smollm2:1.7b, granite4.2:3b, granite4.2:8b, gemma3:1b, ornith:9b, lfm3-audio:2b | a continuation and a chat answer of up to 16 tokens against a reference implementation, RTX A4000 | the same text |
| Llama 3.1 8B Instruct Q4_K_M | token IDs and next tokens of two prompts against it; calls in two steps | the same IDs; the same next token on one prompt, on the other the first two change places (0.03 and 0.02 apart); calls right |
| mistral-nemo:12b | short texts and chats against it; `TekkenSuite` | the same |
| SmolVLM-256M and 500M | a red and a blue disc; two fields of two rail tickets, on the processor and the card | right; 4 of 4 |
| Qwen3-Embedding-8B | vectors against a reference implementation; queries in six languages | the same; the right passage each time (cosine 0.69 to 0.84, the next at most 0.59) |
| SmolLM2-135M, LFM2-350M, Qwen2.5-Coder-0.5B | on the processor | they run |
| LFM2-2.6B | tokens, continuations and a chat turn against a reference implementation | the same |

### Text encoders

| Model | Check | Result |
|---|---|---|
| all-minilm, mxbai-embed-large, bge-m3, nomic-embed-text | 12 texts each on the processor against a reference implementation | the same token IDs; cosine at least 0.999999 |
| bge-m3 | 8,192 tokens | 0.99999991 |
| embeddinggemma-2 | up to 1,102 tokens, past its attention radius of 512 | 0.9999 |

On CUDA each vector must reach 0.999 against the reference, and a text alone and in a batch must agree to
0.99999. `EncoderParitySuite`, `EncoderContextSuite` and `GemmaEmbeddingSuite` run these checks;
[testing.md](testing.md#hardware-and-model-files) lists what they need.

### Muse Glimmer 1.5 30B

`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (15.7 GB, Q4_K) on an RTX 4090, 22 to 25 December 2026. The reference is
another implementation with the same file unless said otherwise.

| Check | Result |
|---|---|
| 14 conversations and 73 raw texts in many scripts | the token IDs of the publisher's template. Only results in another order than their calls differ: the server puts them in the order of the calls |
| Next token after ten raw prompts of 4 to 20,342 tokens | the reference's; KL fast 0.0020, exact 0.0015 |
| Five of them with four layers on the processor | the same winners; KL at most 0.0012 |
| Text at temperature 0, twelve prompts of up to 200 tokens | the same to the end on five. Where the others part, the first two tokens are within 0.12 |
| After chats of 157 to 477 tokens through the server | the reference's first tokens, within 0.04 |
| Three numbers hidden in 2,900, 9,200 and 27,200 tokens | all come back; the first twelve tokens are the reference's |
| Chat and tools: every effort, two calls in a turn, an answer from results, six requests at once | right |
| Nine requests with `strict: true` and the same without (`IQ3_XXS`, RTX 4080 SUPER) | all right, one run of each |
| A made-up coding task of two turns over `/v1/messages` and `/v1/responses`, with and without parallel calls | right all four times. No session of Claude Code or Codex itself was run with this model |
| `verify.sh` | passes |
| Ora Computing's file with 2.5 bits per weight, RTX 3090, 29 December 2026: eleven prompts of 155 to 4,324 tokens, 64 tokens each | nine answers are the reference's to the end; the other two part where the first two tokens are within 0.02 |
| The same file and the one with 3.1 bits: tool calls, one run of seven requests each | right |

**Pictures.**

| Check | Result |
|---|---|
| The encoder's 50 layers (Q4_K_M projector, RTX A4000) against the publisher's encoder (Transformers, pull request 52262) | error of a row: median 0.2%, at most 0.5% for a picture of 20 rows; median 0.7% for one of 391 rows, 26 of them over 5%, the worst 59% |
| The publisher's encoder against itself with noise of 0.03% after its first layer | median 0.5%, 16 rows over 5%, the worst 48% |
| The first eight layers on the processor | within 0.01% |
| The whole model on an RTX PRO 4000 (24 GB): a photo, a receipt, shapes, two pictures in one question, numbers on a page of 2600 by 1800 | all right, as from the reference; one run of each |
| Memory of the card with the default context of 134,400 for each of four requests | 19,350 MiB; 20,314 with 4,096 positions a picture |

A projector file orders the rows of queries and keys in neighbouring pairs, other than the published weights. A
check with the file's rows in the publisher's code has to undo that. Until 24 December long prompts were read without
the normalization of this family's embeddings ([release notes](release-notes.md)). The checks of long prompts above are from after that.

### Inkling 2 Mini

`inkling-2-mini:latest` from the Ollama store (17.6 GB; experts IQ4_NL, those of the last layer and the other matrices
Q8_0) on an RTX PRO 4000 (24 GB) against a reference implementation on the same file and card, 26 December 2026.

| Check | Result |
|---|---|
| Every visit and the logits of a small model of the family on the card (`LoopPassCudaSuite`) | exact within 2e-6; fast within 2.3e-3 on a copy of the model whose choices of experts are clear, as a near tie there can go the other way |
| 37 conversations against the template in the file | character for character |
| Ten prompts of 22 to 3,682 tokens | the same number of tokens |
| Ten answers of 80 tokens at temperature 0 | the same text on six; log probabilities within 0.04 to 0.19. Where the others part, the first two tokens are within 0.24 in both engines |
| Three numbers hidden in 771, 3,682, 19,118 and 20,310 tokens | all come back, also with four requests at once |
| Half of the experts on the card (13.8 GB in use) | six questions and the numbers in 771 tokens right |
| `verify.sh` | passes; KL 0.0003, 0.0012 and 0.0001 |
| The same on an RTX A4000 (16 GB), 2,369 of 3,072 experts on the card | passes; KL at most 0.0008. The hidden numbers and pictures were not tried there |
| Chat: every effort, a system text, earlier turns, JSON | right. With reasoning off the model still writes a short thought, as on the reference |
| Tools: by choice, required, named, none, two in a turn, one with `parallel_tool_calls: false`, after a result, whole and streamed | right |
| The image encoder against the publisher's in double precision, six pictures of 2 to 759 rows | median difference 0.09 to 0.22% on the card, the worst row 1.7% |
| Eleven questions about drawn pictures: a sign, counting, colours, a chart, small print, two pictures, earlier pictures, a tool's picture | all right, and they say what the reference's answers say |

One answer of 36 tokens is the same with `--exact`; its first 28 tokens also on the processor, where the run was ended. No
picture was read on the processor. `generate --image` was tried once.

### Nemotron 3.5 Lightning

`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf` (18.9 GB) from
[ggml-org](https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF) on an RTX 3090 (24 GB), 27 December 2026.
The card holds the whole model with a context of 262,144 tokens.

| Check | Result |
|---|---|
| A small float32 model with all block kinds against a recorded trace, on the processor and the card | the same at every block, whole, in parts and with several conversations |
| Six chats of 48 tokens against a reference implementation in full precision | exact: all 288 tokens, within 0.15 nats, five of the six within 0.003; fast: 247 of 288 places before the first difference, two answers part at 0.1 and 0.4 |
| The same prompt again from the cache, exact, 500 tokens | the same tokens and log probabilities |
| 18 conversations with tools, results and thoughts | as the template in the file writes them |
| Seven cases of tool calls | all right |
| `verify.sh` | passes; KL at most 0.002 |
| A word hidden in 17,756 tokens | comes back; read in 4.2 s |
| Speed, context 16,384 | 173 tokens/s for one request, 408 for four, a prompt of 1,033 tokens at 4,500 |

### NemoChonk Nano Preview (mistral-5-nano)

`NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (53.4 GB) and its projector (1.8 GB) from
[ggml-org](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) on an RTX 3090 (24 GB, 251 GB of
RAM), 27 December 2026. The card holds a part of the experts.

| Check | Result |
|---|---|
| Twelve tokens through all 40 layers: the processor, exact, and a reference implementation with float32 products | about 1e-6 in every layer; the same twelve tokens |
| `verify.sh` | passes; KL at most 0.005. A repeated answer that differs does not count as a failure there where experts are split between card and host |
| A word hidden in 13,257 tokens | comes back, also with `--exact` |
| Two drawn tickets: each alone, both in either order, side by side on 3,080 by 3,080 pixels, two such pictures | right. The last answer ran into its token limit; the part it wrote is right |
| Speed, context 16,384 | 60.6 to 62.6 tokens/s for one request, 122 to 124 for four, prompts at 311 to 322 |
| `mistral-5-nano:latest` from the Ollama store (53.0 GB, `Q4_K_M` with MXFP4 experts), not compared layer by layer | `verify.sh` passes (KL at most 0.002); the hidden word comes back; a ticket is read right; 67 tokens/s for one request, 132 to 134 for four, prompts at 293 to 316 |

The reference's own processor products round their inputs to 8 or 16 bits, which moves more than the difference above.

### Ornith 1.5 35B, Bonsai 2.5 27B and Gemma 4 31B

RTX 3090 (24 GB), 27 December 2026.

| Check | ornith-1.5:35b (`Q4_K_M`, 21.7 GB) | bonsai-2.5:27b (`Ternary-Bonsai-2.5-27B-Q2_0.gguf`) | gemma4:31b (`Q4_K_M`, 18.7 GB) |
|---|---|---|---|
| `verify.sh` | passes; KL at most 0.005 | passes | the part against `--exact` could not run; the others pass |
| Three hidden numbers | right in 722 and 3,505 tokens | – | right in 714 and 3,476 tokens |
| The word on a drawn ticket | right | – | right |
| Sixteen prompts of different lengths, twice | all answered (0.3.1 answered 7) | – | – |
| First choice against a reference implementation | – | the same | – |

`--exact` for gemma4:31b needs 2.0 GB for the first conversation, and 1.2 GB were free beside the weights. With
its assistant it was compared with itself on a [48 GB card](#gemma-4).
