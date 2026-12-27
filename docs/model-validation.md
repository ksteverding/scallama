# Model validation

How scallama's outputs are checked, and what each model family showed. Which models
work, in short, is in [models.md](models.md); which cards ran them is in [tested.md](tested.md).
The suites and tools named here are in the source tree, under `src/test` and `tools`.

## How outputs are checked

**Against a reference implementation.** The same GGUF file runs in scallama and in an
independent implementation. The check compares prompt token IDs first (tokenizer and chat
template), then next-token log probabilities, then greedy text. `tools/model_survey.py`
does a short version of this for every model in a local store.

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
| Qwen3 0.6B (five files below) | `785 6722 315 9625 374` | 279, 7407 or 12095 by file | see [below](#qwen3-06b-at-two-three-and-five-bits) |
| DeepSeek R1 0528 8B | `785 6722 315 9625 374` | 264 | −1.105602158 |
| DeepSeek R1 0528 8B | 1,189 IDs in `DeepSeekLogitsSuite` | 24 | −0.035288322 |
| Qwen3.5 0.8B | 68 IDs in `Qwen35LogitsSuite` | 1654 | −1.195093324 |
| Qwen3.6 35B A3B | the same 68 IDs | 13159 | −2.103296658 |
| Qwen3 30B A3B | 29 IDs in `Qwen3MoeLogitsSuite` | 24081 | −0.004839297 |
| GPT-OSS 20B | 111 IDs in `GptOssLogitsSuite` | 48724 | −0.288515438 |

The reference's CPU and `--device cuda` runs agree to within 4.4 × 10⁻⁸ over all entries.

**Exact and fast paths.** `--exact` computes in FP32 with an FP32 cache; on the card it matches
the processor to about 10⁻¹¹ nats KL on every family checked. The fast path rounds inputs of
products to 8 or 16 bits, keeps the cache in FP16 or Q8 and picks kernels by timing trials, so
it is checked against a bound instead of for equality.

**The bound for fast predictions.** At every position the KL divergence from the reference
over the whole vocabulary, in nats, is at most **0.10** for a dense model and **0.25** for a
model of experts. The top token must agree unless the fast winner has at least half the
reference winner's probability (a gap of at most ln 2 = 0.693 nats, reported as a near tie).
Most card suites use the processor as reference; the Gemma 4 and Qwen4 suites and
`tools/measure/verify.sh` use exact CUDA on the same card. Both read the shared bounds in
`tools/measure/fixtures/verify-logprobs.json`.
`verify.sh MODEL` also checks known answers, a JSON schema, a tool call, two equal greedy
runs and four requests together.

Models of experts get the wider bound because a router picks its top experts by score: when
two scores nearly tie, an 8-bit rounding can swap one expert and the change grows through later
layers. 0.25 is about twice the largest such drift measured ([Qwen3-MoE](#qwen3-moe-fast-predictions)).
`SCALLAMA_TEST_STRICT_KL=1` holds a suite to the dense bound.

Gemma 4 12B is checked with each release prompt as one user turn in its chat template, not as
raw text: as raw text its prediction moves between arithmetic routes by more than the bound on
every card tried (the medium prompt's top two are 0.047 nats apart), so a raw check measured the
prompt, not the route. As chat turns, 18 of 20 longer prompts gave the same greedy answer as exact
CUDA on an RTX A4000 (the other two part at a tie) and 20 of 20 on an RTX 2080 Ti. The fixture's
`templated` list names the model.

**Before blaming the engine.** Look at the reference's own top-two gap. On several models the
reference's card and processor runs differ from each other as much as scallama differs from either
(see [Gemma 4 26B](#gemma-4-26b-a4b) and [Flint 1.1](#flint-11-on-the-processor)); a different first
token at such a near tie is not a fault.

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

A common fixture, Qwen3 0.6B Q4_K_M with `--exact`, must reproduce the top ten token IDs and log
probabilities of the RTX A4000 for `The capital of France is` at the four decimals the CLI prints.
Every card in the tables matched. Throughput figures here are short runs; sustained speed is in
[tested.md](tested.md).

### Consumer and Quadro GPU comparison

Each card served two 314-token prompts with 96 output tokens per client, in both FP16 and Q8 KV.

| GPU | VRAM (MiB) | Compute capability | Exact scores | Two slots busy, FP16 / Q8 |
|---|---:|---|---:|---:|
| GeForce GTX 1080 Ti | 11,264 | 6.1 | 10/10 | yes / yes |
| Quadro P4000 | 8,192 | 6.1 | 10/10 | yes / yes |
| Quadro RTX 5000 | 16,384 | 7.5 | 10/10 | yes / yes |
| GeForce RTX 3060 | 12,288 | 8.6 | 10/10 | yes / yes |
| GeForce RTX 3070 | 8,192 | 8.6 | 10/10 | yes / yes |
| GeForce RTX 3080 | 10,240 | 8.6 | 10/10 | yes / yes |

The 3 GB GTX 1060 also matched and served Qwen3 0.6B with four paged slots. The RTX 3060 served
Qwen2.5-Coder-7B with two 8,192-position slots in both cache formats.

### Legacy Quadro, Tesla and TITAN sample

Four 1,024-position slots, 64 greedy tokens per client, one four-client wave including prompt
reading. All four used NVRTC 12.8 and passed the signed-dot and paged-attention tests.

| GPU | VRAM (MiB) | SM | Aggregate output tokens/s, FP16 / Q8 KV |
|---|---:|---:|---:|
| GeForce GTX 1650 | 4,096 | 7.5 | 129 / 97 |
| Quadro P2000 | 5,120 | 6.1 | 146 / 124 |
| Tesla P100-PCIE-16GB | 16,384 | 6.0 | 391 / 222 |
| NVIDIA TITAN V | 12,288 | 7.0 | 495 / 403 |

An early build failed to compile on the P100 because NVRTC 12.8 rejects `__dp4a` on SM 6.0; the
current build compiles there and matches. On the 4 GB GTX 1650, Qwen3 0.6B, LFM2-350M and LFM2-2.6B each served two
simultaneous requests within 2.5 GB, and at 16,384 positions per slot Q8 KV admitted two slots where
FP16 admitted one.

### Q8 KV on NVIDIA DGX Spark

On a DGX Spark (GB10, SM 12.1, aarch64, CUDA 13.0) both FP16 and Q8 KV ran Qwen3 0.6B and
Qwen2.5-32B-Instruct Q4_K_M. On the 32B the two cache formats agreed on 95 of 96 held-out top tokens.
An ASUS GX10 (the same chip) also served Qwen2.5-72B, with schema-valid JSON and correct retrieval
from two simultaneous prompts.

### Large dense models on one card

- **Qwen2.5-72B-Instruct** (publisher's 12 Q4_K_M shards merged to one 44 GB file) on a 64 GB CMP 170HX:
  ready in 10 s, about 23 tokens/s generating, and correct codes from two simultaneous 4,260-token
  prompts. Store builds of the same model can need more device memory than their file size, because
  Q5_0 and Q5_1 tensors are converted to wider formats on the card.
- **Qwen3 32B** Q4_K_M on a 48 GB RTX A6000 (below).

### Dense Qwen3 32B on a 48 GB RTX A6000

Exact CUDA scored Paris first. Two clients generated 96 tokens each in FP16 and in Q8 KV, and two
concurrent 3,792-token questions retrieved their codes in both formats. At 24,576 positions per slot,
sharing pages of a common 337-token prefix cut persistent KV from 12 GiB to 112 MiB and halved the
pair's wall time.

## Model families

### Qwen3

`qwen3:0.6b` is the common fixture of the suites and the card tables above. `qwen3:14b` passed a
tool call in `verify.sh`.

### Qwen3 0.6B at two, three and five bits

Five [Unsloth files](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/tree/50968a4468ef4233ed78cd7c3de230dd1d61a56b)
(Q2_K, Q3_K_S, Q3_K_M, Q5_K_S, Q5_K_M), 15 prompts each, 5 to 1,727 tokens, against the FP64 pass of
**each file** on an RTX 4090. Exact and fast CUDA kept the FP64 winner in all 75 cases. Largest KL:
exact below 10⁻¹¹, fast 0.0048 to 0.0116. The weights themselves move the prediction: for
`The capital of France is` Q2_K and Q3_K_S put token 279 first, Q3_K_M token 7407, the Q5 files
` Paris` (12095). `LowBitKSuite` checks decoded blocks against ggml bit for bit.

### DeepSeek R1 8B and its stretched positions

`deepseek-r1:8b` (R1 0528, a Qwen3 of 8B, Q4_K_M, file `e6a7edc1a4d7`) was trained on 32,768 positions and
stretched to 131,072 by YaRN with a factor of 4. On an RTX A4000 exact CUDA gives the FP64 log probabilities
to four decimals after 5 tokens and after 1,189 (`DeepSeekLogitsSuite`).

Two prompts beyond the original context, fast CUDA with FP16 keys and values, against a reference
implementation on the same file and card (its cache in fewer bits):

| Prompt | Tokens, both | Most likely next token | scallama | Reference |
|---|---:|---|---:|---:|
| 2,800 numbered facts, then a question | 37,794 | a space | −0.062 | −0.075 |
| Pages of technical text | 39,244 | `](` | −0.565 | −0.645 |

**The scale of attention.** YaRN also multiplies queries and keys, here by 1 + 0.1 ln 4 = 1.1386, and the
engine does as the file says. The publisher's `config.json` names one more number, `attn_factor` 0.8782,
which makes the product exactly 1. The GGUF file does not carry it. A file that carries it as `rope.scaling.attn_factor` gets it applied.

In one trial the missing number cost recall in a long text: 24 questions about the numbered facts, fast CUDA on
an RTX A4000, with the scale of the file and with the publisher's, set by hand for this trial. Whole answers right / first
digits right, of 24:

| Facts | Scale of the file, 1.1386 | Publisher's scale, 1 |
|---:|---:|---:|
| 700 | 18 / 20 | 20 / 20 |
| 2,800 | 2 / 5 | 7 / 13 |

### Qwen3-MoE fast predictions

`qwen3:30b` against the FP64 pass (22 prompts, 5 to 4,100 tokens): exact CUDA agreed on every winner
with KL at most 10⁻⁹. The pass uses rotary base 10,000,000 from the
[publisher configuration](https://huggingface.co/Qwen/Qwen3-30B-A3B-Thinking-2507/blob/main/config.json);
with 1,000,000 the second token's log probability moves by 0.37. `Qwen3MoeLogitsSuite` checks a
multilingual prompt's top three on the processor and exact CUDA.

Fast CUDA kept all 53 processor winners on the RTX 4090 and the RTX A4000. One position on the 4090,
the first prediction after `The capital of France is`, reached KL 0.118: over the dense bound of
0.10, within the experts' bound of 0.25, and with the same top token (lead 1.2 nats).

### Forced choices on the RTX 4090

Forcing each kernel choice in turn showed that no kernel is the inaccurate one. The KL at that position
ranged from 0.0004 to 0.118 depending only on the order float32 terms are added; the same forced choice
gives the same figure on the A4000 and the 4090. On the processor, 1,000 runs that moved every dense
result by one float step kept the winner every time, with KL from 0.0003 to 0.124. The cause is the
router: in 28 of 240 layer rows the eighth expert leads the ninth by less than 0.005, so tiny
differences swap an expert. This is why models of experts have the 0.25 bound.

```sh
SCALLAMA_TEST_PLAN=1 sbt -batch 'Test / runMain scallama.model.MoePrecision qwen3:30b capital 1 card-pair'
SCALLAMA_TEST_ROUTES=1 sbt -batch 'Test / runMain scallama.model.MoePrecision qwen3:30b capital 1 fast jitter-1 fast-jitter-1 fast-jitter-2'
```

### Qwen3-Coder native tool calls on the RTX A6000

Qwen3-Coder-30B-A3B-Instruct Q4_K_M chose the right function out of two, answered from the tool
results, streamed and buffered calls with strict schemas, recovered from a stream closed mid-argument
and reported `length` at a token limit. It also completed strict two-step calls with experts staged
from the host on a 16 GB RTX A4000 and fully resident on a 24 GB RTX 3090 Ti.
The native-format tests are in `Qwen3CoderSuite`.

### Qwen2.5

Qwen2.5-Coder-7B Q4_K_M kept the same top token on 144 teacher-forced predictions across code, prose
and multilingual text with FP16 and Q8 KV. For the 72B and 32B runs see [Cards](#cards).

### Qwen3.5 recurrent state across a prompt boundary

`qwen3.5:0.8b` against an FP64 pass that steps the gated delta recurrence one token at a time
(22 prompts, 13,557 tokens, up to 4,100). Every path kept the winner. On an RTX 4090 the largest KL
was 3 × 10⁻¹⁰ exact and 0.0011 to 0.0027 for the fast product and cache choices. `Qwen35LogitsSuite`
evaluates a 68-token prompt whole, as 64 + 4 and as 37 + 31, so a lost scan state at a prompt boundary
fails it.

### Qwen3.6 35B: Qwen3.5's layers with experts

`qwen3.6:35b` (Q4_K_M, SHA-256 `d372de8e…`) against the FP64 pass on the 68 tokens above, whole, as
64 + 4 and as 37 + 31: the processor and exact CUDA, on an RTX A4000 (5,708 to 5,778 of 10,240 experts
on the card) and on an RTX 4090 (all on the card), gave the three leading tokens in order, each log
probability within 0.0002 (`Qwen35LogitsSuite`). `Qwen35MoeSuite` holds the family to the FP64 pass on a made-up small model,
and the card to the processor with every expert on the card and with a partial pool.

Fast CUDA on the same card against exact, 24 benchmark texts of 16, 64 and 256 words and the three
release prompts:

| Inputs of the products | Same first token of 27 | Mean KL | Worst KL |
| --- | ---: | ---: | ---: |
| 8 bits | 23 | 0.0053 | 0.037 |
| 16 bits (used) | 25 | 0.0008 | 0.0074 |

The other first tokens were near ties of at most 0.15 nats. In two alternating rounds of `bench`
the 16-bit inputs cost 1 to 3% of the speed of one request there and 2 to 10% with four; on the RTX
4090 they cost nothing. `Qwen35MoeLogitsSuite` keeps a short form of this check (RTX 4090: 6 of 6
first tokens, mean KL 0.0009, worst 0.0042).

Twelve prompts of up to 40 greedy tokens were compared with a reference implementation on both cards,
fast and exact. Of six plain continuations, for which only the text was compared, all were the same on
the RTX A4000 and three on the RTX 4090. The six chat prompts had the same number of tokens. Their
answers were the same or parted where exact mode has two tokens within 0.25 nats; before that the log
probability of a chosen token differed by at most 0.21, on average by 0.014 or less. At each place
where exact mode and the reference parted, the FP64 pass on the same tokens gave the values of exact
mode:

| Prompt, tokens read | Reference implementation | Exact mode | FP64 |
| --- | --- | --- | --- |
| German question, 51 (RTX A4000) | −0.8002 / −0.8488 | −0.9555 / −0.7146 | −0.9555 / −0.7146 |
| Python function, 57 (RTX A4000) | −0.4903 / −0.9479 | −0.8082 / −0.5900 | −0.8082 / −0.5900 |
| Python function, 57 (RTX 4090) | −0.6385 / −0.7510 | −0.8082 / −0.5900 | −0.8082 / −0.5900 |
| Blue sky, 36 (RTX 4090) | −0.6392 / −1.3627 | −0.9028 / −0.8745 | −0.9028 / −0.8745 |

Each cell gives the log probability of the token the reference chose and of the token exact mode chose.

### Qwen4 sparse attention and expert decisions

The Q4_K_M decoder (SHA-256 `daea797e…`) against the FP64 pass, 22 prompts and 13,557 tokens on an
RTX 4090. Both CUDA modes kept the FP64 winner every time. Largest KL: exact 2 × 10⁻¹¹ up to 1,718
tokens and 0.0002 on the two prompts long enough to skip attention blocks; fast 0.088. On those two
long prompts, supplying the reference's expert choices brought exact KL to 10⁻⁹; supplying its
attention blocks changed nothing. The router, not the block indexer, is the source.
`Qwen4PassSuite` checks the short prompt's scores on the processor and exact CUDA, resuming after
four tokens.

### Qwen4 pictures

One picture of a ticket went through the published projector here and in a reference
implementation: the 336 output rows have a mean cosine of 0.99985. The decoder's handling of picture
rows is checked on the small test file: `Qwen4PassSuite` compares its logits with the reference's
after 33, 59 and 209 rows. The full model read the ticket correctly; its log probabilities on such
prompts settle nothing, since the reference's own processor and card runs differ there by up to 3.5.

### Qwen4 prediction and target verification

The prediction head is checked against the FP64 pass (`--prediction` in `logits.py`); `Qwen4PassSuite`
and `Qwen4PredictionSuite` check its winners. Separately, the target's logits with verification
(both rows kept, the second always rejected, or alternating) were equal bit for bit to ordinary
one-token logits on 5,637 rows up to 4,000 tokens, including across the first block selection. Only
the target chooses the output; a poor proposal only wastes a pass.

### Prediction layer of Qwen3.5 files

`logits.py --prediction` also reads the layer of a `qwen35` file. On a small made-up model its FP64
winners at 60 positions are the engine's (`PredictionLayerSuite`), and the card's logits, one and two
tokens ahead, are the processor's to 10⁻⁴ with `--exact`. The target's logits in a pass that checks two
or three rows were those of plain steps bit for bit: 3,840 rows of qwen3.8:27b on an RTX 4090, with and
without a rejected row, and 240 rows each of qwen3.5:9b and tev1:4b on an RTX A4000. Six greedy answers
of 400 tokens (code, prose, German, two over a source file) were the same text with the layer and without,
in each of three rounds. In two later, shorter runs the code answer of the first server started with the
layer parted from that of the server without it. The likely cause, not shown for that answer, is the way
the prompt was read, which depends on the memory that is left ([server.md](server.md#prediction-layer)).

How often qwen3.8:27b keeps what the layer drafts, over twelve answers of 300 tokens: 87% of the first
tokens and, where the first was right, 77% of the second at temperature 0; 85 and 76% sampled at
temperature 1. If the layer reads nothing of the prompt it is 84 and 70%, so it follows the prompt.

Against a reference implementation that drafts two tokens with the same file, greedy, 400 tokens an
answer, the share of all drafted tokens that were kept:

| Answer | scallama | Reference |
| --- | ---: | ---: |
| Python code | 255 of 286 (89%) | 256 of 284 (90%) |
| A story | 216 of 365 (59%) | 211 of 375 (56%) |
| An explanation | 232 of 333 (70%) | 231 of 334 (69%) |
| German | 237 of 320 (74%) | 241 of 316 (76%) |
| Review of a source file | 238 of 321 (74%) | 239 of 320 (75%) |
| A source file written out again | 266 of 266 | 266 of 266 |

### Expert products on benchmark prompts

The standard set for models of experts: 66 prompts (seeds 3 to 8 at eleven lengths from 16 to 4,096
words, 49,752 tokens per model) on an RTX 4090, compared with the FP64 pass over the full vocabulary.
A miss is a different top token.

| Model, fast CUDA | Mean KL | Worst KL | Misses of 66 |
| --- | ---: | ---: | ---: |
| qwen3:30b | 0.0032 | 0.012 | 2 |
| gpt-oss:20b | 0.00064 | 0.0069 | 2 |
| Qwen4 (current: 16-bit inputs through 96 rows) | 0.0044 | 0.046 | 0 |

Exact CUDA matched every winner on both qwen3:30b (worst KL 6 × 10⁻⁸) and Qwen4 (worst 0.0004).

### Working precision on Qwen4

Qwen4 with 8-bit inputs everywhere missed 8 of 66 (worst KL 0.69). Exact dense products alone, or
exact expert products alone, recovered only one or two; both together left 2 misses. Errors in the
dense and expert products add up, so the fix had to cover both: see [wider inputs](#wider-inputs-for-qwen4).

### Preserving FP32 router scores

A router can change its choice before any expert computes. Converting the router product to FP16
made two scores 1 and 1 + 2⁻¹³ equal, and the wrong expert won (`ExpertRouteSuite`). The router now
keeps both operands in FP32. On the 66 prompts this lowered mean KL on Qwen4 (0.042 to 0.033) and
qwen3:30b (0.0039 to 0.0032); upstream rounding can still change a decision.

### Wider inputs for Qwen4

16-bit inputs to the stream mixer, dense and routed products, with wide integer products for dense
batches up to 96 rows, took Qwen4 from 11 misses of 66 (mean KL 0.033) to none (0.0044). The 96-row
limit keeps the gain on short prompts without slowing time to first token around 245 inputs.
`Qwen4LogitsSuite` checks short prompts and the release prompts; its worst KL fell from 0.57 to 0.010.

### After the first token

Teacher-forced for 64 steps from exact CUDA, on 24 prompts and 30 excerpts of this project's sources:

| Inputs | Steps | Mean KL, 8-bit → 16-bit | Different winners |
| --- | ---: | ---: | ---: |
| 24 prompts | 1,536 | 0.0163 → 0.0033 | 58 → 14 |
| 30 excerpts | 1,920 | 0.0200 → 0.0102 | 108 → 66 |

A first-token check alone would miss these later errors.

### Two new misses at later positions

Two of the misses the 16-bit change introduced exceed the ln 2 near-tie limit (gaps 1.14 and 0.82
nats in FP64). Masking every expert outside the FP64 set, with fast scores and arithmetic otherwise,
brought both reference winners back. So the cause is expert selection after earlier rounding, not a
faulty product. The token IDs are kept in git history for replay with `logits.py`.

### Chat texts are far more sensitive than the benchmark prompts

The standard prompts say how far the fast products are from exact, not how far any answer is. On 120
chat texts (RTX 4080 SUPER, one plan of the expert products) the mean KL from exact was 0.38, the
median 0.18, and 33 first tokens differed; the 66 standard prompts gave 0.0078 on the same card. The
cause is the one above: given the experts that exact chose, the fast products answer as exact does
(KL 0.0000 on 11 prompts). The eighth and the ninth expert are often closer than float16 rounding, one
swapped expert changes a row's mix by 10 to 50%, and later layers carry it on: 28 to 31% of all
choices differed in one prompt of 229 tokens. Noise of that size in the exact pass scatters its answers in the same
way; noise a tenth as large changes almost nothing. No plan of the expert products was better than
the others over the texts, and versions 0.2.1 and 0.3.0 are equally far from exact.

So a test on Qwen4 asks for what the model prefers clearly. At `reasoning_effort: low` with a named
tool it hardly prefers reasoning over the call; at its default effort the lead is large in every run.

### A tuned Qwen4 with its n-gram table beside it

A Q4_K_M coding tune of Qwen4 35B-A3B whose file omits the n-gram table, run with the publisher's
Q8_0 table (`--ngram-table`) on an RTX 4090. The reference implementation's own card and processor runs
differ by up to 0.38 between its two most likely tokens, so `Qwen4TuneSuite` checks what that
supports: exact CUDA within 0.5 of the reference's top two (largest 0.34), scallama's top token among
the reference's top two on all five prompts, and fast CUDA within the experts' bound of exact. A file
without its table is refused with a message that names the option.

### Qwen4 files with IQ1, IQ2 and IQ3 experts

Two published files of Qwen4 35B-A3B, December 2026: ISTA-DASLab's `GSQ-RCO-IQ3_XXS` (experts in IQ1_M,
IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S) and Unsloth's `UD-IQ3_XXS` (experts in IQ3_XXS, IQ3_S, IQ4_XS
and Q4_K).

- **Blocks.** Up to five tensors of each type in each file, a million weights from the middle of each,
  decode to the same bits as with the `gguf` Python package.
- **First token.** Eight prompts of 5 to 1,200 tokens, the same token IDs in a reference implementation:
  the likeliest token is the same for all eight, on both files, with `--exact` and without. Divergence
  over the 100 likeliest tokens, in nats, smallest to largest of the eight:

  | File, card | `--exact` against the reference on the card | The reference's processor against its card | Fast against `--exact` |
  |---|---|---|---|
  | GSQ-RCO-IQ3_XXS, RTX 4080 | 0.0001 to 0.078 | 0.0001 to 0.050 | at most 0.021 |
  | UD-IQ3_XXS, RTX 5070 Ti | 0.0005 to 0.03 | 0.0004 to 0.11 | at most 0.007 |

- **Answers.** `tools/measure/verify.sh` passes on both files (RTX 4090; the first also on an RTX 4080): repeats,
  known answers, a JSON schema, a tool call and four requests together.
- **Pictures.** With the projector in BF16 both files read the towns of two rail tickets, "from" and "to", right
  (RTX 4090).

### Q4_K and Q6_K packed rows

Packed loads and integer arithmetic in the row kernels were checked against the previous build on the
66 prompts with the same plan forced: all 53,746,176 log probabilities of qwen3:0.6b, qwen3:30b, Qwen4
and gemma4:12b were identical to the bit.

### Granite3.3 2B Instruct

`granite3.3:2b`: 15 raw prompts and five conversations (system, empty and dated default system turns,
four languages) gave the same token IDs as [IBM's tokenizer and template](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct/tree/9815bc71876c8c06aa9c5115db290e0a1163d34e).
Against the FP64 pass every winner matched. Largest KL: processor 2 × 10⁻¹¹, exact CUDA 3 × 10⁻¹²,
fast CUDA 0.002 to 0.005. Granite scales embeddings, attention, residuals and logits by fixed factors;
the FP64 pass applies them independently.

### Gemma 2

`gemma2:2b` and `gemma2:9b` (Q4_0) at context 8,192 on an RTX A4000: prompt tokens and greedy answers
matched a reference implementation, including a 5,748-token prompt past the 4,096-token window. One
request generated 105 tokens/s (2b) and 33 tokens/s (9b) on the A4000, and 183 tokens/s (2b) on an
RTX 4090. The header test is in `Gemma2RulesSuite`.

### Gemma 4 E4B with its native assistant

E4B Q4_K_M with its Q8_0 assistant on an RTX A4000: four exact-mode checks gave the target's own
output, and each accepted six of six proposals, including a prompt that crossed the 512-position window.
E4B also completed dependent and parallel strict tool calls.

### Gemma 4 31B with its native assistant

31B Q4_K_M with its Q8_0 assistant on a 48 GB RTX A6000, context 2,048: all four exact checks matched
the target on output, counts and finish, including one that crossed the 1,024-token window and one
after the two arms had stored different histories.

### Gemma 4 26B A4B

`gemma4:26b` puts a mixture of experts beside each layer's dense block. Its expert gate and up are one
tensor, each down matrix has its own factor, and the down matrices are Q5_1; the card holds them as
Q8_0 with the factor folded in (or requantized when the product leaves the FP16 range).

On an RTX 4090 the processor path matched the reference's first token on four of five prompts; on the
fifth the reference's own top two are 0.04 apart, and its card and processor runs differ by KL 4.8.
scallama's processor and exact card agree within KL 0.006 on all five. A 31-token greedy answer matched
the reference word for word. With 16-bit expert inputs fast CUDA stays within KL 0.054 of exact
(`Gemma4LogitsSuite`). One request generates about 133 tokens/s on the 4090.

On a 16 GB RTX A4000 about 1,500 of 3,840 experts stay on the card and the rest run from the host.
`verify.sh gemma4:26b` passes all six checks there (fast against exact: KL at most 0.007), at about
50 tokens/s for one request and 80 for four. With 8-bit expert inputs the short prompt failed (KL 0.36),
which is why the experts take 16-bit inputs.

### Prompt reading with a split pool

On the A4000 with experts split, prompt reading fell from about 690 to 370 tokens/s when expert
assembly became a single-threaded tiled rewrite. Assembling in parallel raised it to about 914.

### Growing the KV cache to the trained context

A 258,001-token prompt on the 16 GB A4000 grew the cache from 4,096 to all 262,144 positions without
asking the driver for memory beyond the reservation.

### Greedy repeats with a split pool

Two seeded greedy replies can differ on the A4000 when experts are split. In the traced case two
tokens nearly tied (gap 0.001 nats) and eight expert uses had moved between card and processor.
With placement frozen, all eight replies matched. This is a near tie meeting placement changes, not a
wrong kernel.

### LFM2.5

`Lfm2MoePassSuite` checks the logits at every position of a small model against a scalar
double-precision pass. The two share the GGUF reader and the decoding of quantized blocks.
The suite also checks that softmax, omitting the selection bias, adding it to the shares
and skipping normalization each exceed the same error limit.

For a real file, place the GGUF at `target/lfm2.5-8b.gguf` or `target/lfm2.5-24b.gguf`.
Supply the exact IDs, including any start token, to `tools/reference/logits.py`. For example,
this checks a short sequence of raw IDs on the 24B file.

```sh
python3 tools/reference/logits.py target/lfm2.5-24b.gguf --fixture target/lfm2.5-24b-fp64-short.json --layers target/24b.trace 1 4 2 7 3 5 0 9
```

`Lfm2MoeLogitsSuite` reads the matching `-fp64*.json` files. Each must have the GGUF's
SHA-256 digest. The mapped processor and exact CUDA must agree on all three leading IDs
in order and on their log probabilities within 0.0002. The recorded 8B Q4_K_M prefixes
of 6 and 66 IDs apply to one digest only. Use `LayerCompare capture cpu-layers` on the same
IDs to locate the first layer that differs from the optional trace.

**Real files, RTX 3090, 27 December 2026** (Liquid's `Q4_K_M` files, SHA-256 `4923ec14…` for the 8B and
`d3334405…` for the 24B-A2B): the processor and exact CUDA agree with the double-precision reference on the
leading IDs and within 0.0002 on their log probabilities. With experts in the host's memory
(one in eight on the card) the fast path chooses the token of the exact one at 25 of 27 positions in both sizes;
the others are near ties (gaps of 0.09 to 0.36 nats). **Tool calls:** seven of seven cases in each
size: automatic, required, strict, with thinking off, after a result, a question that needs none, streamed.
**JSON after a schema:** six of six answers in each size with room for 3,000 tokens. A number that the model wants
to write with commas (`37,000,000`) ends at the first one, as JSON has none.
**Little card memory:** with experts capped at 1,200 MiB (8B) and 3,000 MiB (24B-A2B) the engine takes 4.2 and 6.5 GB of the card
and answers three of three questions correctly in each size, at about 70 and 45 tokens/s.
**Speed:** about 384 (8B) and 261 (24B-A2B) tokens/s for one request, 906 and 573 for four together.
**`verify.sh`** fails its JSON check: the reasoning uses up the tokens it allows. Its other checks pass.
**Prompts:** 22 conversations match the text of the publisher's templates.

### Ministral 3

Ministral 3, Devstral Small 2 and Mistral Small 3.2, on an RTX 3090, 27 December 2026. `R` is the publisher's
Reasoning file (`Q4_K_M`), `S` the file of the Ollama store.

- **Against double precision** (`tools/reference/logits.py`), 3B `R`: on prompts of 10 and 154 tokens the five likeliest
  tokens with `--exact` agree to five digits in log probability; the fast path is within 0.05.
  3B `S`, on the processor: every printed digit agrees on a short prompt.
- **Against another engine on its processor**, same files, ten short chats and one of 1,012 tokens among them: the first
  token is the same on 8 of 10 (8B `R`), 10 of 10 (14B `R`) and 10 of 10 (Devstral Small 2, `Q4_K_M`). On the two others
  its best tokens are within 0.13 of each other. The first 48 tokens are the same on 6, 6 and 7 of ten. Log
  probabilities of likely tokens differ by up to 0.30, 0.36 and 0.19, with `--exact` by about as much. The reason was not
  traced. Mistral Small 3.2 was not compared.
- **`verify.sh`:** passed by 3B, 14B, Devstral Small 2 and Mistral Small 3.2, all `S`.
- **Pictures:** eight questions on made-up pictures (colours, counting, places, a word, two pictures in either order):
  all right on 3B `S`, 8B `R`, 14B `R`, 14B `S` and Mistral Small 3.2 `S`. Devstral Small 2 `S` too, read by hand:
  the script wanted a digit and it wrote the word.
- **Tool calls:** seven cases (automatic, required, strict, thinking off, after a result, none needed, streamed): seven right on
  3B `S`, 14B `R`, 14B `S`, Devstral Small 2 and Mistral Small 3.2. 8B `R`: six; after a tool's result it
  ended in its thought without an answer.
- **Thoughts:** 14 questions: 14 right on 14B `R`, 13 on 8B `R`, which ran out of 2,500 tokens on one.
- **3B `R` is weak at tools:** of ten questions about the weather with a tool on offer, it called it once and made
  up the weather or ran out of tokens on the others; with a system text of our own it called it on six of ten.

Speeds (`scallama bench`), one request and four together: 3B 275 and 938 tokens/s, 8B 134 and 470, 14B 91 and 273,
Devstral Small 2 and Mistral Small 3.2 55 and 169.

### Flint 1.1 on the processor

The 24 GB Q4_K_M file against a reference implementation on the same processor.
**Tokenizer:** Flint splits in three passes (digits in threes, CJK and kana runs, then words,
punctuation and whitespace); with these, all 23 test texts and the rendered chat prompt match the
reference ID for ID. **Predictions:** the model is unusually sensitive to arithmetic. The reference's own
card and processor runs differ about as much as scallama differs from either (KL 0.84 on the short
prompt). The reference rounds product inputs to 8 bits; scallama's processor keeps 32 bits, and rounding
them the same way made it choose the reference's first token on all four prompts. Variants of the
model graph (rotation pairing, sinks, shared expert) all made agreement far worse, so the graph is
kept. **Greedy chat:** both engines wrote the same reasoning and parted only at a 0.09 near tie; the
engine now also stops at `<|user|>` and `<|observation|>`.

### Flint 1.1 on the card

On an RTX 4090 (10,405 of 12,032 experts on the card), `--exact` matches the processor to four
decimals on short prompts and within a few hundredths at 800 tokens. With 8-bit inputs the fast path
put ` stakes` first for `The capital of France is` and lost ` Paris`; with 16-bit inputs it restored the
exact order.

### When some experts run on the processor

Host products for missed experts must not round to Q8: that gave KL 1.76 and a wrong winner on the short
prompt. With Float32 host products (now the automatic choice for this model) `verify.sh` passes all six
checks, KL from exact at most 0.0006, at no measurable speed cost (about 165 to 180 tokens/s for one
request).

### Flint 1.1 on CUDA

`FlintCudaSuite` checks expert selection bit for bit against the processor, including ties, infinities
and NaNs, and a synthetic two-dense, two-routed model at 128, 641 and 642 tokens (past the 513-token
window). Fast error stays below 0.1% of the largest logit (0.035% to 0.079% measured, by card and
product route); exact stays below
0.00005%. Dropping the shared expert, dense blocks or sinks raises the error to 32 to 61%, so the
test sees each of them.

### Other models with 16-bit expert inputs

A synthetic Qwen4 block with experts on the processor had 2.81% expert error with Q8 host inputs and
0.0081% with Float32. Gemma 4 26B always uses Float32 on the host; its expert width of 704 has no host
Q8 kernel.

### GPT-OSS on CUDA

`gpt-oss:20b`: on the processor, prompt rendering (Harmony), continuations, a reasoning answer and a
function call matched a reference implementation on four probes, 235 prompt IDs in all. On the RTX
A4000 and RTX 4090, exact CUDA matched all 53 processor winners (KL at most 1.3 × 10⁻¹¹); fast CUDA
matched 52 of 53, the other a near tie of 0.067 nats, with worst KL 0.009.

| Fast CUDA, worst KL | France | Code | Arithmetic | Tool |
|---|---:|---:|---:|---:|
| RTX 4090 | 0.0033 | 0.0015 | 0.0020 | 0.0092 |
| RTX A4000 | 0.0033 | 0.0013 | 0.0018 | 0.0070 |

All 768 experts and the FP16 cache fit both cards at context 8,192; with automatic context a 16 GB
card typically gets 65,000 to 87,000 positions with experts resident. One request generates about
190 tokens/s on the RTX 4090 and 73 on the RTX A4000.

```sh
sbt -batch 'testOnly scallama.cuda.Mxfp4CudaSuite'
sbt -batch 'testOnly scallama.cuda.GptOssLogitsSuite'
python3 tools/measure/gpt_oss_speed.py scallama
```

To find where a failed position goes wrong, replay it layer by layer:

```sh
sbt -batch 'Test / runMain scallama.model.MoePrecision gpt-oss:20b tool 29 experts halfkv fast card-pair'
```

### Replaying GPT-OSS routing

Against the FP64 pass (four prompts, 111 to 858 tokens), exact CUDA chose the same four experts at all
42,288 positions and layers, with KL at most 2.6 × 10⁻¹⁰. The rotary interpolation endpoints must stay
fractional, as in the [publisher's implementation](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py);
rounding them moved the first prompt's winning log probability from −0.289 to −0.051, and
`GptOssLogitsSuite` catches that. Fast CUDA kept all four winners (KL 0.0005 to 0.22).

### GPT-OSS 120b on the 4090

On a 24 GB RTX 4090 that also drives a desktop, with 1,256 of 4,608 experts on the card and the
rest on the host (21 December 2026, `a97f06a4` and its parent):

- **Header:** `GptOssHeaderSuite` passed on the real file.
- **Four fixed inputs** (two raw continuations, a chat turn with reasoning, a function call), greedy,
  beside a reference implementation on the same machine: the rendered prompts had the same number of
  tokens (5, 10, 91 and 129), every generated token had the same bytes (4, 4, 15 and 32 tokens), and
  the reasoning, the answer and the call were the same. The log probability of a chosen token
  differed by 0.12 at most. The server on the card gave the same four answers, again after a prompt
  of 6,214 tokens in its context of 8,192.
- **Card against processor:** in `GptOssLogitsSuite`, on the same inputs and every generated prefix,
  the exact CUDA path agreed with the processor (KL below 1e-11) and the fast path chose the same
  token at all 53 steps (KL at most 0.0036).
- **`verify.sh`:** all six checks passed; the seeded greedy answer repeated exactly.
- **Speed**, 64 generated tokens a run: 32 to 37 tokens/s in the first answers of a first load, 53 to
  61 after 300 tokens had warmed the expert cache, and 67 to 86 after a restart with saved expert
  history (three restarts).

The first start of this round failed: beside the expert pool the engine reserved all free memory but
128 MiB in one block, and this card's driver refused every block that left less than about 256 MiB
(a headless RTX A4000 granted one that left 8 MiB). The engine now leaves more when the driver
refuses ([design](design.md#memory-after-expert-placement)).

```sh
SCALLAMA_TEST_GPT_OSS=gpt-oss:120b sbt -batch 'testOnly scallama.model.GptOssHeaderSuite scallama.cuda.GptOssLogitsSuite'
tools/measure/verify.sh gpt-oss:120b
python3 tools/measure/gpt_oss_speed.py scallama --model gpt-oss:120b --tokens 64
```

### Llama 3.1 8B Instruct

On an RTX A4000 the Q4_K_M file chose the right functions and used both tool results in named and
automatic two-step calls; the decoder recognizes Llama's flat JSON call form. Token IDs and next-token
rankings matched a reference implementation on a prose and a code prompt.

### Mistral NeMo

`mistral-nemo:12b`: short continuations and chat turns matched a reference implementation, and the
Tekken tokenizer matches the reference vocabulary on the raw code and chat fixtures (`TekkenSuite`).

### SmolVLM vision and Qwen3 embeddings

SmolVLM-256M and 500M (Q8_0 with F16 projectors) identified red and blue discs on the processor, an
RTX A4000 and a 4 GB GTX 1650. Qwen3-Embedding-8B returned unit-length 4,096-dimension vectors on the
A4000, matching a reference implementation. The prompt and projection tests are in `SmolVLMSuite`.

### Rail ticket fields and multilingual retrieval

**Documents.** Both SmolVLM models read the FROM and TO fields of two rail tickets correctly, 4 of 4 on
the processor and on the card, through the CLI and through `/v1/chat/completions`.
The tickets are `ticket-a.png` and `ticket-b.png` in `src/test/resources/smolvlm`.

**Retrieval.** Qwen3-Embedding-8B on the A4000 retrieved the right English passage for queries in German,
French, Spanish, Chinese, Japanese and English (cosine winner 0.69 to 0.84, runner-up at most 0.59).
The capture is `tools/measure/fixtures/qwen3-embedding-8b-multilingual.json`.

### Text encoders

all-minilm, mxbai-embed-large, bge-m3 and nomic-embed-text on the processor: token IDs matched a
reference implementation on 12 of 12 inputs each, and every vector had cosine at least 0.999999 to the
reference, with the same retrieval winners. BGE-M3 at its full 8,192 tokens reached 0.99999991.
embeddinggemma-2 matched at 0.9999 up to 1,102 tokens, past its 512-token attention radius. On CUDA each
vector must reach cosine 0.999 against the reference, and a text alone and in a batch must agree to
0.99999.
`EncoderParitySuite`, `EncoderContextSuite` and `GemmaEmbeddingSuite` run these checks;
[testing.md](testing.md#hardware-and-model-files) lists what they need.

### Seven local models against a reference implementation

A plain continuation and a one-word chat answer, 16 greedy tokens each, on an RTX A4000. All seven gave
the reference's text on both: deepseek-r1:1.5b, smollm2:1.7b, granite4.2:3b, granite4.2:8b, gemma3:1b,
ornith:9b and lfm3-audio:2b. Sixteen tokens show that loading, tokenizer and template agree; long
contexts, tools and media have their own checks.

### Seven recent checkpoints on an RTX 4090

qwen3.8:27b, qwen3.5:4b, qwen3-coder:30b, granite4.2:30b, gemma4:e4b, llama3.1:8b and qwen2.5-coder:7b, each
against a reference implementation on the same file, 21 December 2026.

- **Prompts:** the same number of tokens on all ten prompts of every model, five in the chat format and five raw.
- **Text:** at temperature 0 the same to the end on 3 to 8 of the ten. Where they part, the two best tokens are
  almost always within 0.4 of each other in log probability. One case is wider: qwen3-coder:30b, 1.38 in the
  reference's own run, and there the reference asked afresh turns its own order round.
- **`verify.sh`:** every check passes for all seven; qwen2.5-coder:7b has no tool calls to check.
- **Tools:** a call, an answer from its result, the right function of two, and no call where none is needed: right on
  the five others. llama3.1:8b called a function that was not offered in the last case.

Images, sound and reasoning of these checkpoints were not compared.

### Muse Glimmer 1.5 30B

`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (15.7 GB, Q4_K) on an RTX 4090 against a reference implementation
on the same file, 22 and 23 December 2026.

- **Prompts:** 14 conversations (system text, all efforts, tools, calls with results, earlier reasoning) and 73 raw
  texts in many scripts. The token ids are those of the publisher's template, except where two tool results came
  in another order than their calls: the server puts them in the order of the calls.
- **Next token:** ten raw prompts of 4 to 20,342 tokens, two of them longer than the window of 2,048, two with
  tools. The same winner on all ten; the largest KL divergence is 0.0020 on the fast path and 0.0015 with `--exact`.
  With four layers on the processor, five of them: the same winners, at most 0.0012.
- **Text:** at temperature 0 the same to the end on 5 of 12 prompts of up to 200 tokens. Where the others part, the
  two best tokens are within 0.12 of each other in log probability.
- **Chat:** reasoning told from the answer at every effort; two calls in one turn, the answer from their results and
  a call with a list and a boolean, whole and streamed; no call where none is needed; six requests at once.
- **Coding agents:** a made-up task of two turns over `/v1/messages` and over `/v1/responses`, with parallel calls
  and without: list the files, read them, correct two faults, run the program, answer. Right all four times. No
  session of Claude Code or Codex itself was run with this model.
- **Image encoder, 24 December:** all 50 layers of a Q4_K_M projector on an RTX A4000 against the publisher's
  own encoder (Transformers, pull request 52262) with the same weights on the processor. Relative error of a row
  of the result: median 0.2% and at most 0.5% for a picture of 20 rows; median 0.7% for one of 391 rows, 26 of
  them over 5% and the worst 59%. The publisher's encoder strays from itself by a median of 0.5%, with 16 rows over
  5% and the worst 48%, when noise of 0.03% is added after its first layer. On the processor the first eight layers
  are within 0.01%. A projector file orders the rows of queries and keys in neighbouring pairs, other than the
  published weights; a check with the file's rows in the publisher's code has to undo that.
- **Pictures with the whole model, 24 December:** `UD-Q4_K_XL` with its Q4_K_M projector on an RTX PRO 4000 (24 GB),
  through the server: a photo, a receipt, a question about it afterwards, shapes in the corners, two pictures in one
  question, and three of twenty numbers on a page of 2600 by 1800, all right, as from a reference implementation
  with the same files; the page also with `--image-tokens 4096`. The card held 19,350 MiB with the default context of
  134,400 tokens for each of four requests, and 20,314 MiB with 4,096 positions a picture. One run of each.
- **Strict tools, 25 December:** `IQ3_XXS` on an RTX 4080 SUPER through the server, nine requests with `strict: true` and
  the same nine without: an automatic choice, types, markup inside a string, no call, `required`, a named function, two
  calls, and an answer schema beside tools with an answer and with a call. All right. One run of each.
- **`verify.sh`:** every check passes.
- **Long prompts through the server, 24 December:** a prompt read in passes of more than 32 tokens had been getting
  this family's embeddings without their normalization where the model was whole on the card
  ([release notes](release-notes.md)); the comparisons above had not shown it. Mended that day and compared again
  on the same card and file: after chat prompts of 157 to 477 tokens the first tokens are the reference's and their
  log probabilities within 0.04 (−0.354 against −0.351, −0.543 against −0.526, −0.662 against −0.627); after
  texts of 2,900, 9,200 and 27,200 tokens with three numbers hidden in them the first twelve tokens are the
  reference's, within 0.1, and all three numbers come back at every length, where none had.

### Inkling 2 Mini

`inkling-2-mini:latest` from the Ollama store (17.6 GB; experts IQ4_NL, those of the last layer and the other
matrices Q8_0) on an RTX PRO 4000 (24 GB) against a reference implementation on the same file and card,
26 December 2026.

- **The pass:** written against a reference of the family in this repository (`model/inkling2`), which was
  compared with a reference implementation on a small model of the family: every layer of every pass and the
  logits. On the card every visit and the logits of that small model are within 2e-6 of it in exact mode and
  within 2.3e-3 in fast mode, where the model's choice of experts is clear: one row, many rows, a prompt in
  pieces, several sequences together, and the same with half of the experts on the card and with those of
  one token only (`LoopPassCudaSuite`, 85 checks with those of rows that are no tokens, as a picture's are).
- **Prompts:** 37 conversations (system text, every effort, tools, calls with their results, earlier
  reasoning) are character for character what the template in the model file renders. Ten prompts of 22
  to 3,682 tokens have the same number of tokens in both engines.
- **Text:** ten prompts at temperature 0, 80 tokens each, with the log probabilities of every step. The
  same text on six, all 80 tokens or to the end; the log probabilities of the steps both wrote are within
  0.04 to 0.19. Where the other four part, the two best tokens are within 0.04, 0.04, 0.11 and 0.24 of each
  other here, and within 0.09, 0.02, 0.05 and 0.24 in the reference (`=` or ` =`; ` cat` or ` "`; the
  first word of a story; ` can` or ` see` after a prompt of 3,682 tokens). Given the text up to each of
  these places as one prompt, the reference chooses this engine's token at three of them, and at the
  fourth exact mode chooses the reference's; in exact mode the two tokens are within 0.003 to 0.054 of
  each other at all four.
- **Hidden numbers:** three numbers hidden in texts of 771, 3,682, 19,118 and 20,310 tokens come back at
  every length, and from two such texts beside two questions with four requests at once. At 20,310 tokens
  the conversation had taken memory back from the experts, and 99.8% of them were found on the card.
- **Half of the experts on the card:** with room for 1,631 of the 3,072 (`SCALLAMA_EXPERT_CACHE_MIB=8000`,
  13.8 GB of the card in use) six questions and the numbers in 771 tokens are right.
- **A 16 GB card:** started without options on an RTX A4000 (140 W), 2,369 of the 3,072 experts are on the card.
  Every check of `verify.sh` passes; the fast path against `--exact`: KL 0.0008, 0.0008 and 0.0006. The hidden
  numbers and pictures were not tried there.
- **Chat:** reasoning told from the answer at every effort and with reasoning turned off, where the model
  still writes a short thought, as it does on the reference; a system text and earlier turns; a JSON
  answer. A second turn takes the first from the cache (119 of 135 prompt tokens), in the terminal too
  (116 of 133).
- **Tools:** a tool called by choice and when required; two calls in one turn, and the first of them
  alone with `parallel_tool_calls: false`; the function that `tool_choice` names, alone; words and no
  call with `tool_choice: none`; the answer from a tool's result; no call where none is needed; whole
  and streamed.
- **`verify.sh`:** every check passes; the fast path against `--exact`: KL 0.0003, 0.0012 and 0.0001.
- **Exact mode and the processor:** one answer of 36 tokens is the same token for token in fast mode and
  with `--exact`, and so are its first 28 tokens with `--backend cpu`, where the run was ended.
- **The image encoder:** its rows against the publisher's encoder in double precision, on six drawn pictures of
  2 to 759 rows. In the median of each picture's rows they differ by 0.09 to 0.22% on the card, at the worst in
  one row by 1.7%; on the processor, for the two smallest, by 0.03 to 0.04% and at the worst by 0.09%. A picture
  of 1,300 by 900 pixels is encoded in 0.12 to 0.14 s.
- **Pictures:** eleven questions at temperature 0 on pictures drawn by a script: text read from a sign, circles
  and squares counted, four colours, a bar chart, a word and a number in a noisy picture, small print on a full HD
  page, two pictures in one message, a picture in the second turn and a question about it in the third (199 of 219
  prompt tokens from the cache), and a picture as a tool's result. Every answer is right and says what the
  reference's says; four of them asked at once give the same facts. In the first 60 tokens of each the log
  probabilities are within 0.04 to 0.24 of the reference's up to where the texts part, and where they do the
  two best tokens are within 0.33 here and 0.46 there. So are the four questions tried with `--exact`, and the
  five with half of the experts on the card. `generate --image` was tried once. No picture was read on the processor.

### Nemotron 3.5 Lightning

`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf` (18.9 GB) from
[ggml-org](https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF) on an RTX 3090 (24 GB), 27 December 2026.
The card holds the whole model with a context of 262,144 tokens.

- **The pass:** a small float32 model with all block kinds matches a recorded trace of a reference implementation at every block, on
  the processor and on the card, whole, in parts, and with several conversations at once.
- **Against a reference implementation in full precision:** six chats of 48 tokens each, the reference's products in float32. With
  `--exact` all 288 tokens are the same and the log-probabilities differ by at most 0.15 nats, in five of the six answers by at
  most 0.003. The fast path, which rounds its inputs to 8 bits, has the same token in 247 of the 288 places before the first difference;
  two answers part, where the reference's first two choices are 0.1 and 0.4 nats apart.
- **The same prompt again, from the cache:** with `--exact`, 500 tokens and their log-probabilities are the same.
- **Prompts:** 18 conversations with tools, calls, results and thoughts are written exactly as the template in the file writes them.
- **Tool calls:** automatic, required, strict, without a thought, streamed, with a result handed back, and a question that needs none:
  all seven right.
- **`verify.sh`:** all checks pass; the fast path against `--exact`: KL at most 0.002.
- **Hidden word:** a code word in a text of 17,756 tokens comes back; the text is read in 4.2 s.
- **Speed:** `bench` with a context of 16,384: 173 tokens/s for one request, 408 for four together, a prompt of 1,033 tokens at
  4,500 tokens/s.

### NemoChonk Nano Preview (mistral-5-nano)

`NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (53.4 GB) and its projector (1.8 GB) from
[ggml-org](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) on an RTX 3090 (24 GB, 251 GB of
RAM), 27 December 2026. The card holds a part of the experts.

- **The pass:** twelve tokens through all 40 layers. The processor, `--exact` on the card and a reference
  implementation with float32 products agree to about 1e-6 in every layer and in the logits, and choose the same
  twelve tokens. (The reference's own processor products round their inputs to 8 or 16 bits, which moves more.)
- **`verify.sh`:** known answers, JSON schema, tool call and four requests at once pass; the fast path against
  `--exact`: KL at most 0.005. The check of repeated answers is skipped where experts are split between card and host.
- **Hidden word:** a code word in a text of 13,257 tokens comes back, also with `--exact`.
- **Pictures:** two drawn railway tickets, each read right in fast mode and with `--exact`; both in one request, in
  either order; the two side by side on a picture of 3,080 by 3,080 pixels with `--image-tokens 3079`; two such
  pictures in one request, 6,182 prompt tokens. That last answer ran into its token limit; the part it wrote is right.
- **Speed:** three rounds of `bench` with a context of 16,384: 60.6 to 62.6 tokens/s for one request, 122 to 124 for
  four together, prompts at 311 to 322 tokens/s.
- **`mistral-5-nano:latest` from the Ollama store** (53.0 GB, `Q4_K_M` with MXFP4 experts and a prediction block, which is left alone),
  the same card and day, not compared layer by layer: `verify.sh` passes in the same way (KL at most 0.002), the hidden
  word in 13,257 tokens comes back, one answer is the same text with `--exact`, and one of the tickets is read right with
  the projector above. Two runs of `bench`: 67 tokens/s for one request, 132 to 134 for four, prompts at 293 to 316.

### Ornith 1.5 35B, Bonsai 2.5 27B and Gemma 4 31B

On an RTX 3090 (24 GB), 27 December 2026. `verify.sh` asks for known answers, a JSON schema, a tool call, four requests at
once and a repeated answer, and holds the fast path against `--exact`.

- **ornith-1.5:35b** (`Q4_K_M`, 21.7 GB, 256 experts, all of them on the card): all checks of `verify.sh` pass; fast against
  `--exact`: the same first choice on three prompts, KL at most 0.005. Three numbers hidden in texts of 722 and 3,505 tokens
  come back, and the word on a drawn ticket is read. Sixteen prompts of different lengths with the default context, twice: 16 of 16
  answered. 0.3.1 answered 7 of them, because the experts left too little memory for the matrix library.
- **bonsai-2.5:27b** (`Ternary-Bonsai-2.5-27B-Q2_0.gguf`): all checks of `verify.sh` pass, and the first choice is the one of a
  reference implementation.
- **gemma4:31b** (`Q4_K_M`, 18.7 GB): known answers, JSON schema, tool call, four requests at once and the repeated answer pass.
  Three numbers hidden in texts of 714 and 3,476 tokens come back, and the word on a drawn ticket is read. **Not held against
  `--exact`:** that needs 2.0 GB for the first conversation, and 1.2 GB were free beside the weights. Its output with the
  drafting model was compared with its own on a 48 GB card ([above](#gemma-4-31b-with-its-native-assistant)).

### Small models on the processor

SmolLM2-135M, LFM2-350M and Qwen2.5-Coder-0.5B ran on the processor. LFM2-2.6B's raw tokens,
continuations and a chat turn matched a reference implementation, and both LFM2 models served two
clients on a 4 GB GTX 1650.
