# Design

Architecture, package boundaries and core decisions of scallama. Per-device choices and
overrides are in [tuning.md](tuning.md); coding rules in [style.md](style.md).

```
Main / OpenAiServer          CLI and HTTP front ends; RequestParser reads requests into values
        │
     Engine ────────────── TextEncoder   one model, one worker thread · separate Engine for embeddings
   ╱        ╲
PromptEncoder  Scheduler     template, tokens and media   ·   slots, passes, prefix caches
        │
 Tokenizer · ChatTemplate · Sampler · image and audio encoders
        │
   Transformer               the model, written once against Backend
        │
     Backend                 abstract Buf / Weight / KvCache / Experts and the operations on them
    ╱       ╲
CpuBackend   CudaBackend ── Kernels, DeviceMemory, ExpertCache ── Driver, Nvrtc, Cublas ── kernels/*.cu
```

## Packages

Import boundaries enforced by `RulesSuite`:

| Package | Contents |
|---|---|
| (root) | `Engine`, `PromptEncoder`, `Scheduler`, `Bench`, request/result ADTs, inline loop helpers, LRU cache |
| `gguf` | Memory-mapped GGUF v2/v3 parser with typed metadata access and `Dequant` reference decoders |
| `tokenizer` | BPE, SentencePiece, WordPiece and unigram tokenizers, streaming UTF-8, response readers, family `templates` |
| `model` | `Transformer` (forward pass and sessions), architectures and config, typed `Input`, speculative decoding, local store lookup |
| `backend` | `Backend` trait and `CpuBackend` reference specification |
| `cpu` | Multi-threaded packed expert and dense CPU kernels (Float32 and Q8 integer dots) |
| `cuda` | Typed `DevPtr` FFM bindings (Driver, NVRTC, cuBLAS), slab and scratch memory, kernel table, expert and KV caches, calibration, `CudaBackend` |
| `vision` | Image decoding and resizing, shared vision transformer, projectors |
| `audio` | WAV I/O, resampling, spectrograms, audio encoders, LFM3 vocoder |
| `video` | FFmpeg/FFprobe frame extraction and token layout |
| `decision` | Classification and scoring heads over hidden states |
| `pull` | Ollama's registry and Hugging Face GGUF download client |
| `sampling` | Temperature, top-k, top-p, min-p, grammar-constrained JSON and tool sampling |
| `server` | OpenAI-compatible HTTP server on `com.sun.net.httpserver.HttpServer` with virtual threads |

## Core design decisions

- **One model definition, two backends.** `Backend` abstracts `Buf`, `Weight`, `KvCache` and
  `Experts` by type members, so `Transformer` does not know where data lives. `CpuBackend` is
  the readable specification; GPU operations are tested against it (`BackendSuite` and others).
- **Functional edges, mutable core.** Requests, results, config and metadata are immutable
  ADTs (`Option`/`Either`/`Rejection`, no `null` or casts). Forward passes reuse scratch and
  KV buffers on the single engine worker thread.
- **Families by data.** Llama, Qwen2/3/3.5/4, Mistral, Granite, Gemma 2/3/4, Phi, LFM2/3,
  GPT-OSS, Flint, Nemotron 3.5 Lightning, NemoChonk and Inkling 2 share one `Transformer`, which
  never asks which family it runs. `ModelConfig` and `Weights` turn a file's metadata, and a few rules for single families,
  into data: GQA, sliding windows, soft caps, borrowed KV, recurrent layers and expert routing.
- **Phi.** Phi 3 and 4 files store queries, keys and values as one tensor and the
  feed-forward gate and up halves as another; `FusedRows` reads them under the usual names
  without copying. The 128K files carry two sets of rotary factors (LongRoPE). Prompts are
  checked against Microsoft's tokenizers and templates (`PhiReferenceSuite`).
- **Quantized weights in VRAM.** Tensors upload from the mapped GGUF and dequantize on the
  fly. Weights up to 32 MiB share 128 MiB slabs (`WeightSlabs`) to avoid the driver's 2 MiB
  rounding per tensor.
- **Fit check before compiling.** `DeviceNeeds` and `Fits` lower-bound weights, scratch and
  initial KV, and fail fast with the largest context that the estimate lets through. The estimate counts the
  output norm once, using `token_embd_norm.weight` when it replaces `output_norm.weight`.
- **Buffer sizes.** `Sizes.aligned` rounds up in bytes or rows and checks the result.
  `Backend.allocRows` checks the product before passing an element count to the backend.
- **Allocation failures.** A backend reports a shortage through `MemoryFault`. A terminal
  fault or a failed cleanup anywhere in the chain of causes rules out recovery. A loader
  can inspect a wrapped error. Retrying a step in place needs a direct allocation failure
  because a wrapper such as `KvLost` can mean the old cache is gone. A JVM
  `OutOfMemoryError` has separate handling where the caller owns the affected storage.
- **Growing contexts and automatic Q8 KV.** On a card that holds the whole model, or all of it but
  some experts, a sequence's KV starts at 4,096 positions
  (`SessionCache.First`), or 512 (`SessionCache.Small`) where experts borrow unused
  conversation memory, and doubles up to the slot context, staging through host memory
  when old and new do not fit together (`CacheStorage`). A prompt longer than that takes
  its room in one step (`SessionRoom.growthSizes`). When reusing a prefix, the cache also
  tries the smaller sizes a fresh slot would try, except for an extra allocation that
  would hold just one more token. A dense model split between card and processor reserves the
  whole context at once. With `--kv-cache auto`, 8-bit KV is chosen when all head widths have
  fast kernels (`Q8FastHeads`) and FP16 has no room for the context that was asked for or, where
  the engine chooses the context, for 8,192 positions a slot (`KvFormatNeeds.NativeFloor`).
  `--stable-batching`, a named draft, Inkling 2 and NemoChonk keep FP16, and `--exact` keeps FP32.
- **Shared-prefix paged KV (`--prefix-sharing`).** Multi-slot text models share immutable
  64-token KV pages across slots (`KvPages`, `KvSlabs`, `PagePool`). On a driver shortage
  the scheduler drops idle histories in order of last use until a physical page is free
  or none remain. A page still in use by another slot stays allocated. If a slot fails
  to build, it releases its device table of page addresses along with its page references.
- **Copied prefixes for recurrent state.** Such a model goes on only from a place where its state
  was marked: behind the first turns of a prompt, its last complete one, and its end (`Job.resting`,
  `LayerMemory`). A marked state and the rows before it are never written again, so another slot
  copies the rows, holds the state with it, and goes on from there (`Fork`, `PrefixForks`), whether
  the first slot is idle or in the middle of an answer. A reader waits where one before it still has
  a mark to make in what both have in common, and has it stop where the prompts part if no mark
  lies near. A reader that is given up leaves a mark where it stands. A prompt takes an unused
  slot before one whose conversation it does not continue (`SlotChoice`). The reader keeps
  its own prefix if the source cannot come back from host memory or the prompt does not fit.
  Once copying starts, a failure leaves the target empty because its rows may have changed.
- **A looped model's visits are layers.** Inkling 2 runs some of its layers several times for
  every token, with the same weights. The engine counts every visit as a layer of its own, in
  the order the visits run, so the caches, the recurrent state, the marks and the copied prefixes
  are those of any model that remembers, and the weights are placed once for each layer
  (`LoopWeights`). Each routing correction in `exp_probs_b.bias` must be finite. Inkling 2 ranks experts by their float32 sigmoid probabilities plus a
  bias. For a layer without a bias, `LoopWeights` supplies zeros and `DeviceNeeds` counts
  the vector once for that layer. If two probabilities round to the same value with equal
  biases, the lower expert index comes first. What a row carries from visit to visit beside
  the residual stream is kept for a whole pass (`Loop`, as `Streams` keeps Qwen4's): the
  inputs of the layers that begin a block,
  the state the loop began with, and what the pass before left for the next to listen to. The
  family's operations (`LoopOps`: attention over depth, the gate between passes, clipped heads,
  causal convolutions with a state for each sequence, attention with weights by distance and a
  sink) are specified by `CpuLoop` and computed on the card by `loop.cu`; the attention on a
  float16 cache by the three kernels of `loop_attend.cu`, one for a few rows (below `LoopAttention.TileRows`),
  one for the few rows of up to `LoopAttention.MaxRuns` requests in one launch with per-run slice counts
  (`LoopAttention.runSlices`), and one on the tensor cores for many (`LoopAttention`).
  A card that cannot copy to shared memory while it computes takes the first for any number of rows.
- **Rings in a model that remembers.** 40 of Inkling 2's 48 visits read the last 1,024 positions,
  and their layers keep a ring of those and a batch (`SessionCache.layout`); the 8 without a
  window keep every position. A place to go back to needs the rows before it in every ring, and
  those are written over once the sequence stands a batch behind the place. So a mark keeps them
  in host memory, taken when a pass is about to write over them (`LayerMemory.passing`,
  `Backend.windowRows`), and a sequence that goes back behind its rings writes them back before
  it reads on. Where the host has no memory for them the mark is dropped, and the sequence
  returns to the mark before. A slot that begins with what another has read holds the same
  marks and their rows: a source that has gone round its rings gives each mark with its rows,
  and one that has not is copied as it lies (`Fork`). A check of proposals stays within what a
  batch leaves in the rings (`SessionHistory.takesBack`). Such a cache has no page with the
  rows of every layer, so its conversations are not [parked](#conversations-with-recurrent-state).
- **Adaptive multiplication routes.** For quantized weights, single-token decode uses warp-per-row integer dot
  products (DP4A at SM 6.1 and up); larger batches use integer tensor-core tiles (SM 8.0 and
  up), FP16 tiles, FP16 cuBLAS with a cache of decoded weights (`DecodedWeights`), or the kernels
  for a few rows where the others do not fit. Load-time
  calibration (`Calibration`, `RowSharing`, `AttentionPlan`) picks routes per shape and gives
  its memory back (except on a dense split, whose budget counts it), so that a first start
  places a model as later starts do;
  `PowerLimit` and `Adaptive` react to throttling at run time.
- **CUDA graph replay.** Steady decode steps are captured and replayed as CUDA graphs
  (`Foresight`). Models with recurrent matrices run directly. For short convolutions,
  `Recurrent.guarding` reserves space before recording and copies the state just before
  launch. A step can reclaim that space until launch. If the prediction misses or the
  step needs that space after launch, the engine waits for the graph, restores the state
  and runs the step once more directly. That step can use the space of the copy.
- **Speculative decoding.** `--draft` models and Gemma 4 assistants draft bursts of adaptive
  length (`DraftLength`); prompt lookup proposes what followed the place in the request's own text
  that has the most in common with its end (`PromptLookup`). How much they have in common, and
  whether other such places went on differently, makes the class of a proposal, and each class has
  a gate that learns what is kept and weighs it against measured passes (`LookupGate`). Beside a
  prediction layer the two compete for each round (`Copying`).
  On CUDA, lookup drafts stay within the current capacity of a contiguous cache. Growing
  it through host memory could lose even the cache needed for the ordinary step.
  With several slots, a `--draft` model drafts in the scheduler's passes (`DraftModel`). It reads every
  sequence into one of its own: along with the prompt, and up to 32 rows at the start of a draft. It
  compares the two histories to find where they part, so it needs nothing from the target's passes.
  `DraftRound` checks proposals up to the first disagreement. Its decision distinguishes
  accepted proposals, tokens taken from them and rows retained in the cache. A proposed
  stop token can count as accepted without occupying a cache row. Qwen4 shifts the
  prediction layer by the actual successor of each retained row. A single Gemma assistant
  takes a bonus after a full match if there is room. A separate model on a resident
  target carries the last scores into the next check instead.
- **Going back in a model that remembers.** The state of linear attention and of a short
  convolution cannot be wound back, so a pass that checks proposals for one sequence leaves two copies of it (`CheckStates`): after the
  pending token and half-way through the proposals. After a wrong proposal the sequence goes on from
  the copy before it, and tokens that were right beyond that are pending again (`Steps.checked`).
  A split dense Qwen holds the processor layers' matrices and convolution history in
  `HostStates`. The two devices save their parts after the same rows. Restoring a mark
  or a row of a check restores both parts before the sequence reads another token.
  The proposals take only rows that the cache has, since growing it could take the memory of the copies.
  Such a pass computes each row as a step of its own (`StablePass.Check`), and with a partial
  expert pool each row counts as a step for what comes to the card (`Backend.expertPass`).
- **Qwen4's block index.** Each attention layer keeps one pooled key per finished block in
  `LayerMemory.index`. The open block needs at most three raw keys. They follow the n-gram
  rows in the recurrent history, so a mark or a copy made during verification keeps the keys
  from its own position. A fork copies the pooled keys up to the mark and shares the marked
  state. The first pass after a rewind can finish that block again with different tokens.
  The separate prediction layer keeps its full index because it can resume at a shifted
  prompt prefix without a recurrent mark.
- **A scored prompt in one pass.** A decision reads a state and then a question, and goes back to the end
  of the state for the next question. Where a pass can leave the state of the layers inside itself, the end
  of the text and the question are one pass (`MarkedPrompt`). The scores are those of the question read
  alone behind the mark: both are stretches of their own to attention and convolution, and every product
  takes the integer tiles, whose rows do not depend on each other (`StablePass.Alike`). A model with a matrix
  that has no such tiles, such as the float16 values of qwen3:14b, or with experts reads the question apart, in a pass
  that is the same for every question of its length (`Weights.multipliedAlike`). What is read of the state
  in earlier passes goes by the plan of any prompt. How much that is depends on the length of the first question
  too, so the scores behind one state can differ by rounding with the way it was read.
- **Prediction layers.** The layer in a dense Qwen3.5 file and in Lightning's (`PredictionLayer`) and Qwen4's
  (`NextToken`) share their graph (`PredictionBlock`). The first drafts in the scheduler's passes
  like a Gemma 4 assistant (`Drafting` over `Proposer`), for a sequence that has a pass alone: the
  state of linear attention cannot be wound back, so the pass leaves a copy after each row that may be
  the last to stay (`LayerMemory`). The layer keeps a history of its own, in a ring, and starts a new
  one behind any gap, so nothing about it has to be repaired: a poor proposal costs time, never text.
  It stands behind the sequences for memory: its weights, cache and buffers are blocks of their own
  (`Backend.releasable`), and a shortage takes them all back (`Proposer.giveBack`). They do not come
  again, so the layer is asked last, after idle histories and an unused slot, which can be made again. A
  cache that grows asks it only for the smallest size that will do, when neither a place beside the old
  cache nor the way through host memory has room (`DeviceMemory.sparing`). What the layer computes with
  at that moment, or a check goes back to, stays until it is asked again.
- **Constrained output and sampled markers.** JSON schemas and strict tool calls constrain
  sampling (`ConstrainedSampler`). A schema is read once (`JsonSchemas`) for JSON and for each
  native call format; the grammar follows the alternatives that the text still fits, 64 at
  most, and refuses a schema that has more at one place. With tools and an output schema the call marker's token decides
  between the two (`AnswerOrCall`). Where a format's call marker is a
  token of the vocabulary, its parser opens a call only on that token as sampled, so the
  marker spelled in plain text does not trigger a call. Llama 3 has no marker and writes its
  calls as plain JSON; a marker that is not one token is found in the text.
- **Stable batching and exact mode.** `--stable-batching` fixes block geometry so greedy
  output does not drift with batch width; it covers dense text models on a CUDA card
  ([what it covers](server-reference.md#stable-batching)). `--exact` fixes reduction order and skips
  calibration and FP16 conversion. Attention scores are FP32, with an FP64 retry on overflow.
- **One worker thread, bounded HTTP ingress.** Each `Engine` owns one OS thread that keeps
  its CUDA context; the server uses virtual threads with admission permits, queue deadlines
  and response-memory reservations.

## Pages that come back

Causal attention-only models can continue past their cache by paging (`--at-context-end page`,
and the way `go-on` continues). Going on is the default for one request. `serve` and `bench`
default to `stop` ([usage](usage.md)). A full cache splits into the pinned start of the prompt, a per-layer pool of
64-row pages (`KvPool`) and the ordered recent rows. A page that leaves the pool is copied
once to pinned host memory (`KvOut`, at most a quarter of host RAM across slots) and never
changes. Every page has a fingerprint of mean keys that the GPU scores against the queries;
the scores, decayed at each choice, rank the pages (`PageWorth`). Before attention, the out
pages worth most swap back into the slots of pool pages worth least: a prompt pass swaps
before it attends, decode swaps asynchronously between steps on a side stream. Past the
model's trained length, expired pages are dropped and the prompt start's keys are rotated
forward (`Backend.rotateKv`). `--at-context-end forget` drops old rows with no pool.

## Parked conversations

When a server has more conversations than slots, a conversation whose slot is taken parks its
KV pages in pinned host memory (`ParkedStore`, `PageParking`, `CudaKvParking`) and copies them back on its
next turn instead of reading its history again. Pages are written once, keyed by their tokens
and what came before. The store uses up to half of host memory above a reserve of one eighth;
the page used longest ago makes room. Pinned memory cannot be swapped, so a page is taken only
while the host keeps its reserve free. A slot whose cache is in host memory brings it back
before reserving a page in the store. Making room for the cache can park another conversation
with the same first pages.

At a shortage or when its slot is taken, only a conversation that has come back is parked, since getting pinned memory and copying a
page takes longer than reading a short prompt again on a fast card. The store remembers where
the last 65,536 prompts ended (the key of the last whole page, `ParkedStore.arrived`) and, once
a later prompt goes on from there, the page it went on with. A history counts as a conversation that
came back when it holds both, as the next turn of a chat does. When a second prompt goes on
from the same page with a different page, the page is a beginning that prompts share, a system
prompt before short questions, and counts no longer; only the first prompt that went on from
it was taken for a conversation. So a prompt that is asked once is not copied and takes no host
memory, nor is the same prompt asked again, and the first time a conversation returns after
its slot was taken it is read again. Where experts want the memory of idle sequences, those can be
parked whether they came back or not ([memory lent to experts](#memory-lent-to-experts)).

The rule is a guess from whole pages, and it errs both ways. A prompt that ends a page or more
inside a longer beginning which later prompts share makes those prompts count as conversations
until one of them leaves the beginning on the very next page: their histories are parked as
every history was before the rule. And a conversation is found one request late where its
first prompt has less than a page and so ends on no page, where it begins with a short question
after a system prompt that other prompts went on from, or where the last whole page of a
prompt ends in closing tokens that the next turn does not repeat.

And it is parked only where a copy pays. Whether it does depends on the host, the card and the
model: a page of a model with a wide cache is tens of megabytes, a host may pin memory slowly,
and a fast card reads 64 tokens again in a few milliseconds. So the engine times its own work
(`Parking.Times`): what a page takes to get its pinned memory from the host, to be copied out
of a cache and to be copied back (`Parking.Timed`, around these steps of the backend alone),
and what a pass takes for a page in which a sequence read a page of its prompt or more. Each
is the least of the step's last four runs (`Parking.Runs`): a run that something else held
up, the first one above all, says nothing about the step. A conversation that came back is parked when a page copied out
now and brought back three times (`Parking.Returns`, a stated default) takes no longer than
reading it three times (`Parking.pays`). How often a conversation returns nobody knows: where
every turn loses its slot, the pages of conversations of six turns came back 2.4 times each
and those of twelve turns 5.4 times. The memory counts only where the next page takes it from the host,
and not where the store has memory to use again. Until a page was copied out, parking pays:
the first conversation parked says what a page costs here; and until a page came back, coming
back counts for nothing (the copy out does not say what it takes). Where it does not pay, one page
more is parked all the same, at most every ten seconds (`Parking.MeasuredSeconds`), when a
conversation that came back loses its slot: that measures the copy out again, and the memory
where the store takes it from the host; the copy back is measured when such a page returns, and
reading by every pass in which a sequence reads a page of its prompt or more. So a verdict
against parking is measured again. A verdict for it is not while its conversations come back
from the store and no prompt is read by the page: the reading time stays what the last such
passes said, and the server parks as one that does not weigh. On the slowest host
measured such a page took about 30 ms (22.5 ms of them its memory, for a page of 33.5 MB). These
pages stay parked, so the store of a server where parking does not pay fills slowly all the
same; a store that is full writes into the memory it has, and then only the copies are weighed.
What is parked already comes back whatever the times say later. The reading time is that of
whole passes by all their rows, those of the sequences that generate beside the prompt among
them, and with what a pass waits for (a park that makes room for it): a pass of few rows makes
a page look slower than a page more in a long pass is, which leans to parking.
`SCALLAMA_PARKED_RETURNS` names another number of returns for a comparison; with a large one
a conversation that came back is parked wherever a page comes back faster than it is read.

### Conversations with recurrent state

A model with recurrent state goes on only where it has a state, so its states are parked too
(`StatefulParking`, `ParkedStates`, `CudaStateParking`). Not a looped model's where its context
is longer than the rings most of its layers keep (`ParkedStates.ringed`): a page is the rows of
every layer at its positions, and the engine says at load that such conversations are read again.
What holds:

- **A state is a chain of pages of its own** in the same store and the same budget. Its key comes
  from the whole pages before it and the tokens behind those. It holds what the layers remember
  (66 MB for qwen4:35b-a3b), the rows behind the last whole page, and the raw keys of the block an
  indexer has open. A page of rows also holds the keys of its finished blocks, and never the raw keys,
  which are read only to finish a block.
- **What is parked** are the whole pages, each mark that lies 256 tokens or more behind the last one
  parked, and the state where the answer ended. Each goes out once, whoever has it.
- **What comes back** is the deepest state of the prompt whose pages are all there, if it lies deeper
  than what the slot keeps and what another slot can give by a copy on the card.
- **A state without its pages is of no use**, so its pages are the older ones and make room first; a
  state that finds no room whole is not kept.
- **The first loss counts.** Reading a page of a prompt again takes such a model many times a copy,
  so nothing waits for a conversation to have come back: until then it is taken to do so one time
  in eight (`StatefulParking.Seldom`), and the times decide as above. One whose next turn went on in its
  slot, or that came back from the store, has come back (`Parking.begins`), however short that turn was.
  Until a prompt with a page was read nobody knows what reading takes, and only the page that
  measures the copy is parked.
- **A turn that goes on in its slot parks nothing** (`SlotChoice.goesOn`). A template may write the last
  answer in other words, or leave its reasoning out, so the slot goes back a little; every turn of the
  prompt before it stays.
- **Copies are queued** and waited for once. On an RTX 4080 the rows of 40,000 tokens come back in
  54 ms so, against 206 ms with each copy waited for.
- **Its memory is taken ahead.** A conversation has some hundred pages or more, and pinning one took
  0.7 to 1.4 ms on two hosts, in which the driver does nothing else. So once every slot holds a
  conversation, a thread takes as many pages as those will need (`PinnedPrefetch`), for a fifth of the time of
  passes that only read prompts and a twentieth beside answers. It takes them in blocks of 8 MiB: on
  an RTX 4080 host 1 GiB took 0.65 s in blocks of 16 MiB and 1.03 to 1.12 s page by page. Where
  enough was taken ahead, the request that gets a slot waits for the copies alone.
- **Memory has its price whenever it was taken**, until the store is full and its pages are used again.
  Nearly half of a short conversation is its state (47 pages for qwen4), so an answer of 400 tokens is
  not parked before that, but for the page that measures the copy, and no memory is taken ahead for it.
- **The budget leaves the experts their file.** The host counts the pages of a model's file as
  available memory, but the experts a card lacks and the n-gram table are read from there, so
  their size is taken off first (`PinnedPages.chosen`). Experts in pinned memory come after the
  budget is chosen: from then on a page is taken only while the files keep their place, by the rule
  that holds for the experts too (`PinnedExperts.leaves`), but for an eighth of what the host could
  spare, which the store may have in any case. A size that was asked for (`SCALLAMA_PARKED_MB`) it may
  have whole: only the reserve holds then. By that rule all of the page cache counts as available:
  the plain figure of a container has none of the pages that were read more than once.

Qwen4's prediction layer is not parked: after a return with one slot the answer is right, and not
drafted.

## Muse Glimmer and DFlash2

A `dflash` GGUF needs a target. Several kinds of drafts share that architecture
name. `DFlashConfig` reads Muse Glimmer 1.5's DFlash2 configuration and checks the
target's width, context, layer numbers and vocabulary. The two files name different
pre-tokenizers. Only the target splits text, and the token at each index must agree.
The GGUF lists layer inputs 2, 14, 26, 38 and 50. These are the outputs of layers
1, 13, 25, 37 and 49 in [Meta's configuration](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/blob/1966a87abdb368b106ae19d1382667ecf6d0b928/config.json).

`DFlashWeights` checks every tensor before the first upload. The draft borrows the
target's embedding and output matrices. The two selector tables stay in the mapped
draft file because one decision reads just the predecessor and the top candidates.
The [published pair](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa)
has Q4_K, BF16 and F32 tensors. The small models in `DFlashReaderSuite` use F32.

`DFlashDrafter` is a `Proposer`: it drafts in the scheduler's passes for any number of requests
(`Drafting`). A pass shows it the residual stream after each layer that it reads (`LayerReader`). The
input projection multiplies the layers side by side, so its columns are cut by layer and the products
added up during the pass (`TappedRows`): one row of the model's width is kept for a row of the pass, not
five. After the pass, `follow` appends the rows that stayed to a ring of keys and values of their
sequence. A draft reads the pending token and 15 masks as one block that sees all of itself
(`DFlashBlock`), and `DFlashSelector` picks a token for each mask from left to right among the 16
likeliest. The block has the same width however many masks are scored. `DraftLength` times
several lengths up to the longest and compares them with ordinary steps. The share kept at a
position also counts for those behind it that no draft has reached yet. Earlier checks fade
even while drafts rest, and an occasional block tests whether drafting pays again. A sequence
whose pass was not shown, or that continues with rows no pass read, begins a new history. That costs
proposals that are right less often, never an answer.

## Inkling 2 Mini and DSpark

`DSparkConfig` and `DSparkWeights` read Inkling 2 Mini's `dflash` GGUF beside a causal
`inkling2_loop` target, checking the width, context, four tap visits (5, 23, 41 entering the
looped blocks and 48 after `output_norm`), seven mask rows, joint projection, both Markov tables,
soft cap (30) and unpadded vocabulary. `markov_w1.weight` stays mapped in the draft file because
each proposal reads a single row; the rest uploads to the device. Any other target, mismatched
vocabulary or unexpected tensor is refused, and standalone `dflash` files remain refused.

`DSparkDrafter` is a single-request `Proposer` and `LayerReader`: `LayerPass` skips it during
multi-sequence passes. The scheduler also skips it when another active request waits for a shared prefix. Single-sequence
passes tap the entering residual at the configured visits and normalize the final mixture after
the last visit (`DSparkBlock`). Each of the three draft layers mixes the four taps with its own
coefficients into context keys and values; layers 0 and 2 keep a 1,024-position window shared by
every row of the block, while layer 1 sees the whole prefix in a single cache that starts at
4,096 positions and grows on demand. Consecutive plain steps leave their rows in the existing
tap buffers. The drafter projects them together before a proposal or a longer pass, or when
the buffers fill. After the three layers, the Markov head advances its
256-wide recurrent state one proposal at a time, adding the folded correction before soft-capping
at 30. Checking uses the two recurrent checkpoints of `CheckStates`, replaying any accepted tokens
past the last mark. Each convolution saves both marks and the live history in one launch.
Each thread reads its own channel and advances it from oldest to newest, so a saved row
always reads a value that has yet to move. `BlockDraft` admits it by default only where the card keeps room for all
experts and the chosen context, and registers `giveBack` on shortage ahead of the sequence slots.

## Bidirectional text encoders

`bert` and `nomic-bert` run through `TextEncoder` on their own worker thread, packing up to
`--parallel` requests a pass without padding. At SM 8.0 and up, common head widths use
tensor-core attention (`EncoderAttention`); older cards and `--exact` use FP32. The decoder
can reclaim idle encoder scratch under memory pressure, and a failed card falls back to the
processor. `gemma-embedding2` uses the decoder's projections with windowed and global layers
(`WholeText`).

## Experts beyond the card

When all of a mixture-of-experts model's experts fit beside the initial KV and a 1.5 GiB
scratch reserve, they load into VRAM and routing runs on the GPU. Otherwise expert layers
share partial pools (`ExpertPools`) of fixed size, plus a staging slot for misses, all
allocated at load, and use what the conversations have not needed yet
([below](#memory-lent-to-experts)). For eligible batches the GPU selects experts and the host checks them
against the current placement ([tuning](tuning.md#batches-with-a-partial-expert-pool)).

- **Uploads.** `ExpertUploads` gathers the pieces of the missing experts from the mapped file
  into a ring of 6 MB of pinned memory with up to four threads while the link copies the pieces
  that are ready, so the link does not wait for the gathering. If recording or waiting for an
  event fails, the helpers stop writing. The next upload waits for the stream to finish before
  reusing the ring.
- **Down matrices written anew.** Gemma 4 26B's come in a format that the card's products do not
  read, each with a factor of its own. An expert goes to its slot as the file stores it, and behind
  the copy, on the same stream, the card writes the matrix as Q8_0 with the factor in it
  (`DownRewriter`, `expert_down.cu`). The bytes are those that the processor's reference gives
  (`Dequant`, `Recode`). Each of the two streams that bring experts has memory for one stored matrix
  for this, taken when the layers are registered, before any memory is planned.
- **Experts in pinned memory.** Gathering takes the host's memory and processors, which the
  experts computed there need too. So `PinnedExperts` puts the experts into pinned host memory,
  from which the link takes them alone. It begins during the load, once the ways of a miss are
  timed, and goes on beside the rest of the load and the first requests: the start does not wait
  for it. Where the device can read locked pages of a mapped file, those are locked, which takes no
  memory. That is one call of about two seconds which holds the driver, so it waits until the load has
  brought its experts to the card. Elsewhere the experts are copied (19.5 GB for Qwen4 Q4_K_M), layer by layer: half of the
  processors fill ordinary memory, and one thread then has the driver pin it, a whole tensor at a
  time, since a copy to the card cannot go across two pinned stretches. Memory allocated by the
  driver would be pinned too, but at an eighth of the speed, and the driver does nothing else
  meanwhile. A host pins only what leaves
  room for everything the model still reads from its files and for an eighth of its memory. One
  that has less, or refuses, serves the remaining layers from the file as before.
  If locking fails partway through, shutdown retries only ranges still locked after cleanup.
- **Misses of a decode pass.** At load, `ExpertTrial` times CPU worker teams, for a whole row and
  for a single expert, and `HybridExperts` times uploads on the path the misses take. After
  pinning, it waits for the previous pass to finish reading the stage before timing uploads there again. In each
  layer the link brings some of the missing experts, which stay in the pool, while the processor
  computes the others and the card those it has. `MissShares` divides them so that both end
  together, by the measured times and by how long the shares have lately taken: a slow
  processor or a fast link moves experts to the card, without a setting.
- **Misses of a prompt pass.** A missed expert enters a resident slot when its expected future
  uses pay for the upload (`ExpertUses.admit`); other misses are staged on the GPU or run on the
  processor, whichever costs less (`ExpertSplit`). While the card computes a layer, the link
  already brings the experts that the next one lacks, the most used first, as far as the stage
  has room (`ExpertStage`). When the next layer's choices are known, only what is still missing
  is brought.
- **Ageing.** A use counts half after as many passes as a layer has experts per choice (32 for
  Qwen4, 16 for Qwen3 30B-A3B): a conversation returns to the experts of its last few dozen tokens.
- **Long prompts.** A prompt is read in passes of up to 4,096 tokens. Each pass goes through a
  layer in batches of 1,024 before the next layer starts, so a missing expert is uploaded
  once for the whole pass. Nearly every batch uses most experts of a layer: without this, a
  prompt uploads the same ones again every 1,024 tokens. Qwen4 keeps its four residual streams
  for all rows of such a pass, which takes about 200 MB of the card, room for 100 experts.
- **Background promotion.** Decode passes that used processor experts grant up to 20% of their
  time to upload hot experts on a copy stream. Expert heat and CPU trial results persist
  between runs. After three failed attempts, promotions stop. If the stream drains successfully,
  foreground uploads can reuse the unfinished slots. `--exact` streams every miss to the GPU in router order.

### Memory after expert placement

Before sizing a model the CUDA backend binds one work area to its cuBLAS handle on the
default stream. It uses [NVIDIA's recommended size](https://docs.nvidia.com/cuda/cublas/index.html#cublassetworkspace),
4 MiB below compute capability 9.0 and 32 MiB from 9.0 on. Free memory at placement
already excludes the block. If the allocation runs out of memory, binding zero bytes
still disables the library's default workspace. Exact mode has no cuBLAS handle.

The slots of a partial pool have fixed device addresses once the model is ready; serving changes
only slot contents and routing tables. The engine also reserves, at load, a workspace for KV growth,
sequence state and scratch, and binds it once before readiness. It leaves up to 128 MiB
for the driver, and 64 MiB more each time the driver refuses the block, up to 512 MiB: a
headless card granted a block that left 8 MiB free, a card that also drove a desktop
refused every block that left less than about 256 MiB. Ranges in it are reused only after
their release is synchronized. Strict checks reject any fresh device allocation while
serving. With cuBLAS the plan leaves a further 6 MiB of the scratch reserve outside the
block for [code loaded on first use](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html#large-memory-allocations).
Returning a lent slot makes its range available inside the block. Only memory outside
the block can hold a new module. The allowance is an estimate. When filling slots by use
under a cap, the engine counts the pages needed for each pool, the address tables of
resident layers and the workspace of a partial pool before spending the memory beside this allowance.

At load the engine also runs a tiled product that needs no extra device memory.
If a GEMM reports [allocation failure, execution failure or an unsupported operation](https://docs.nvidia.com/cuda/cublas/index.html#cublasstatus-t),
the engine synchronizes first. A device error there ends the operation. Otherwise this
kernel replaces just the refused product, using the same inputs and FP32 accumulation.
A library product overwrites its destination. Where the result belongs in a residual,
a separate addition from the existing temporary keeps a partial write from being added twice.

When a sequence grows, the engine first tries to fit old and new KV planes in the
reservation; failing that, it parks the written rows in host memory, frees the old planes and
retries. In normal serving it may then ask the driver for memory and warn once; strict checks
forbid that.

### Memory lent to experts

The workspace is as large as all conversations together may ever need, and most of the time most
of it is unused. It lends the unused part to the experts as further slots (`ExpertLending`): all
of it at load, filled with the next hottest experts, and later whatever stayed unused for 64
passes. What holds:

- **A loan is never an obstacle.** `ExpertWorkspace.take` chooses the place of a range as if
  nothing were lent, and the lent slots there are given back at once. So the workspace grants
  exactly what it would grant without experts in it, and what it counts as free includes what is
  lent. No admission and no context depends on a loan; only the size a cache starts with does
  (512 positions in place of 4,096). The driver is not asked for memory or given any.
- **The coldest experts go**, wherever they lie: the experts of the slots that are given back move
  over colder ones elsewhere, by a copy on the card.
- **A range changes hands only when nothing can still read or write an expert there:** the
  background copies into it have ended or were dropped, and the work given to the card has
  finished.
- **A layer never computes with a stale address.** An operand can grow while a layer's products
  are being given to the card. The layer then begins again (`ExpertLending.settled`), which is
  possible because its products write the result only after they have asked for all their memory.
  Slots that such a layer had claimed for experts on their way are given back first.
- **A step given to the card ahead ends with every range that changes its owner** (`DeviceBlocks.moved`),
  as with the driver's own allocations: its graph holds the addresses of operands, and would write
  into what has the place now. A pass that keeps its operands says nothing, so steps stay ahead.
  Where an operand grows within a step that is ahead, and takes experts away, the host's walk stops
  before it reads the router's choices, which that walk no longer has the device write, and the step
  is run again (`Foresight.decides`).
- **A failure while slots are given back** (a copy on the card) reaches the request that asked,
  and leaves no expert in memory that is no longer lent. If the wait fails, the workspace
  keeps the ranges lent until a later attempt finishes the wait.
- **No flutter:** only the least that was unused at any time in a stretch of 64 passes is lent
  again, so what a conversation takes for its next pages and what comes and goes within a round
  stay out of it. A new slot starts empty and is filled by the ordinary admission and promotion,
  whose cost is bounded.
- **A pool that has all its experts for now** is used as one that holds them to stay: the device
  chooses among them by a table of their places, and steps can be given to it ahead. The table is
  written anew when a place changes, and while an operand's growth takes an expert away within a
  layer, that layer begins again as above.

A cap on the expert cache counts lent slots too. Pools filled by use (`SCALLAMA_EXPERTS=upload`) and
exact ones (`--exact`) borrow in the same way; of those the experts used longest ago go first.

So beside a partial pool the context is a limit, and only positions in use cost speed. For that
four more things follow the use:

- **What a sequence keeps grows with it**: its cache starts at 512 positions (`SessionCache.Small`)
  instead of 4,096, and so does the block index of Qwen4 (`LayerMemory`). A prompt longer than that
  takes its room in one step. While every expert is on the card, a cache grows by 2,048 positions
  or an eighth at a time (`SessionRoom.BorrowStep`) where it doubles otherwise, and takes memory
  that is not lent before it sends an expert away (`DeviceMemory.keepingLent`). Once some are away
  that is not worth the copies. A cache of which less than a quarter is left when a slot is used
  again goes back to the size that fits, down to 512 positions. If restoring that shorter
  prefix fails, the session must start again from an empty cache. A growing index keeps its old
  keys until copying succeeds. A failed copy releases the new allocation.
- **Operands** that a long prompt made wide go back to what the last 64 passes asked of them, while
  an expert is away that could use the room.
- **The stage** for a prompt's misses, where it does not fit beside the reservations, stands in the
  workspace until a conversation needs the place, and comes back when there is room for it again. It
  goes only after the experts that were on their way there for the next layer have arrived or stopped.
- **A sequence that nobody continues** gives its memory up once the experts have lost as much time
  without it as giving it up costs (`IdleMemory`). What it would save them is the share of all uses
  that the hottest experts outside have, as many as would fit, times what a use costs that is served
  from the host, and in a pass of many rows never more than one upload of each. What it costs is the
  copy to host memory and back. Nobody knows whether a conversation goes on; this rule costs at most
  twice what knowing it would have cost. It goes to the store of
  [parked conversations](#parked-conversations), its states included, by the store's price rule
  (`Parking.pays`) but whether or not it came back before: a few pages after each pass, for a twentieth
  of the time of the passes, so that no answer waits for the copy. From there it comes back into any
  slot. Without a store, or where a copy to it does not pay, the rows in use of a cache in one piece
  wait on the host beside their slot, and the next turn finds them in a cache of the size that fits.
  If the usual allocation fails, the cache tries again with room for the saved rows alone,
  subject to its initial size. An index that already came back can wait on the host again
  so that the index and the cache both get the smaller allocation.
  Shared pages, and rows the host has no room for, go once reading them again would have cost no more.

**The context the engine chooses** beside a partial pool is the largest that all slots can have at
once in the memory there is without experts, less the scratch and a stage. Any more could not be
kept for all of them, and less would refuse prompts for nothing.

## Dense layers beyond the card

An oversized dense model puts a leading run of layers on the processor and the rest plus the
output projection on CUDA, with KV on each side and shared positions
([tuning](tuning.md#dense-layer-placement)). Host attention walks 64-position blocks in a
fixed reduction tree, so batching never changes sums. Prompt passes run streamed layers'
attention on the GPU over copied host KV. Host KV allocations check JVM heap, `MemAvailable`
and cgroup headroom first. When host RAM can hold the split but the JVM heap cannot, the
launcher starts the command once more with the heap the plan needs, at most three quarters of
the available host memory with the mapped processor weights counted, unless `SCALLAMA_HEAP`
sets the limit or the command has already restarted. Under automatic device Q8 the host cache
is native where that fits the heap at hand, else 8-bit; a restart asks for the 8-bit size.

For split linear attention, `DenseRecurrent` counts the live state and marks for every
slot on each device. A prediction layer adds two shared checkpoints, its weights, its
ring and its working buffers. A separate draft has one cache per slot. The two models
run in turn, so the larger workspace for each operand suffices (`DenseWorkspace`).

## The processor's vector module

`jdk.incubator.vector` speeds up CPU products and attention while keeping the scalar
summation order. It disables JDK 25's ahead-of-time cache, so the launcher enables it only for
`serve`, `chat` and `bench` on the CPU and for loads whose kernels need it ([tuning](tuning.md#cpu-vectors-and-the-jvm-start-up-cache)). Embedded
callers add `--add-modules=jdk.incubator.vector`; `VectorModule.demand` says so when a
placement needs it.

## Embedding the engine

A JVM program can run `Engine` directly with an `EngineOptions` value (`Requests.scala`);
the command line only fills it in. Fields that change behaviour include `stableBatching`,
`kvCacheType`, `prefixSharing`, `parkedBytes` (0, the default, keeps no parked store; `None`
lets the engine size it as `serve` does), `assistantModel`, `promptLookup`, `draftLength` and
`draftMinConfidence`. This API is pre-release and may still change.

Between passes the decoder counts the commands in its inbox. It processes at most
that many before giving active requests their next step, even if more commands arrive.

Text and sound callbacks run on the engine worker. A synchronous request that would
make a worker wait for itself, even through another engine, throws `IllegalStateException`.
A call to `close()` that would cause such a wait starts shutdown and leaves the worker to
release its model files on exit. Other callers wait for shutdown to finish.
An `InterruptedException` from a text, token or sound callback ends that request and
reaches its caller. Other requests keep running.
If a pass fails and the response budget cannot hold the last fragment of text, the
caller still receives the original refusal.

## GPT-OSS

GPT-OSS alternates 128-token windowed layers with global ones, uses YaRN, per-head attention
sinks, BF16 dense weights and MXFP4 experts (32 four-bit values and a scale in 17 bytes).
CPU and CUDA read MXFP4 directly. Chat templates emit typed pieces (`PromptEncoder`), so only
template pieces produce control tokens and user text stays literal.

### Reading a Harmony response

A marker is structural only when the model sampled that special token (`SampledText` spans
carried through streaming and results); text that spells a marker is content. A frame opens
with sampled `<|start|>` + `assistant`, `<|channel|>`, optional `<|constrain|>json` and
`<|message|>`; a recipient `to=functions.NAME` in the analysis or commentary channel makes a
call. If the request has tools, that includes a function that was not offered. A recipient in the final
channel or without a name is text of its channel.

| Input at end of body | Open function | Analysis / commentary / final | Following frame |
|---|---|---|---|
| Delivered special `call` | Emit call if args valid, else `CallEnd(false)` | End field | Resume at sampled start + assistant header |
| Delivered special `end` | `CallEnd(false)`; the body as reasoning in the analysis channel | End field | Resume at sampled start + assistant header |
| Delivered special `return` / `endoftext` | `CallEnd(false)` | End field | Ignore remainder |
| Ordinary spelling of marker | Append to arguments/code | Emit verbatim | Stay in current field |
| Consumed `call` stop | Emit call if args valid, else `CallEnd(false)` | Finish field | Response over |
| Other stop / stop string / limit / cancel | `CallEnd(false)` | Finish delivered text | Response over |

### Stream ownership

Each HTTP stream has one preallocated bounded ring (`OutputHandover`) between the engine
worker and the exchange's virtual thread. The worker publishes text with `SampledText` spans,
log probabilities or audio blocks; the exchange thread parses, formats JSON/SSE and writes.
The worker and the stream writer can add to the same response at the same time.
`ResponseMemory` counts both against one limit. Reservations are held until the writer closes
and the worker retires, with a shared 250 ms grace period for timeouts and cleanup.

Each request in a packed encoder pass keeps its own response memory claim. A refusal
releases the worker's claim before the caller sees the result. Cancellation during a
pass keeps the claim until the pass stops. The worker checks for cancellations before
retrying the remaining requests individually.
