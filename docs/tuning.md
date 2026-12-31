# What is tuned, and how

scallama measures the GPU and CPU at load and keeps adapting while it runs, instead of
hardcoding choices for one card. On a new device, `bin/scallama bench --model M` shows what
was chosen and measures throughput. The method for a fair speed check is in
[Checking sustained speed](testing.md#checking-sustained-speed).

Environment variables override these choices. None of them is needed for speed, except the two
[switches that are not yet the engine's choice](#switches-that-are-not-yet-the-engines-choice).

## Measured when a model is loaded

This applies to the default fast CUDA mode. `--exact` fixes the reduction order and skips
calibration, FP16 weight caching and power-limit sampling.

A measurement needs memory of its own for a moment. Where the card has none to spare beside the
model, the engine says so at startup and serves with the routes that need no measurement; nothing
of it is kept, so a start with more room measures. No layer and no context gives way to a
measurement (`cuda/Trials.scala`, `Trials.optional`).

A report (`bench`) times a saved product with its existing tile deal or with the ordinary grid
if it has none. A first load can still fill missing measurements. During the benchmark, power
observations and live comparisons apply only to that run. The benchmark also leaves a saved split
between the processor and the card in place.

For product comparisons the engine runs each variant once to warm it, then times four
rounds in forward, reverse, forward and reverse order. Attention block shapes and wide
attention routes use one forward and one reverse round. This gives each variant the same
average position as [power or heat changes the clock](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlFieldValueEnums.html).
The [host timer](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#using-cpu-timers)
includes launches and waits for completion. It [synchronizes the context](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__CTX.html)
before and after each run, so other streams in the context can affect the time.

Each time is the median of the runs. One variant clearly beats another if its lead exceeds
the sum of their median absolute deviations. Choose the first variant in a fixed order that
none clearly beats.
For single rows this favors fewer warps and then the ordinary layout. For several rows the
order is ordinary rows, stacks, then tiles. The batch and attention plans favor the preceding size's
route within 5% or within the observed scatter. A challenger must clear both thresholds on its own.
Likewise a tile deal must both beat the grid outside the scatter and save at least 3%.

The ways of attention are timed differently. Each has three runs in a row, of which the best
counts. For a single row the median of runs in turn could not tell two ways apart.

| What | Where | How |
|---|---|---|
| Batch product route (row-wise integer, tensor-core tiles, larger tiles, or FP16 cuBLAS) | `cuda/Calibration.scala`, `cuda/Products.scala` | Times the routes at up to 14 batch sizes (12–1,024 rows) per weight shape and drops a route that falls far behind, rotating over distinct weights to avoid cache hits. Plans cover cached FP16 weights, single-batch decode and multi-batch decode. |
| Larger tiles in parts | `cuda/TileSplit.scala`, `Products.calibrate` | For Q4_K and Q5_K products in tiles of 128 inputs whose tiles are no multiple of the blocks the card runs at a time: times the grid against the two deals reckoned fastest (the tiles of the last weight rows in 2–8 parts of the columns) for each tile count that uses the 128-input kernel, and keeps a deal at least 3% faster. A trial at 192 rows uses two tiles of 96 and makes no choice. Not for a split model or an encoder. |
| Blocks of Q8_0 products (9 rows and more) | `cuda/Q8TileShapes.scala` | Reckons for each product and number of rows the shape of the blocks that is done first: how tall, how many tiles of inputs, how many warps bring weights and inputs. From the card's multiprocessors and the shared memory it allows a block; its few constants are from thousands of timed shapes on an RTX 4080 SUPER, checked on an RTX PRO 4000 Blackwell. The route table above times what it chose. |
| Few-row products (1–8, 16, 32 rows) | `cuda/RowSharing.scala`, `RowProducts.calibrate` | Times warps per weight row (1–16), tensor-core tiles, stacked rows (pre-Ampere 4/6-bit) and multi-row FP16 kernels (`matmul_f16_rows_nK`). Tile trials hold up to 2 MiB of weights per multiprocessor to match the real grid. One pass gives a capped rules profile (for throttled cards) and a full measured profile. |
| L2 cache size | `cuda/Trials.scala` | Reads 8–256 MiB buffers twice to find where cache hits stop. |
| Resident FP16 decoded weights | `Products.calibrate`, `cuda/DecodedWeights.scala` | Keeps every FP16 copy that pays off if it fits in spare VRAM; otherwise ranks shapes by batch time saved per byte. |
| Encoder projections and attention | `cuda/Products.scala`, `cuda/EncoderAttention.scala`, `cuda/CudaEncoderOps.scala` | FP16 row kernels against cuBLAS, and grouped tensor-core attention (widths 32–128, SM ≥ 8.0) against portable FP32. Short single requests also compare routes end to end (`tools/measure/embed.sh --attention`). |
| FP16 KV attention route | `cuda/AttentionPlan.scala`, `Attention.calibrate` | Per head shape, warms each way (row by row, batched cuBLAS, fused kernel) for 30 ms, then times 1–1,024 rows at reaches up to 16,384 positions (the best of three runs in a row, at least 5% hysteresis). For one row, the fused kernel is kept unless another way is more than 5% faster. Where the fused kernel can have blocks of tiles of rows of one query head, the most rows are timed in the usual blocks, in blocks of 4 and of 12 tiles of one head and in blocks of the usual rows with fewer heads (four warps) at 1,024, 4,096 and 8,192 positions (two timed runs), and from each of these positions on the usual shape is kept unless clearly beaten by more than 5%; under a window that cuts only the last of them differs from the usual block. For heads 256 wide, on compute capability 8.0 or later, batches of 32 rows or more have two 16-row kernels beside the 8-row one, one on a float16 cache and one that reads the keys of a Q8 cache as stored (`cuda/WideBatch.scala`); they are timed against it at the most rows and up to 8,192 positions (two timed runs), whole and in slices, and the usual route is kept unless clearly beaten by more than 5%. |

Exact dense attention uses eight bytes per visible score and chunks queries within a 256 MiB
budget. A non-finite scaled dot product makes that head recompute in wider precision. Qwen4's
[selected blocks](limitations.md#extreme-values-in-selected-block-attention) use their own
FP32 reduction and retry affected heads in FP64.

The NemoChonk CUDA attention module (`cuda/NemoAttention.scala`) uses the usual FP16
attention plan while all visible positions fit. For 16 heads of width 256 sharing
up to 2,048 selected positions it then uses FP32 tiles. The four 128-wide index
heads keep FP32 keys and recompute uncertain choices in double. `--exact` uses
double throughout selection and the attention reductions.

### Expert selection

The router is FP32 on the unrounded input: a cuBLAS FP32 product for batches, row kernels for
short inputs. `SCALLAMA_PRODUCTS=rows` forces the row kernel here too; other product overrides
leave the router alone. A different summing order can still flip a close choice
([router comparisons](model-validation.md#qwen4)).

### FP16 product buffers

The engine warms the cuBLAS handle and a fallback kernel before placement. A refused
product can be slower and have a different reduction order. The first refusal of each
status reports the input precision and dimensions. Exact mode uses neither route.
With `SCALLAMA_PROFILE=1`, a change in free device memory across a library call
reports the shape and both readings in bytes. The operands are already allocated.
The readings include other activity on the card and miss memory freed within the call.

For cuBLAS with FP16 inputs, weights and activations are clamped to ±65,504 (NaN kept), so a
large finite weight times a zero input stays safe. `--exact` keeps the original weight.

### Packed Q4_K and Q6_K rows

Up to eight inputs: the Q4_K row kernel reads the scales and offsets of 64 weights from one
16-byte header; Q6_K subtracts 32 inside the packed word before the signed dot product. Dense
16-bit row products with 2–8 inputs let each warp handle two weight rows at once (half the
input reads) and stream one-use weight words with `ld.global.cs`. Outputs stay bit-identical to
the single-row body.

### Q2_K and Q3_K on CUDA

The weights stay in their GGUF blocks (84 and 110 bytes per 256 weights). Integer row kernels
take up to eight inputs; larger batches can use cuBLAS on decoded FP16. There are no integer
tensor tiles for these formats.

NemoChonk uses FP32 inputs for both expert products. When both matrices have a kernel
in `KernelRows.PairFormats`, `expert_pairs.cu` takes one or two inputs at once. The up and
down matrices can have different formats, such as MXFP4 and Q2_K. With a partial cache,
`--exact` runs both products of a missing expert before reusing its slot.

### IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS and NVFP4 on CUDA

Files named Q4_K_M hold these too. The weights stay in their GGUF blocks (18 bytes per 32 weights,
136 per 256, 36 per 64, and 56, 66, 74, 82, 98 or 110 bytes per 256 weights for IQ1_M and the IQ2
and IQ3 formats) and are multiplied by the same kinds of kernels as Q4_K: rows, tiles for a few rows
and for batches, experts, 8-bit and 16-bit inputs. Two kinds are missing: the pairs of dense rows that `--exact` has
for Q4_K, and the stacked rows for cards without tensor cores. The kernels of the codebook formats
(IQ1_M, IQ2 and IQ3) look their points up on the card. An NVFP4 matrix has its factor in front of it
on the card.

These kernels are compiled in two groups, IQ4_NL with IQ4_XS and NVFP4, and the codebook formats. A
model waits at its first start only for a group that it has weights in; a split dense model's
draft, timed at the load, waits only for its own groups.

### Gemma 4 12B on CUDA

The dense 48-layer Gemma 4 carries small rounding errors far. When all its quantized matrices
are Q4_K, Q6_K, Q4_0, Q8_0, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS or NVFP4
(QAT and Q8_0 builds, and the bundled Q8_0 assistant), the row kernels take 16-bit signed inputs.
Other mixes (for example with Q5_K) keep 8-bit inputs.
On SM 8.0+ a few rows can use integer tensor cores; larger batches compare rows, cuBLAS and
`half-tiles` (packed Q4_K times FP16 inputs in 128-row tiles, no decoded copy). A forced tile
format that cannot run falls back to cuBLAS, then rows.

### Flint, Qwen4, Qwen3.5 MoE, LFM2.5 and Gemma 4 MoE experts on CUDA

For Flint, Qwen4, LFM2.5, Qwen3.5 with experts (`qwen3.6:35b`) and Gemma 4 with routed experts
(`gemma4:26b`), small rounding differences can move experts. The mixer, dense rows and expert rows
therefore use a signed 16-bit input code per value, with a scale and sum per group of 32. This
doubles the quantized input scratch (`kernels.codeBytes = 2`); the file and KV cache are unchanged.
Routers still see the input before quantization.

Which formats have such readers (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS and NVFP4
have them everywhere):

- **Flint**: Q4_K and Q6_K routed experts; dense rows cover Q4_K, Q6_K, Q4_0 and Q8_0, and
  the IQ and NVFP4 formats above have readers too. Fast CUDA refuses a Flint file with another
  format, and refuses a separate `--draft`, because
  [8-bit rounding changed a clear first choice](model-validation.md#flint-11).
  Use `--exact` or omit the draft. Scala callers load Flint through `Engine.load`; a generic
  `CudaBackend()` refuses it.
- **Qwen4**: Q4_K, Q5_K, Q6_K or Q8_0 experts; the same and Q4_0 dense. The Q5_K readers and the
  Q8_0 expert readers come in where the file has such matrices. Dense Q5_K beside experts in IQ1 to
  IQ4 formats ran in [published files](model-validation.md#qwen4-files-with-iq1-iq2-and-iq3-experts);
  Q5_K and Q8_0 experts are tested on made-up layers only. One matrix in another format (Q2_K, Q3_K, Q2_0) keeps
  the whole file at 8-bit inputs. The format on the card counts: Q5_0 matrices, and expert down matrices
  that the card rewrites, are Q8_0 there. Only `--draft on` can change that choice for the
  [prediction layer](server-reference.md#qwen4-prediction). In some NVFP4 files its experts
  are BF16, and the whole model then runs with 8-bit inputs. Automatic selection skips
  a layer that would require new readers. Wide dense tiles and
  `Products.rowsThrough` (wide integer tiles through 96 inputs; on a card before compute capability 8.0,
  which has no such tiles, wide integer rows) cover Q4_K, Q4_0 and Q6_K. Without it a short prompt on a
  Quadro RTX 6000 took float16 products and moved Qwen4's prediction by up to KL 0.44.
- **LFM2.5, Qwen3.5 and Gemma 4 with routed experts**: add Q5_K, and Q8_0 experts (including `ffn_down_exps.weight`
  rewritten to Q8_0 by the card where its products cannot read the original, `DownRewrite`). A file with experts
  in another format (for example Q4_0, Q3_K or MXFP4) runs without 16-bit inputs. Only the layers that
  run count: the experts of an unused prediction layer may have any format (Q4_0 in some Ornith 1.5 35B files).

For Qwen4, LFM2.5 and routed Gemma 4, a separate draft keeps 8-bit codes, so adding `--draft` can change
the target's answers. The bundled prediction block or assistant uses the target's codes.

The passes that check a prediction layer's proposals read the weights once for
two or three rows, in the way chosen for one row, and attend row by row, so their logits are those of
plain steps to the bit. Float16 and bfloat16 weights
are read once for each row there.

On SM 8.0+ the integer tensor cores multiply the high (signed) and low (unsigned) bytes
separately and combine them as `high × 256 + low` before scaling. Grouped wide expert tiles need
column counts that are multiples of 32 and of the format's block. A Qwen4 shared expert's gate,
add and residual update run as one kernel.

Below compute capability 8.0 these models still use 16-bit inputs, without `tensor.cu` and
`rows_stacked.cu`: 16-bit dense and expert row kernels (`dp2a` on SM 6.1–7.5, scalar below)
for 1–8 rows, and for larger batches 16-bit rows or FP16 cuBLAS. Throughput there is unmeasured
for Flint and routed Gemma 4.

With a partial expert pool, experts served by the processor keep Float32 activations (the
processor has no 16-bit integer path). With 8-bit expert inputs the trial also tries Q8 and
prefers Float32 within 10% of the fastest. Placement is a separate decision: in a decode pass the
processor and the link share the missing experts of a layer so that both end together
(`MissShares`); for a prompt the engine compares computing the missing rows on the processor with
uploading each missing expert once.
`SCALLAMA_EXPERTS=cpu` forces host placement; `float`, `q8` and `q8-32` pick host arithmetic
for comparisons (forcing Q8 can change the answer); `upload` brings missing weights to the card.

### Stable batching & single-row kernels

- With `--stable-batching` on eligible dense causal CUDA models (private FP16 KV, no draft),
  Q4_K and Q6_K single-row products use FP64-accumulated layouts whose output does not depend on warp
  count (`Q4KSingletonRowsSuite`, `Q6KSingletonRowsSuite`), and prefill uses fixed power-of-two
  blocks ([Stable batching](server-reference.md#stable-batching)).
- On a single fast CUDA slot with private native KV (no experts, recurrent state, draft model or stable
  batching), prefill pass boundaries are recorded, so a changed
  tail resumes from the last full boundary.

For up to eight input rows, the engine measures integer products at one, two, three, four
and eight rows. Five to seven rows use the choice for eight (`cuda/RowSharing.scala`).

### When to discard a trial

A load trial times work between [CUDA context synchronizations](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html).
Outside that interval, the engine takes a reading before and after each comparison.
It repeats a disturbed comparison once, including the untimed first run. If both attempts
fail, the engine names the trial and says why it did not save a result. A previous
plan can still serve. Otherwise the defaults last for this load and the next start
tries again. A batch trial cannot price a missing row plan. A split comparison
cannot save a decision based on missing product or attention timings. Other completed
choices still count (`cuda/Trials.scala`, `backend/TrialConditions.scala`).

- [NVML device queries](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html)
  give the compute process count and current [SM and memory clocks](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceEnums.html).
  With our CUDA context already open, two entries or an overflowing process list are
  enough to reject a trial. A second context can be idle. A graphics-only client may be invisible.
  A change in either clock rejects an absolute rate, such as the time to decode weights or
  upload a layer. A comparison run equally often in both orders allows the clock to move.
  So do the ways of attention, which are timed one after the other and only compared.
  It still checks repeated times and competing work. Equal endpoints can miss a change
  in between. Unsupported queries leave the other checks in force (`cuda/PowerLimit.scala`).
- [The JVM processor count](https://docs.oracle.com/en/java/javase/25/docs/api/java.base/java/lang/Runtime.html#availableProcessors())
  must stay the same. One processor is enough. Where Linux supplies [scheduler statistics](https://docs.kernel.org/scheduler/sched-stats.html),
  the second field of `/proc/thread-self/schedstat` measures time waiting on the run queue.
  Reject waits over a tenth of elapsed time. This sees the timing thread, not all workers.
- In a balanced comparison, reject a nonpositive median or a median absolute deviation
  over 20% of it. For a minimum of several runs or a cache probe, reject an upper middle
  sample over 1.5 times the minimum. The cutoffs are policies to test on cards. Consistently
  slow runs can still pass. In particular, these tests cannot identify the cause of jitter.
- Live comparisons discard interrupted or inconsistent A/B/B/A blocks.
  Short encoder passes retry a disturbed series once.
  The live state and power watchers check for other compute processes. Neither requires
  a fixed clock. Each interruption of a live comparison uses one of its eight attempts.

A comparison can add six NVML calls and two scheduler reads. Per candidate, the timer
primes once and synchronizes nine times for four timed runs, seven times for the three of
an attention way, or five times for two block runs. A retry repeats the prime and
timings, without repeating the 30 ms warm-up. These are upper bounds before pruning,
excluding warm-up and primes (`cuda/Trials.scala`, `cuda/AttentionPlan.scala`).

| Trial | Timed runs | With every comparison retried |
|---|---:|---:|
| Narrow attention, 1,024 rows and 16,384 positions | 258 | 516 |
| Wide attention at the same size, five block choices | 244 | 488 |
| Integer rows, five single-row choices and four tile widths | 196 | 392 |
| One floating-point threshold series | 32 | 64 |
| Batch product with decoding and eight tile deals | 324 | 648 |
| Wide expert batches with five half-precision plans | 152 | 304 |
| Cache probe, eleven sizes | 132 reads | 264 reads |

There are 31 attention cells and at most 78 candidates at that size, and each candidate
counts as a comparison of its own. With up to 12 narrow block choices the timer
synchronizes 606 times, with up to 486 NVML calls. Retrying every comparison doubles
both counts. Extra single-row
layouts can bring integer rows to 220 runs. FP16 can have two threshold series.

Larger tiles reuse one occupancy query per kernel. A refused cache probe assumes
256 MiB for the rest of the load. A disturbed processor search can repeat once
without preparing the weights again. Expert trials fall back to one worker.

## Measured while running

| What | Where | How |
|---|---|---|
| Shared-pass prompt chunk | `SharedPass.sharedBatch` | Aims at ~0.25 s per prompt pass while other requests decode. |
| Qwen4 prediction | `LoadParts`, `Predicting`, `NextToken` | On CUDA a request that runs alone can check one proposal at a time. The context is chosen as without the layer, which loads if the first positions fit beside every expert, and rests while an expert is away. `DraftLength` compares expected tokens per second with and without the proposal. The private cache and index grow on demand and give way under pressure ([requirements](server-reference.md#qwen4-prediction)). |
| Burst length of a Gemma 4 assistant, a Qwen3.5 prediction layer or, with several slots, a draft model | `DraftLength.scala`, `Drafting.propose` | Maximizes expected tokens per second from smoothed per-position acceptance and timed rounds, up to `--draft-length` (default 5) and, for a prediction layer, two. No burst where none pays. A burst that ends early because the draft is not sure enough counts as one whose next token was not kept. Muse Glimmer's DFlash2 drafts a block at once: lengths of 0, 1, 2, 4, 8 and 15 are timed, the longest first, and old acceptance fades with every round. Inkling 2 Mini's DSpark times 0, 1, 2, 4 and 7 proposals for a single request. Its serial head and any extra time to replay rows past the last checkpoint count against the draft. Both block drafters take six plain timings and refresh the plain time every 64 choices while drafting. When ordinary steps win, the next trial waits at least 32 choices, longer if the estimated loss exceeds one plain step per hundred choices. |
| Power and heat throttling | `cuda/PowerLimit.scala` | Samples NVML clock-event reasons at 10 Hz during single-request work. A saved result starts the next process capped or wide. |
| Live profile comparison (2–8 requests) | `cuda/CardState.scala`, `cuda/Comparing.scala`, `cuda/Adaptive.scala` | Tracks card state over 10 s windows and runs 2 s A/B/B/A blocks between the capped and measured profiles; keeps a winner after 30 s (60 s for heat) with its comparison basis (kernel sources, compiler, calibrated sets), so another build compares again. Off under `--exact`, `--stable-batching` and explicit overrides. |

## Derived from the device

| What | Where | How |
|---|---|---|
| Integer tensor cores | `Driver.hasIntegerTensorCores`, `Kernels.tiled` | Used where the kernels are compiled for compute capability 8.0 or later (`tensor.cu` is a separate module so older cards compile). |
| Attention slicing and occupancy | `Attention.fusedBlock`, `Attention.fusedSlices`, `Kernels.q8Slices` | From SM count, registers and `cuOccupancyMaxActiveBlocksPerMultiprocessor`, to fill whole waves. |
| Shared KV pages and slabs | `PrefixSharing.choose`, `KvSlabs`, `PagePool.Fraction` | On by default with several slots for text models whose layers all attend to the whole context (Q8 too), without a draft model or an assistant. Slabs aim at driver-granule waste ≤ 3%; idle slabs up to 1/8 of free VRAM. |
| Copies of shared prefixes | `PrefixForks.chosen`, `Fork.possible` | On by default for multi-slot models with recurrent state, which have no shared pages. A slot copies another's rows up to a marked state: 0.9 ms at 8,000 tokens of `qwen4:35b-a3b` on an RTX 4080. |
| Memory fit before compiling | `DeviceNeeds`, `Footprint`, `cuda/Fits.scala` | Lower-bounds weights, scratch and initial KV; refuses with the largest context that the estimate lets through. |
| Decoded-weight and KV budgets | `DecodedWeights`, `Engine.cacheBudget` | Decoded FP16 weights take at most half of free VRAM and give it back under pressure. |
| Image matrices as stored | `StoredProducts` | For the encoder of Muse Glimmer 1.5: Q4_1 is read as Q4_0 and an offset a block, exactly. 2.34 GB with buffers instead of 4.59 GB in half precision on an RTX A4000; a picture of 391 positions takes 0.36 s instead of 0.29 s there. |
| Vision weights beside experts | `WeightLoader.imageProduct`, `CudaBackend.imageStage` | If image matrices do not fit beside a full expert pool, they share one device buffer. |
| Qwen image workspace | `ImageWorkspace`, `CacheStorage`, `VisionTransformer` | Sized per picture; text requests can reclaim it. |
| MoE residency, CPU trial and promotions | `ExpertPools.partial`, `ExpertTrial`, `ExpertUses`, `MissShares`, `ExpertSplit`, `ExpertPromotions` | All experts resident if they fit with initial KV and a 1.5 GiB scratch margin; otherwise a partial pool, a timed CPU team and timed uploads, which share the misses of a decode pass ([design.md](design.md#experts-beyond-the-card)), and up to 20% of decode time for background promotions. Experts also borrow what the conversations' reservation does not use, and it is lent again after 64 passes unused ([design.md](design.md#memory-lent-to-experts)). |
| Bundled draft or assistant | `PairedDecoder`, `Speculation.fits`, `DraftHint.line`, `BlockDraft` | A bundled draft or assistant is used when free VRAM is ≥ 4× its file (`Speculation.fits`). Muse Glimmer's DFlash2 needs 2× its file beside the scratch, shortens no context, and is the first to give its memory back (`LoadParts.blockAsComes`). Inkling 2 Mini's DSpark needs its initial 0.75 GB and cache to leave room for the context and all experts on the card, shortens no context, and gives its memory back first. With several slots an ordinary draft needs `--draft on`, as it takes a cache for each. The engine suggests a separate draft only after a measured win. |
| Prediction layer of a dense Qwen | `PredictionLayer`, `LoadParts.Decoder.loadPrediction` | Used when free VRAM is ≥ 4× what it takes: its weights, a cache of the last 8,192 rows, two copies of the recurrent state, and scratch for 256 rows. Given back for good at the first shortage that idle scratch, decoded weights, idle histories and an unused slot do not cover; a growing cache takes a smaller step or the way through host memory first. |

### Comparing a separate draft

For a check of `k` proposals, let `a[i]` be the chance of accepting proposal `i`
given acceptance of all earlier ones. The chance of keeping at least `i` is
`p[i] = a[1] × … × a[i]`. Sum these probabilities for the expected length of the
accepted prefix. Away from the end of the answer, a shared check or a split
draft also gives a correction on rejection or a bonus on full acceptance.
It therefore delivers `1 + sum(p[1..k])` tokens on average. A resident draft
with one slot saves the next logits after full acceptance and emits no bonus
there (`SpeculativeGenerator`). For that path subtract `p[k]`.

For one request compare expected round time divided by expected tokens delivered
with the baseline time per token. Round time includes catching up the draft,
its sequential steps, a target pass over the proposals and any pending input,
and sampling and rewinding. With several requests add their expected token counts
and time the shared pass (`DraftLength`). Average over the widths actually checked,
including rounds that propose nothing. With a fixed width, equal draft steps of
time `D`, a check of time `V` and remaining work `H`, a gain requires
`k × D + V + H < expected tokens × baseline time per token`. Headers give file
sizes and tensor shapes. They cannot give acceptance, the widths reached, cache
traffic, placement or the time for the rows together. No fixed fraction of the
target file decides this inequality.

The extra comparison in `bench --draft MODEL` measures the change from loading the
target alone. That includes prompt lookup where available. A plain round inside a
drafted run has already paid for the second model's placement, cache and any work
to keep its prefix current. It cannot measure this difference.

`DraftTrial` warms each load and times two greedy requests of up to 96 tokens each.
The rates are total completion tokens divided by total wall time for the requests.
All four loads must give answers of equal length. The words can differ at a near tie, because
a pass that checks more tokens rounds differently. With `--exact` they have to agree too.
Each load needs at least 32 rounds, a minimum like `DraftLength.PairTrial` to limit
the effect of a few passes. No round count guarantees a result. The two rates on
each side must be within 20% (`Comparison.disturbedPair`). Compare adjacent loads
in both orders. A gain or loss must exceed both 5% and the larger relative spread
on either side in both orders. Report the smaller change. These margins are a
decision rule, not a statistical confidence interval. Remeasuring a pair retires
its previous result after the first successful baseline.

## Constants, and why they stay

| Constant | Value | Reason |
|---|---|---|
| `RowsPerBlock`, `MaxRowsPerPass` | 8, 8 | Row-wise integer kernels have entry points for 1–8 rows. |
| `TileRows`, `TileInputs`, `LaidInputs`, `MaxTileRows` | 128, 32/64, 32–128, 32 | Shared-memory and register shapes of the integer tile kernels. |
| `Q8Pages::AT_HAND`, `STEP` (kv_q8_pages.cuh); `CHUNK` (attention.cu); `Q8_POSITION_CHUNK` (kv_q8_paged.cu) | 32, 30, 32, 64 | Page-address cache and attention chunk bounds. |
| `WideBatch.MinRows`, `Warps`, `MaxWaveSlices`, `MinWavePositionsPerSlice` | 32, 8, 5, 1,024 | Least rows of a batch for the 16-row attention kernels on heads 256 wide, warps of a block, most slices of the context and least positions of a slice. |
| `gemmMinBatch`, `DefaultBatch`, `MaxLogitRows` | 9, 1,024, 32 | Row-wise cutoff, default pass rows, logit rows at once. |
| `SharedPass.Seconds`, `ScoreBudgetBytes`, `ScratchReserve` | 0.25 s, 256 MiB, 1.5 GiB | Latency policy, attention score cap, MoE scratch margin. |
| `LoadParts.LargerPass`, `ExpertCache.Spare` | 2,048, 256 MiB | Larger passes for a mixture of experts that fits whole with this margin beside the scratch reserve (3 to 9% faster long prompts). |
| `Trials.Warming`, `Trials.Runs`, `Calibration.BetweenPasses` | 30 ms, 4, 30 µs | Clock warm-up, trial repeats, graph-break penalty for small cuBLAS calls. |
| `RowSharing.MostWhenThrottled`, `TilesFrom` | 2, 4 | Capped rules profile for throttled cards (a preset debt in `TODO.md`). |
| `PinnedPages.ReserveShare`, `ParkedStore.Rows` | 1/8 host RAM, 64 | Host memory kept unpinned; parked page size. |
| `Parking.ReservedShare`, `IdleMemory.Share` | 1/5, 1/20 | Part of the time of passes that may go to pinning host memory ahead for conversations with recurrent state while passes only read prompts; the same beside answers, and for the copies of idle conversations. |
| `ParkedStore.Ends` | 65,536 | Ends of prompts remembered to tell a conversation that came back from a prompt asked once. |
| `Parking.Returns` | 3 | How often a parked page is taken to come back when the cost of parking it is weighed against reading it again. |
| `StatefulParking.Seldom` | 1/8 | How often a conversation of a model with recurrent state that never came back is taken to do so, when its parking is weighed the first time it loses its slot. |
| `Job.LeastGain` | 256 | Fewest prompt tokens that a mark, a wait for another reader, or a parked state of a model with recurrent state has to save. |
| `Parking.Runs` | 4 | Last runs of each time that parking is weighed by (memory for a page, copy out, copy back, a pass that read a page of a prompt or more), of which the least for a page counts. |
| `Parking.MeasuredSeconds` | 10 | How often at most one page is parked where parking does not pay, to measure its times again. |

## Kept between runs

Caches live in `${SCALLAMA_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/scallama}` (an empty
`SCALLAMA_CACHE_DIR` turns persistence off) and can be deleted at any time (`cuda/FileStore.scala`):

| Folder | Contents | Scoped by |
|---|---|---|
| `kernels/` | Compiled CUBIN or PTX | Kernel source, target, NVRTC version, code form |
| `draft-headers/` | Vocabulary fingerprint and model description | File identity of every part |
| `draft-pairs/` | Latest comparison with each named draft, including losses | Build, models, device, settings and the layout on each side |
| `measured/` | Product, grouped expert, attention, row-sharing, power-limit and live comparison records | GPU name/UUID, driver, arch, NVRTC/cuBLAS versions, kernel sources, shapes |
| `expert-cpu/`, `expert-heat/` | CPU expert kernel/team and MoE residency heat | Checkpoint identity, CPU/cgroup/JVM/SIMD, GPU identity |
| `jvm/` | JDK 25 AOT start-up cache (recorded by `bench`, `serve`, or a `chat` of ≥ 5 s) | JVM, build jars, heap size |
| `vector/` | Record that a load needs `jdk.incubator.vector` (1 h, `SCALLAMA_VECTOR_TTL_MINUTES`) | Model, slots, context, backend, `--gpu`, `CUDA_VISIBLE_DEVICES`, heap size |

Product timings are kept separately for FP16 and Q8 KV and per cuBLAS version. For decoder
measurements, `KernelCache.trialSources` uses the modules built for the trials, including
`kv_q8.cu` and the builds of `experts.cu` where used. It includes the expanded local headers,
target, [NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html) version and options, toolkit
include directory and the code form the driver accepted. Defines that only add entry points
to `kernels.cu` or `tensor.cu` leave the other formats' measurements usable.

Both cache keys use the full source. Even a comment edit can cause a new measurement.

On upgrading to 0.4.1 the old files stay in place. The new key gives the decoder a fresh
measurement on its next start. The engine ignores old overrides for row and batch products
and old choices for shared Q8 pages. The encoder also uses the new device key alongside
its compiled images.

### When a result expires

The following checks run at load. The engine does not poll for a new driver or rebuild a
running model when its CPU allocation or power setting changes. A later start can find
an older record again if its conditions return.

| Change | What still applies | What is checked again |
|---|---|---|
| Card, driver API or reported driver build | Compiled images still use their own compatibility keys. Expert use counts follow the weights. | CUDA timing records, power observations and split timings depend on the card identity. Missing UUID leaves product and power records in memory only. |
| [Enforced power limit](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html) | Kernel binaries, JVM caches, weight identities and use counts | The enforced limit in mW, including the default, now enters the timing key. Missing and known limits differ. Two unreported limits cannot be distinguished. Heat and momentary clock speeds do not enter the key. |
| Processor count or cgroup quota | The same non-timing records | Recheck all timing records under the new key. Host trials additionally check processor identity and affinity. This conservative policy can repeat GPU-only timings. |
| [Free device memory](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html) or host room | Keep valid shape timings, including separate cached and fresh product costs. Never key a timing by a fluctuating byte count. | Recompute placement, context, eligible layouts, scratch and pinned copies. Retime expert batches if the sample count changes. A missing overlap check cannot save an empty plan. |

A new timing key has the same run count as a cold calibration for the affected shapes.
Retrying the split placement check adds ten completed target passes.
Retrying its two-request test adds one setup batch and five pairs of a batch and two
single passes. Both checks discard the warm-up pair and run two pairs in each order.
If a draft or a placement decision also needs
the absolute time, the clock must hold steady. A failed overlap check keeps the
processor prefix without saving a winner. The split checks each product and transfer
rate separately and retries a disturbed rate once. Disturbed timings, rejected processor curves and missing
pinned memory prevent saving decisions that depend on them, even after clean target
passes. Draft steps and verification widths have their own checks and one retry each.

### The first start: compiling the kernels

- NVRTC builds and caches CUBIN for a card it targets directly; otherwise PTX for the highest
  compatible target, which the driver translates. A compiler newer than the driver's CUDA major
  version is skipped.
- From compute capability 6.1 the integer row kernels use
  [signed DP4A](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions-dp4a);
  older targets use scalar code with the same wraparound.
- Modules compile in parallel, one thread per available CPU.

### CPU vectors and the JVM start-up cache

On JDK 25, loading `jdk.incubator.vector` disables the JVM's ahead-of-time cache, so
`bin/scallama` chooses on each start:

- With `--backend cpu`, `serve`, `chat` and `bench` use vectors when the JDK has the module; a
  one-shot `run` or `embed` keeps the cache.
- An encoder server that finds no CUDA device can restart once with the module before loading.
- Loads that need vectors (dense splits, host expert kernels) write a hint to `vector/` and exit
  with status 75; the launcher restarts once with the module. A dense split that also needs a
  larger JVM heap asks for that in the same restart.

`SCALLAMA_VECTOR=1` asks for vectors, `SCALLAMA_VECTOR=0` forbids them.
`SCALLAMA_AOT=0` disables the cache; an explicit `SCALLAMA_AOT=warm` / `use` pair of CPU
benchmarks runs without optional vectors.

## Naming a kernel instead

These variables override the automatic choice for one process (`CudaBackend` takes matching
constructor parameters). Switches that only time the work or serve the tests are in
[testing.md](testing.md#timing-and-the-start-script):

| Variable | Values | What it does |
|---|---|---|
| `SCALLAMA_PRODUCTS` | `rows`, `tiles`, `larger-tiles`, `half-tiles`, `float16` | Force the batch product route (≥ 9 rows); skips its calibration, not that of a few rows. |
| `SCALLAMA_ATTENTION` | `rows`, `products`, `kernel` | Force the attention route where supported. |
| `SCALLAMA_PAGED_ATTENTION` | `gather`, `direct` | Shared-page read route for CUDA decode. |
| `SCALLAMA_PAGED_PREPARE` | `per-slot`, `batched` | Paged text preparation; the default batches writes spanning at least three page fragments. |
| `SCALLAMA_Q8_ATTENTION` | `positions`, `key-heads` | Q8 decode kernel: per position, or shared per key head (default for widths 64–512). |
| `SCALLAMA_FIRST_POSITIONS` | integer | Initial KV allocation in positions (default 4,096; 512 where experts borrow unused conversation memory). The layers that a split model keeps in host memory start smaller, with room for one batch. |
| `SCALLAMA_EXPERTS` | `cpu`, `upload`, `float`, `q8`, `q8-32` | MoE miss placement (`cpu`, `upload`) or CPU arithmetic (`float`, `q8`, `q8-32`). |
| `SCALLAMA_EXPERT_CACHE_MIB` | integer | Cap resident MoE weights in MiB (`0` puts all experts on CPU/upload). |
| `SCALLAMA_ENCODER_ATTENTION` | `portable`, `grouped`, `grouped-1`, `grouped-2`, `grouped-4`, `grouped-8` | Encoder attention kernel and query-warp count. |
| `SCALLAMA_ENCODER_PLAN` | `calibrated`, `passes` | Load-time routes only, or whole-pass selection (default). |
| `SCALLAMA_PARKED_MB` | integer MiB, `0` for none | Host memory for parked server conversations; a positive value enables parking on unified-memory GPUs, where it is off by default. |
| `SCALLAMA_PARKED_RETURNS` | whole number from 1 | How often a parked page is taken to come back when the cost of parking it is weighed against reading it again (`Parking.pays`; default 3). With a large number, a conversation that came back is parked wherever a page comes back faster than it is read. A value that is no such number ends the loading of a model with an error; an empty one is the default. |
| `SCALLAMA_SLOT_POOL` | `1` | One memory for the caches of all sequence slots of a model (all of it on the card, no experts, several slots, no draft model): a conversation can have what the others leave, up to the model's context. The pool is what the card has free beside the weights, less 1.5 GiB of scratch (half of it at the least) and less what comes to the card with the model after them: an encoder of sound or of images, a speaker, an assistant. A request is let in when its prompt and up to 2,048 tokens of its answer have their memory beside the requests that run, and waits in its queue until then, where it ends as any request that makes no progress (504 `request_timeout` after the work time, or 503 `queue_timeout` where a shorter queue wait is set); a prompt longer than the pool ever holds is refused at once (`context_length_exceeded`). An answer that goes beyond that waits for memory until another request ends. Where every running request waits so, one of them is put aside and the others go on with its memory: the newest that holds more than its share of the pool (the pool by the number of slots), so that a request within its share is not put aside while another holds more; where none holds more, the newest of those that wait. Its stream stands still, and it goes on where it stood once the pool has its memory again beside the others, the oldest of those put aside first: a cache in one piece waits in host memory meanwhile and comes back as it was; shared pages go to the store of parked conversations, and the request reads again what does not come back from there. While a request stands aside others still enter for 30 s, after that nobody does until it has ended. An answer ends early for memory, as at a full context (`finish_reason: length`), only where its request cannot be put aside: its text would have to be read again (shared pages, or no room in host memory) under `--stable-batching`, with an assistant or a prediction block, with pictures or sound in its prompt or with a spoken answer; or its text is more than the pool holds even alone. No answer that has begun ends with an error because its cache found no memory. Caches in one piece (a window, media, stable batching) join it too: such a cache is promised a size when its request is let in, and the cache of a conversation that nobody continues waits in host memory while a request needs its place. Left out: models that remember in a state, a draft model, and sequences that go on past their context. Not the default yet: see the switches below. |
| `SCALLAMA_FORESIGHT` | `0` | Disable CUDA graph replay. |
| `SCALLAMA_ROW_WARPS` | 1 to 16 | Force warps per weight row for 1–8 rows; tiles off. |
| `SCALLAMA_ROW_TILES` | Integer (`≤ 0` includes one row except canonical Q4_K) | Minimum input rows for tiles. A threshold of 9 skips integer tiles through eight rows. Eligible FP16 products can still tile at 9–32 rows. |
| `SCALLAMA_ROW_TILE_WARPS` | 1, 2, 4 or 8 | Warps per integer tile when tiles are on. |
| `SCALLAMA_HALF_ROWS` | 0 or 1 | `0`: one warp per FP16 weight row and input row; `1`: multi-row FP16 kernels. Either turns the FP16 tiles off. |
| `SCALLAMA_POWER_LIMIT` | `throttled`, `free` | Force the throttled (capped) or free (measured) profile and disable live comparison. |
| `SCALLAMA_LOOKUP` | `1`, `0` | On a card. `1`: prompt lookup in passes of any number of requests; `0`: none. With automatic Qwen4 prediction it can take over when prediction stops. Beside another prediction layer copies take the rounds where they promise more (`Copying`). Explicitly requested Qwen4 prediction and other drafts keep it off. By default the engine drafts for models without experts in passes of at most two requests, and for models with linear attention or short convolutions (Qwen3.5, Qwen4, LFM, Inkling 2); for those only while one request runs, with `1` too (`PromptLookup.chosen`). The main report in `bench`, whose texts repeat, does without it by default. The extra draft comparison uses the normal policy. With `1`, `bench` says that its figures include drafts. |
| `SCALLAMA_FFMPEG_TIMEOUT` | seconds | Timeout for `ffmpeg`/`ffprobe` (default 60 s + 1 s/MiB, at most 30 min). |

### Switches that are not yet the engine's choice

A variable should override, not switch speed on. The temporary exceptions are listed here and
in `TODO.md` (checked by `RulesVariablesSuite`):

| Variable | Switches on | Read at | What stands between it and being the engine's choice |
|---|---|---|---|
| `SCALLAMA_PARKED_MB` | Conversation parking on unified-memory devices where the engine defaults to none | `Main.loadEngine` -> `PinnedPages.room` | Not yet measured on unified-memory hardware (e.g. DGX Spark) to determine whether parking helps and what budget is safe when host and GPU share one pool |
| `SCALLAMA_SLOT_POOL` | One memory shared by all sequence slots of a model, in place of a part for each slot | `Engine.serveDecoder` -> `SlotPool.chosen` | Putting a running request aside is tested at the shortage without a card and on two cards, an RTX 5070 Ti with 16 GB and an RTX PRO 4000 Blackwell with 24 GB (the six card tests of `SlotPoolSuite`, two runs on each). Served with caches in shared pages (qwen3:14b), three requests that outgrow the pool together were all answered, one of them put aside and back after 12 to 44 s (two runs on 16 GB, one on 24 GB), and on 16 GB it wrote the text it writes alone. Served with caches in one piece (gemma4:12b, 16 GB, three runs), of four requests that outgrow the pool none was put aside, and in each run one answer ended early as at a full context: its cache found no memory on the card to grow, although the pool counted room for it. That is open, models that remember in a state do not join the pool, and so the pool is not the engine's choice yet |

### Naming a page-cache choice instead

Overrides for paged continuation (`--at-context-end page`; defaults in parentheses):

| Variable | Values | What it does |
|---|---|---|
| `SCALLAMA_PAGE_ROWS` | a multiple of 4, at least 8 (16) | Prompt rows scored per pass for page selection (`KvOut.Choosing`). |
| `SCALLAMA_PAGE_HOST_MB` | MiB, 32 or more for each slot (1/4 of the available host RAM) | Host memory for paged-out KV, divided evenly among the configured slots. A slot whose share is below 32 pages nothing out: a sequence past its room forgets instead. With four slots that takes 128. |

## Q8 KV attention

With `--kv-cache q8`, single-row decode reads packed 8-bit KV at head widths 32, 64, 80,
96, 128, 256 and 512. Prompt batches and other widths gather to FP16 scratch, except for
256-wide heads, whose keys can stay in Q8. Widths 64–512 use key-head-sharing kernels on
contiguous and paged caches with graph replay. Width 32 reads per position.
Under `--kv-cache auto` the engine picks Q8 by itself only for widths 64, 128 and 256
(`Q8FastHeads`); models with 80- or 96-wide heads stay on FP16 unless `--kv-cache q8` is given.

Before packing, keys and queries with a width divisible by 32 and of at most 512 get a normalized Walsh–Hadamard
transform per group of 32 coordinates, after RoPE. This spreads large key coordinates over the
group. Where an indexer chooses blocks, CUDA reads the chosen Q8 rows directly.

The processor reference for NemoChonk Nano keeps 30.1875 MiB of recurrent state
per sequence and the same amount per saved mark. Across all eight attention
layers the native cache takes 16,384 bytes per position there, or 4,352 bytes with
`--kv-cache q8`; on a card it takes 8,192 bytes (16,384 with `--exact`), and there is no Q8. A context longer than 2,048 positions also needs 4,096 bytes
per position for F32 index keys, including the first 2,048. With the native
cache, a full context of 1,048,576 tokens would need 20 GiB for the caches
alone. They grow with the sequence.

Lightning has six attention blocks. Together they store 6,144 bytes per token
at half precision, 12,288 at single precision or 3,264 in Q8. Its 23 Mamba
blocks keep 48,234,496 bytes of matrices and 1,695,744 bytes of convolution
history per sequence. Four saved marks and the live state take 249,651,200
bytes per slot before rounding. Spare and proposal states each take another
49,930,240 bytes when allocated.

For the Q4_0 layout, the input embedding stays on the host. The fixed weights
take 1,992,524,544 bytes and the routed experts take 16,523,329,536 bytes.
A pool slot holds both matrices of one expert, 5,612,544 bytes. A full layer
takes 718,405,632 bytes. These are payload sizes. A 24 GB card holds all experts
beside a context of 262,144 tokens.

For the 25.4 GB Lightning store file the loader skips the 1,158,818,816 bytes
of the prediction layer where the layer does not fit. Where it does, it takes
1.6 GB on the card, most of it for 128 experts of its own. The embedding stays on the host. The remaining fixed
weights take 1,832,878,848 bytes on the card. The routed experts occupy
22,589,865,984 bytes in the file. As each expert is copied, the processor
expands Q5_0 blocks into Q8_0 with the original scale and integer values.
This makes each slot 10,601,472 bytes, one layer 1,356,988,416 bytes and all
23 layers 31,210,733,568 bytes. These sizes come from the tensor shapes
and formats, before allocation rounding. The engine can keep part of the
experts on the card.

The Qwen4 index uses float32 with either cache format. Above 2,051 positions, each of the
ten attention layers of qwen4:35b-a3b keeps one 128-value key per finished block of four.
The live state and each saved state also have room for three keys per layer to finish
the open block after a rewind. The optional prediction layer has its own full index.

### Choosing the Q8 page route

By default, heads of width 32 gather shared Q8 pages when a decode row spans more
than one page, even with several requests. Wider supported heads read the pages
directly. To compare the two routes, set `SCALLAMA_PAGED_ATTENTION=direct` or
`SCALLAMA_PAGED_ATTENTION=gather`.

## Variables that are not the project's

System and third-party variables read by `src/main`, `bin/` and `install.sh` (checked by
`RulesVariablesSuite`):

| Variable | Read by | What it says |
|---|---|---|
| `HOME` | `bin/scallama`, `install.sh` | Base directory for the `~/.local` install, `~/.cache` caches and Coursier jars. |
| `XDG_CACHE_HOME` | `bin/scallama`, `install.sh`, `cuda/FileStore.scala` | Base directory for the `scallama` cache unless `SCALLAMA_CACHE_DIR` is set. |
| `PATH` | `install.sh` | Checked to warn if the install bin directory is missing from `PATH`. |
| `JAVA_HOME` | `bin/scallama`, `install.sh` | Preferred Java runtime (falls back to `java` on `PATH`). |
| `LD_LIBRARY_PATH` | `cuda/Libraries.scala` | For an NVRTC found by name, its directories also help find matching headers. |
| `CUDA_HOME`, `CUDA_PATH` | `cuda/Libraries.scala`, `install.sh` | Toolkit roots checked before `/usr/local/cuda` and `/opt/cuda`. |
| `OLLAMA_MODELS` | `model/ModelStore.scala` | First model store directory checked. |
| `TERM` | `StartReport.scala` | `TERM=dumb` disables in-place progress updates. |
| `PREFIX` | `install.sh` | Install prefix instead of `~/.local`. |
| `COURSIER_CACHE` | `bin/scallama` | Coursier jar cache instead of `~/.cache/coursier/v1`. |
| `TMPDIR` | `bin/scallama` | Where the note of a restart lies for a moment when `SCALLAMA_CACHE_DIR` keeps nothing; `/tmp` without it. |
| `CUDA_VISIBLE_DEVICES` | `bin/scallama` | Visible GPUs; part of the launcher's `vector/` record key. |

### Checking the automatic choice on a rented card

Use built launchers, local models and one idle card. Start with a short comparison.

```sh
tools/measure/choices.sh MODEL OUT --old OLD_BIN --only POWER_LIMIT,ATTENTION --estimate
tools/measure/choices.sh MODEL OUT --old OLD_BIN --only POWER_LIMIT,ATTENTION
```

`--estimate` lists settings and process counts without opening a device. The default for
one plain decoder covers power, attention, paged Q8, KV format, prefix sharing and lookup
on, **48 processes per build**. Each setting runs automatic, forced, forced, automatic.
Each step runs on the old build if supplied, then on the new one (`--engine FILE`).
Set `--seconds-per-run` from a short run including cooling. The default allowance is 60.

Select other settings by name with `--only NAME,NAME=value`, omitting the `SCALLAMA_`
prefix. This includes launcher and server limits. Supply additional models with
`--split`, `--draft`. Expert, encoder and media comparisons need
explicit names and the matching files. See `--help`.

A forced setting needs confirmation from the engine in both runs. An unreported route,
including a product for which there is only a trial table, earns **not taken**. Lookup and
paged attention need activity after warm-up at both widths. The report confirms use,
without identifying the kernel of every pass. Bench requires the requested number of generated tokens.
Server runs must agree on prompt and completion counts per request. Rows marked **unequal tokens**
or **not taken** earn no comparison.

- `results.tsv` compares the means of two process medians per side, five samples each,
  at one and four clients. Shortfall is `100 × max(0, 1 − automatic / forced)`.
  `best.tsv` keeps the fastest confirmed setting per choice, build and width.
- `elapsed.tsv` includes loading and both widths, excluding cooling. A forced run inherits
  the first automatic run's cache. The two automatic starts can differ in cache warmth.
- Numbered logs and JSON checkpoints allow a repeat of the same command to resume.
  A failed step can leave a warm cache. Use a fresh directory after changing models,
  builds, power settings or scripts. Local size and modification time checks can miss
  changes to a store tag or later parts of a split model.

### Comparing first starts

Use `--starts N` for independent one-slot servers with automatic choices. For example,
on an idle 24 GB card with both builds and the same local models throughout the run,
set `DEV_BIN` to the earlier launcher and run

```sh
tools/measure/choices.sh muse-glimmer-1.5:30b target/first-starts \
  --assistant gemma4:26b,qwen4:latest --old "$DEV_BIN" --starts 8 \
  --context 512 --tokens 200 --seconds-per-run 75
```

The first model runs without an assistant. The others must draft after warm-up.
Each attempt gets an empty measurement cache. Only compiled kernels are shared
within a build. A failed model leaves the other runs in progress and the command
exits with an error at the end. Repeat it unchanged to fill the gaps.

Read `summary.tsv`. Each start contributes the median generation rate of five
full-length greedy answers after one warm-up. Spread is the loss from fastest
to slowest start as a percentage of the fastest. Compare the individual medians,
accepted and proposed tokens and the number of distinct outputs. Different answers
or acceptance rates can change the work. The plan count compares saved row, batch,
attention and tile choices at the end of each run. It cannot identify every launch.
A small context leaves more room for prediction on Qwen4, which may still fail to fit.

## What a new device needs

1. **Start and calibration:** run `bin/scallama bench --model M` on a small and a large model.
   Check device detection, the target architecture and the JVM AOT cache.
2. **Core CUDA tests:** `tools/measure/suite.sh scallama.BackendSuite` checks GPU ops against
   the CPU.
3. **Power and heat:** run `tools/measure/power.sh MODEL` and read the throttling summary at the
   end of `bench` or `scallama stats`.
4. **Route shortfalls:** compare the default with forced routes (`SCALLAMA_POWER_LIMIT=throttled|free`,
   `SCALLAMA_ROW_TILES=9`, `SCALLAMA_ROW_WARPS`) using `tools/measure/together.sh` and
   `tools/measure/table.sh`.
5. **Reference figures:** run `tools/measure/readme.sh` and `tools/measure/table.sh`.

## Dense layer placement

When a dense model does not fit in VRAM, scallama keeps a contiguous prefix of layers on the CPU
and the rest (with the output head) on CUDA. At load it screens CPU worker counts and layouts
(`float32`, `q8`, `prepared`), times 1–32 rows, and compares CPU against GPU-staged routes for
single rows. With `--draft` it also chooses where the draft runs. On a
[device with shared CPU and GPU memory](install-reference.md#shared-cpu-and-gpu-memory) both
sides of the split draw on one budget, and the check counts all slots and any draft.

A dense `qwen35` keeps its processor layers there for every pass. Each device saves
its part of the recurrent state at the same positions. With native KV the prediction
layer can stay on the card. The comparison includes the prediction layer reading the
last verified rows and projecting to the vocabulary. It allows the same slowdown of
plain steps while drafting rests as a separate draft does (`DenseDraftCost.fitsQuiet`).

For a separate draft and several slots, `DenseRounds` times the ordinary target pass and
the check with the proposed rows. The first draft step after a full acceptance reads
the last proposal and the bonus token. Later steps read one row per request. The engine
compares time per delivered token with the unpaired placement. During generation
`DraftLength` times whole rounds for the current mix of requests, including rounds
with no proposals. A decline leaves the original target placement available.

Even where a fused kernel serves batch attention, a projection can load cuBLAS code after
start. The split budget leaves 6 MiB free for it whenever a handle is present, beside the
[work area allocated at load](design.md#memory-after-expert-placement). If the device refuses room for all slots, the
engine releases the optional part of the prompt buffer and retries the same split once.

`bin/scallama` defaults to a 6 GiB JVM heap (`SCALLAMA_HEAP=Ng` sets the limit). Host RAM and
heap are checked separately. When host RAM can hold the placement with the plan's quarter for
collection and the user did not set `SCALLAMA_HEAP`, the launcher starts the command once more
with the larger heap. A restart asks for at most three quarters of the available host memory,
with the mapped weights of the processor's layers counted in that bound; when that is not
enough, the refusal stays. Under automatic device Q8 the host cache is native where that fits
the heap at hand, else 8-bit, and a restart asks only for the 8-bit size. A user-set limit or a host too small keeps the refusal; with an explicit
`--context` it names the largest that fits. An explicit `--context` is never lowered.

| Diagnostic override | Effect |
|---|---|
| `SCALLAMA_DENSE_LAYOUT=float32\|q8\|prepared` | Force the CPU weight layout of the split prefix. |
| `SCALLAMA_DENSE_CPU_LAYERS=N` | Put exactly the first `N` layers on the CPU (`0` = all GPU). |
| `SCALLAMA_DENSE_BATCH=cpu\|stream` | Force CPU products or GPU-staged streaming for multi-row passes. |
| `SCALLAMA_DENSE_OVERLAP=0\|1` | Disable or force prefetch overlap for single rows. |
| `SCALLAMA_DENSE_DRAFT_REMEASURE=1` | Measure draft placement again, ignoring saved declines. |
| `SCALLAMA_DENSE_DRAFT_DEVICE=cpu\|cuda` | Force where the split draft runs. |

### Experts in a pass

Routers rank NaN as negative infinity after adding the bias; earlier experts win ties. With
`--exact`, CUDA can keep selection, grouping and products on the GPU for resident Q4_K, Q6_K,
Q4_0 and MXFP4 experts (up to 1,024 experts, 32 choices per token, 65,535 assignments per pass);
beyond that the host groups.

For Q4_K and Q6_K experts on cards with integer tensor cores, calibration also times grouped
products on a skewed batch of the layer's real weights, for mean loads of 8–128 rows per expert
and groups of 8–64 (32 at most with 16-bit inputs), against cuBLAS where available. Q8_0 experts
with 8-bit inputs (the last four layers of Inkling 2 Mini) have groups of 64 alone, which are held at
every load against what the host does without tiles. A model with 16-bit
inputs whose experts are Q4_K, Q5_K, Q6_K, IQ4_XS, IQ1_M or an IQ2 or IQ3 format also has tiles that take the inputs as float16, for
groups of up to 32, 64 and 128 rows, alone or a narrow one beside a wide one ("halves" in the plan); not with stable batching, where a row's values
must not depend on its neighbours. Look for `grouped Q4_K` or `grouped Q6_K` in the model description;
`bench` prints the times. The next load reuses the plan if the timing key and sample size match.

### Batches with a partial expert pool

With grouped integer tiles the GPU chooses the top experts even when only
some are resident. The host reads only the chosen IDs (eight per row for Qwen4, instead of 256
scores) to update usage and check residency. With every chosen expert on the card, resident or
staged for the pass, CUDA groups and mixes the rows itself; a miss that the processor computes sends
the shares to the host for the usual grouping. MXFP4 experts, with their biases, go the same
way from 24 rows an expert on. Limits: 1,024 experts per layer, 32 choices per row, 65,535 per pass.

While a model with a partial pool loads, the engine begins to copy its experts to locked host memory, so that
uploads need no processor (`PinnedExperts`). The start does not wait for it. A line in the log says how
much was locked, how long it took and how many layers were left out, for example
`experts: 19.5 GB of host memory locked for uploads (0.0 GB of it the file's own pages), 6.0 s`.
Where the driver can lock the file's own pages, it does so once the model is loaded. Where it cannot, half of
the processors copy the experts, and the driver does nothing else while it pins a copied tensor, which takes
some 20 ms. While requests run, the engine rests four times as long after each. Until all is locked prompts are
read more slowly and some gaps between two tokens are longer.
The driver takes about 2 MiB on the card for each GB it locks; what it locks after the load may take half
of what the card then has free. This much of the host's memory stays free for everything else: room for what the model goes on reading from its files,
which is all of them but the experts on the card and the locked ones, and an eighth of the host's
memory. With Qwen4 Q4_K_M (files of 36 GB) a host with 64 GB locks all 19.5 GB, one with 32 GB
nothing. The cache of a conversation that waits in host memory for its next turn
([design.md](design.md#memory-lent-to-experts)) leaves the same room: where it would not, that
conversation is read again. [Parked conversations](server-reference.md#parked-conversations) leave it too, but may
take an eighth of what the host had to spare when the model was loaded in any case, or all that `SCALLAMA_PARKED_MB` says where it is set. A driver that refuses, as WSL2's may after a small amount, costs nothing: the layers left
out are gathered from the file, as fast as without it.

For CPU expert benchmarks, run `tools/measure/cpu_experts.sh MODEL 1 2 4 8 12`. For encoder route checks, run `tools/measure/encoder-route-ab.sh all-minilm grouped`.

## Numerics in shared kernels

- **Normalization:** FP32, FP16 and quantized projections share one RMS calculation. Layer
  normalization repeats its reductions in double precision when the mean or variance overflows
  or the deviation is tiny against the mean.
- **Recurrent attention:** the tensor-core delta scan on 128-wide heads uses one FP16 scale per
  chunk. If a scaled input value (V times the update gate), state entry or correction has
  magnitude above 1,024 or is NaN, the block recomputes its columns in token order from
  the original inputs. This cannot repair a NaN already in those inputs or the saved state.
- **Fused projections:** `FusedProducts` prepares the input for the route `Products` chose and
  checks all widths and biases before writing the first row.
- **Token selection:** for one winner the GPU sends only its index and score; larger shortlists
  use a threshold and up to 255 candidates per row, else the CPU reads the full row.

## GPT-OSS card work

- Dense weights stay BF16; expert weights stay MXFP4 (32 E2M1 weights and an E8M0 scale in 17
  bytes) with F32 biases beside each slot.
- Single rows use fused BF16 Q/K/V and O+residual kernels and fused MXFP4 routed kernels; batches
  calibrate row-wise integer, stacked rows, integer tiles (SM ≥ 8.0) and FP16 cuBLAS.
- A prompt stays on the card from routing to the expert mix when all experts fit and the plan
  picks larger tiles; on GPT-OSS 20B that starts at 192 input rows.
- Attention sinks enter the softmax once after slices merge
  ([GPT-OSS on CUDA](model-validation.md#gpt-oss)).

### HTTP output limits

HTTP streaming has bounded budgets: 256 buffered parts of an answer,
`SCALLAMA_SERVE_HANDOVER_BYTES` (at most 1 MiB by default, scaled by heap), `SCALLAMA_SERVE_RESPONSE_BYTES`,
`SCALLAMA_SERVE_STREAM_WRITE_SECONDS` (10 s) and `SCALLAMA_SERVE_WORK_SECONDS` (300 s without progress; a request that moves on has no limit). See [Serving limits](server-reference.md#admission-and-limits).
