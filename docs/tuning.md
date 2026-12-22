# What is tuned, and how

scallama measures the GPU and CPU at load and keeps adapting while it runs, instead of
hardcoding choices for one card. On a new device, `bin/scallama bench --model M` shows what
was chosen and measures throughput; `bin/scallama tune --model M` measures routes for several
requests at work and saves the winners. The method for a fair speed check is in
[Checking sustained speed](testing.md#checking-sustained-speed).

Environment variables only override these choices; none of them is needed for speed.

## Measured when a model is loaded

This applies to the default fast CUDA mode. `--exact` fixes the reduction order and skips
calibration, FP16 weight caching and power-limit sampling.

| What | Where | How |
|---|---|---|
| Batch product route (row-wise integer, tensor-core tiles, larger tiles, or FP16 cuBLAS) | `cuda/Calibration.scala`, `cuda/Products.scala` | Times each route at 14 batch sizes (12–1,024 rows) per weight shape, rotating over distinct weights to avoid cache hits. Plans cover cached FP16 weights, single-batch decode and multi-batch decode. |
| Few-row products (1–8, 16, 32 rows) | `cuda/RowSharing.scala`, `RowProducts.calibrate` | Times warps per weight row (1–16), tensor-core tiles, stacked rows (pre-Ampere 4/6-bit) and multi-row FP16 kernels (`matmul_f16_rows_nK`). Tile trials hold up to 2 MiB of weights per multiprocessor to match the real grid. One pass gives a capped rules profile (for throttled cards) and a full measured profile. |
| L2 cache size | `cuda/Trials.scala` | Reads 8–256 MiB buffers twice to find where cache hits stop. |
| Resident FP16 decoded weights | `Products.calibrate`, `cuda/DecodedWeights.scala` | Keeps every FP16 copy that pays off if it fits in spare VRAM; otherwise ranks shapes by batch time saved per byte. |
| Encoder projections and attention | `cuda/Products.scala`, `cuda/EncoderAttention.scala`, `cuda/CudaEncoderOps.scala` | FP16 row kernels against cuBLAS, and grouped tensor-core attention (widths 32–128, SM ≥ 8.0) against portable FP32. Short single requests also compare routes end to end (`tools/measure/embed.sh --attention`). |
| FP16 KV attention route | `cuda/AttentionPlan.scala`, `Attention.calibrate` | Per head shape, warms each way (row by row, batched cuBLAS, fused kernel) for 30 ms, then times 1–1,024 rows at reaches up to 16,384 positions (best of 3, 5% hysteresis). |

Exact dense attention uses eight bytes per visible score and chunks queries within a 256 MiB
budget. A non-finite scaled dot product makes that head recompute in wider precision. Qwen4's
[selected blocks](limitations.md#extreme-values-in-selected-block-attention) use their own
FP32 reduction and retry affected heads in FP64.

### Expert selection

The router is FP32 on the unrounded input: a cuBLAS FP32 product for batches, row kernels for
short inputs. `SCALLAMA_PRODUCTS=rows` forces the row kernel here too; other product overrides
leave the router alone. A different summing order can still flip a close choice
([router comparisons](model-validation.md#preserving-fp32-router-scores)).

### FP16 product buffers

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

### Gemma 4 12B on CUDA

The dense 48-layer Gemma 4 carries small rounding errors far. When all its quantized matrices
are Q4_K, Q6_K, Q4_0 or Q8_0 (QAT and Q8_0 builds, and the bundled Q8_0 assistant), the row
kernels take 16-bit signed inputs. Other mixes (for example with Q5_K) keep 8-bit inputs.
On SM 8.0+ a few rows can use integer tensor cores; larger batches compare rows, cuBLAS and
`half-tiles` (packed Q4_K times FP16 inputs in 128-row tiles, no decoded copy). A forced tile
format that cannot run falls back to cuBLAS, then rows.

### Flint, Qwen4 and Gemma 4 MoE experts on CUDA

For Flint, Qwen4 and Gemma 4 with routed experts (`gemma4:26b`), small rounding differences
can move experts. The mixer, dense rows and expert rows therefore use a signed 16-bit input
code per value, with a scale and sum per group of 32. This doubles the quantized input scratch
(`kernels.codeBytes = 2`); the file and KV cache are unchanged. Routers still see the input
before quantization.

Supported formats stay narrow, as measured:

- **Flint**: Q4_K and Q6_K routed experts; dense rows cover Q4_K, Q6_K, Q4_0 and Q8_0. Fast
  CUDA refuses a Flint file with another format, and refuses a separate `--draft`, because
  [8-bit rounding changed a clear first choice](model-validation.md#flint-11-on-the-card).
  Use `--exact` or omit the draft. Scala callers load Flint through `Engine.load`; a generic
  `CudaBackend()` refuses it.
- **Qwen4**: Q4_K or Q6_K experts; Q4_K, Q6_K, Q4_0 or Q8_0 dense. Wide dense tiles and
  `Products.rowsThrough` (wide integer tiles through 96 inputs; on a card before compute capability 8.0,
  which has no such tiles, wide integer rows) cover Q4_K, Q4_0 and Q6_K. Without it a short prompt on a
  Quadro RTX 6000 took float16 products and moved Qwen4's prediction by KL 0.44.
- **Gemma 4 with routed experts**: adds Q5_K, and Q8_0 experts (including `ffn_down_exps.weight`
  rewritten to Q8_0 by `RewrittenDown` where the card cannot read the original).

For Qwen4 and routed Gemma 4, a separate draft keeps 8-bit codes, so adding `--draft` can change
the target's answers. The bundled prediction block or assistant uses the target's codes.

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
prefers Float32 within 10% of the fastest. Placement is a separate decision: the engine
compares computing the missing rows on the processor with uploading each missing expert once.
`SCALLAMA_EXPERTS=cpu` forces host placement; `float`, `q8` and `q8-32` pick host arithmetic
for comparisons (forcing Q8 can change the answer); `upload` brings missing weights to the card.

### Stable batching & singleton families

- With `--stable-batching` on eligible dense causal CUDA models (private FP16 KV, no draft),
  Q4_K and Q6_K singletons use FP64-accumulated layouts whose output does not depend on warp
  count (`Q4KSingletonRowsSuite`, `Q6KSingletonRowsSuite`), and prefill uses fixed power-of-two
  blocks ([Stable batching](server.md#stable-batching)).
- On a single fast CUDA slot with private KV, prefill pass boundaries are recorded, so a changed
  tail resumes from the last full boundary.

## Measured while running

| What | Where | How |
|---|---|---|
| Shared-pass prompt chunk | `SharedPass.sharedBatch` | Aims at ~0.25 s per prompt pass while other requests decode. |
| Qwen4 prediction | `LoadParts`, `Predicting`, `NextToken` | `--assistant auto` loads the prediction block if it fits beside the target; one CUDA slot checks one proposal per pass ([requirements](server.md#qwen4-prediction)). |
| Gemma 4 assistant burst length | `DraftLength.scala`, `Drafting.propose` | Maximizes expected tokens per second from smoothed per-position acceptance, up to `--draft-length` (default 5). |
| Power and heat throttling | `cuda/PowerLimit.scala` | Samples NVML clock-event reasons at 10 Hz during single-request work. A stored verdict starts the next process capped or wide. |
| Live profile comparison (2–8 requests) | `cuda/CardState.scala`, `cuda/Comparing.scala`, `cuda/Adaptive.scala` | Tracks card state over 10 s windows and runs 2 s A/B/B/A blocks between the rules and measured profiles; keeps a winner after 30 s (60 s for heat) with its comparison basis (kernel sources, compiler, calibrated sets), so another build compares again. Off under `--exact`, `--stable-batching`, `tune` and explicit overrides. |

## Derived from the device

| What | Where | How |
|---|---|---|
| Integer tensor cores | `Driver.hasIntegerTensorCores`, `Kernels.tiled` | Used at compute capability ≥ 8.0 (`tensor.cu` is a separate module so older cards compile). |
| Attention slicing and occupancy | `Attention.fusedBlock`, `Attention.fusedSlices`, `Kernels.q8Slices` | From SM count, registers and `cuOccupancyMaxActiveBlocksPerMultiprocessor`, to fill whole waves. |
| Shared KV pages and slabs | `PrefixSharing.choose`, `KvSlabs`, `PagePool.Fraction` | On by default for multi-slot causal text models (Q8 too). Slabs keep driver-granule waste ≤ 3%; idle slabs up to 1/8 of free VRAM. |
| Memory fit before compiling | `DeviceNeeds`, `Footprint`, `cuda/Fits.scala` | Lower-bounds weights, scratch and initial KV; refuses with the largest context that fits. |
| Decoded-weight and KV budgets | `DecodedWeights`, `Engine.cacheBudget` | Decoded FP16 weights take at most half of free VRAM and give it back under pressure. |
| Vision weights beside experts | `WeightLoader.imageProduct`, `CudaBackend.imageStage` | If image matrices do not fit beside a full expert pool, they share one device buffer. |
| Qwen image workspace | `ImageWorkspace`, `CacheStorage`, `VisionTransformer` | Sized per picture; text requests can reclaim it. |
| MoE residency, CPU trial and promotions | `ExpertPools.partial`, `ExpertTrial`, `ExpertHeat`, `ExpertSplit`, `ExpertPromotions` | All experts resident if they fit with initial KV and a 1.5 GiB scratch margin; otherwise a partial pool, a timed CPU team, misses admitted by upload against CPU cost ([design.md](design.md#experts-beyond-the-card)), and up to 5% of decode time for background promotions. |
| Bundled draft or assistant | `PairedDecoder`, `Speculation.fits`, `DraftHint.withinShare` | A bundled draft or assistant is used when free VRAM is ≥ 4× its file (`Speculation.fits`). The share limit ≤ `1 / (2 × draftLength)` of the target applies only to the hint that suggests a draft model from the store; `--assistant off\|auto\|FILE` overrides. |

## Constants, and why they stay

| Constant | Value | Reason |
|---|---|---|
| `RowsPerBlock`, `MaxRowsPerPass` | 8, 8 | Row-wise integer kernels have entry points for 1–8 rows. |
| `TileRows`, `TileInputs`, `LaidInputs`, `MaxTileRows` | 128, 32/64, 32–128, 32 | Shared-memory and register shapes of the integer tile kernels. |
| `Q8Pages::AT_HAND`, `STEP` (kv_q8_pages.cuh); `CHUNK` (attention.cu); `Q8_POSITION_CHUNK` (kv_q8_paged.cu) | 32, 30, 32, 64 | Page-address cache and attention chunk bounds. |
| `gemmMinBatch`, `DefaultBatch`, `MaxLogitRows` | 9, 1,024, 32 | Row-wise cutoff, default pass rows, logit rows at once. |
| `SharedPassSeconds`, `ScoreBudgetBytes`, `ScratchReserve` | 0.25 s, 256 MiB, 1.5 GiB | Latency policy, attention score cap, MoE scratch margin. |
| `LoadParts.LargerPass`, `ExpertCache.Spare` | 2,048, 1 GiB | Larger passes for a mixture of experts that fits whole with this margin (about 13% faster long prompts). |
| `Trials.Warming`, `Trials.Runs`, `Calibration.Aside` | 30 ms, 4, 30 µs | Clock warm-up, trial repeats, graph-break penalty for small cuBLAS calls. |
| `RowSharing.MostWhenThrottled`, `TilesFrom` | 2, 4 | Capped rules profile for throttled cards (a preset debt in `TODO.md`). |
| `CudaKvParking.ReserveShare`, `ParkedStore.Rows` | 1/8 host RAM, 64 | Host memory kept unpinned; parked page size. |
| `ParkedStore.Ends` | 65,536 | Ends of prompts remembered to tell a conversation that came back from a prompt asked once. |
| `Parking.Returns` | 3 | How often a parked page is taken to come back when the cost of parking it is weighed against reading it again. |
| `Parking.Runs` | 4 | Last runs of each time that parking is weighed by (memory for a page, copy out, copy back, a pass that read a page of a prompt or more), of which the least for a page counts. |
| `Parking.MeasuredSeconds` | 10 | How often at most one page is parked where parking does not pay, to measure its times again. |

## Kept between runs

Caches live in `${SCALLAMA_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/scallama}` (an empty
`SCALLAMA_CACHE_DIR` turns persistence off) and can be deleted at any time (`cuda/Kept.scala`):

| Folder | Contents | Scoped by |
|---|---|---|
| `kernels/` | Compiled CUBIN or PTX | Kernel source, target, NVRTC version, code form |
| `measured/` | Product, grouped expert, attention, row-sharing, power-limit and live comparison records | GPU name/UUID, driver, arch, NVRTC/cuBLAS versions, kernel sources, shapes |
| `paged-q8/` | Saved `direct` / `gather` Q8 page routes (32-wide heads) | GPU UUID, driver, kernel/NVRTC versions, GGUF identity, width, history band |
| `expert-cpu/`, `expert-heat/` | CPU expert kernel/team and MoE residency heat | Checkpoint identity, CPU/cgroup/JVM/SIMD, GPU identity |
| `jvm/` | JDK 25 AOT start-up cache (recorded by `bench`, `serve`, or a `chat` of ≥ 5 s) | JVM, build jars, heap size |
| `vector/` | Record that a load needs `jdk.incubator.vector` (1 h, `SCALLAMA_VECTOR_TTL_MINUTES`) | Model, slots, context, backend, `--gpu`, `CUDA_VISIBLE_DEVICES` |

Product timings are kept separately for FP16 and Q8 KV and per cuBLAS version. Editing a kernel
source invalidates the timings of the code it touches, so the first load after an upgrade may
measure again.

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
  with status 75; the launcher restarts once with the module.

The launcher sets `SCALLAMA_LAUNCHER` (`serve` for a server, `1` otherwise) and
`SCALLAMA_VECTOR_RECORD` (the hint file); leave both unset. `SCALLAMA_VECTOR=1` asks for vectors,
`SCALLAMA_VECTOR=0` forbids them. `SCALLAMA_AOT=0` disables the cache; an explicit
`SCALLAMA_AOT=warm` / `use` pair of CPU benchmarks runs without optional vectors.

## Naming a kernel instead

These variables override the automatic choice for one process (`CudaBackend` takes matching
constructor parameters):

| Variable | Values | What it does |
|---|---|---|
| `SCALLAMA_PRODUCTS` | `rows`, `tiles`, `larger-tiles`, `half-tiles`, `float16` | Force the batch product route (≥ 9 rows); skips product calibration. |
| `SCALLAMA_ATTENTION` | `rows`, `products`, `kernel` | Force the attention route where supported. |
| `SCALLAMA_PAGED_ATTENTION` | `gather`, `direct` | Shared-page read route for CUDA decode. |
| `SCALLAMA_PAGED_PREPARE` | `per-slot`, `batched` | Paged text preparation; the default batches writes spanning at least three page fragments. |
| `SCALLAMA_Q8_ATTENTION` | `positions`, `key-heads` | Q8 decode kernel: per position, or shared per key head (default for widths 64–512). |
| `SCALLAMA_FIRST_POSITIONS` | integer | Initial KV allocation in positions (default 4,096). |
| `SCALLAMA_KV_GROWTH` | `host` | Grow the KV cache through host memory (for tests). |
| `SCALLAMA_EXPERTS` | `cpu`, `upload`, `float`, `q8`, `q8-32`, `host`, `slots`, `by-use` | MoE miss placement (`cpu`, `upload`), CPU arithmetic (`float`, `q8`, `q8-32`), or older routings (`host`, `slots`, `by-use`). |
| `SCALLAMA_EXPERT_CACHE_MIB` | integer | Cap resident MoE weights in MiB (`0` puts all experts on CPU/upload). |
| `SCALLAMA_ENCODER_ATTENTION` | `portable`, `grouped`, `grouped-1`, `grouped-2`, `grouped-4`, `grouped-8` | Encoder attention kernel and query-warp count. |
| `SCALLAMA_ENCODER_PLAN` | `calibrated`, `passes` | Load-time routes only, or whole-pass selection (default). |
| `SCALLAMA_ENCODER_COSTS` | `images`, `round4`, `round6` | Encoder calibration namespace (`images` default; the others replay older runs). |
| `SCALLAMA_PARKED_MB` | integer MiB, `0` for none | Host memory for parked server conversations; a positive value enables parking on unified-memory GPUs, where it is off by default. |
| `SCALLAMA_PARKED_RETURNS` | whole number from 1 | How often a parked page is taken to come back when the cost of parking it is weighed against reading it again (`Parking.pays`; default 3). With a large number, a conversation that came back is parked wherever a page comes back faster than it is read. A value that is no such number ends the loading of a model with an error; an empty one is the default. |
| `SCALLAMA_FORESIGHT` | `0` | Disable CUDA graph replay. |
| `SCALLAMA_ROW_WARPS` | 1 to 16 | Force warps per weight row for 1–8 rows; tiles off. |
| `SCALLAMA_ROW_TILES` | 1 to 9 (`≥ 9` disables; `≤ 0` includes singletons except canonical Q4_K) | Row-count threshold for few-row integer tiles. |
| `SCALLAMA_ROW_TILE_WARPS` | 1, 2, 4 or 8 | Warps per integer tile when tiles are on. |
| `SCALLAMA_HALF_ROWS` | 0 or 1 | `0`: one warp per FP16 weight row; `1`: multi-row FP16 kernels. Either turns the FP16 tiles off. |
| `SCALLAMA_POWER_LIMIT` | `throttled`, `free` | Force the throttled (rules) or free (measured) profile; disables live comparison and `tune` records. |
| `SCALLAMA_KERNEL_CODE` | `ptx` | Compile and cache PTX instead of CUBIN. |
| `SCALLAMA_PROFILE` | `1` (or `0`) | Time every kernel launch (printed at exit; slow). |
| `SCALLAMA_ENCODER_TIMING` | `1` | Log encoder request stages (use with `SCALLAMA_PROFILE=0`). |
| `SCALLAMA_LOOKUP` | `1`, `0` | Prompt lookup for every model and pass (`1`) or none (`0`). By default the engine drafts for models without experts in passes of at most two requests (`PromptLookup.chosen`), and not in `bench` and `tune`, whose texts repeat. With `1`, `bench` says that its figures include drafts. |
| `SCALLAMA_FFMPEG_TIMEOUT` | seconds | Timeout for `ffmpeg`/`ffprobe` (default 60 s + 1 s/MiB, at most 30 min). |

### Switches that are not yet the engine's choice

A variable should override, not switch speed on. The temporary exceptions are listed here and
in `TODO.md` (checked by `RulesVariablesSuite`):

| Variable | Switches on | Read at | What stands between it and being the engine's choice |
|---|---|---|---|
| `SCALLAMA_PARKED_MB` | Conversation parking on unified-memory devices where the engine defaults to none | `Main.loadEngine` -> `CudaKvParking.apply` | Not yet measured on unified-memory hardware (e.g. DGX Spark) to determine whether parking helps and what budget is safe when host and GPU share one pool |

### Naming a page-cache choice instead

Overrides for paged continuation (`--at-context-end page`; defaults in parentheses):

| Variable | Values | What it does |
|---|---|---|
| `SCALLAMA_PAGE_ROWS` | a multiple of 4, at least 8 (16) | Prompt rows scored per pass for page selection (`KvOut.Choosing`). |
| `SCALLAMA_PAGE_WRITE_NOW` | `1` (off) | Score and swap pages inside single-token decode passes (slower; for comparisons). |
| `SCALLAMA_PAGE_DECAY` | 0 to < 1 (0) | Decay of page worth between choices (`PageWorth.Decay`). |
| `SCALLAMA_PAGE_MOVES` | positive int (4) | Most pages swapped per layer between passes. |
| `SCALLAMA_PAGE_MOVES_READING` | positive int (16) | Most pages swapped per layer inside a prompt pass. |
| `SCALLAMA_PAGE_HEAD` | positive int (16) | Divisor bounding the pinned first prompt rows (`SessionCache.PoolHead`). |
| `SCALLAMA_PAGE_TAIL` | non-negative int (16) | Prompt tail rows evaluated separately while pages are out. |
| `SCALLAMA_PAGE_HOST_MB` | MiB, 32 or more (1/4 host RAM) | Host memory per sequence for paged-out KV. Below 32 nothing is paged out: a sequence past its room forgets instead. |
| `SCALLAMA_PAGE_PASS` | positive int (unbounded) | Cap on pass length while pages are out. |

## Q8 KV attention

`--kv-cache q8` reads packed 8-bit KV directly in single-row decode at head widths 32, 64, 80,
96, 128, 256 and 512; prompt batches and other widths gather to FP16 scratch. Widths 64–512 use
key-head-sharing kernels on contiguous and paged caches with graph replay; width 32 reads per
position. Under `--kv-cache auto` the engine picks Q8 by itself only for widths 64, 128 and 256
(`Q8FastHeads`); models with 80- or 96-wide heads stay on FP16 unless `--kv-cache q8` is given.

Before packing, keys and queries with a width divisible by 32 get a normalized Walsh–Hadamard
transform per group of 32 coordinates, after RoPE. This spreads large key coordinates over the
group. Where an indexer chooses blocks, CUDA reads the chosen Q8 rows directly.

### Choosing the Q8 page route

Only models with 32-wide heads need tuning (wider heads always read Q8 pages directly):

```sh
bin/scallama tune --model MODEL --parallel 4 --context 1024 --paged-attention-at 400
```

This replays 64 decode steps on independent and shared prefixes, checks that the logits agree
exactly, and saves `direct` to `paged-q8/` (per width and power-of-two history band) only if it
beats `gather` by more than 5% in all four paired comparisons.

## Variables that are not the project's

System and third-party variables read by `src/main`, `bin/` and `install.sh` (checked by
`RulesVariablesSuite`):

| Variable | Read by | What it says |
|---|---|---|
| `HOME` | `bin/scallama`, `install.sh` | Base directory for the `~/.local` install, `~/.cache` caches and Coursier jars. |
| `XDG_CACHE_HOME` | `bin/scallama`, `install.sh`, `cuda/Kept.scala` | Base directory for the `scallama` cache unless `SCALLAMA_CACHE_DIR` is set. |
| `PATH` | `install.sh` | Checked to warn if the install bin directory is missing from `PATH`. |
| `JAVA_HOME` | `bin/scallama`, `install.sh` | Preferred Java runtime (falls back to `java` on `PATH`). |
| `LD_LIBRARY_PATH` | `cuda/Libraries.scala` | For an NVRTC found by name, its directories also help find matching headers. |
| `CUDA_HOME`, `CUDA_PATH` | `cuda/Libraries.scala`, `install.sh` | Toolkit roots checked before `/usr/local/cuda` and `/opt/cuda`. |
| `OLLAMA_MODELS` | `model/ModelStore.scala` | First model store directory checked. |
| `TERM` | `StartReport.scala` | `TERM=dumb` disables in-place progress updates. |
| `PREFIX` | `install.sh` | Install prefix instead of `~/.local`. |
| `COURSIER_CACHE` | `bin/scallama` | Coursier jar cache instead of `~/.cache/coursier/v1`. |
| `CUDA_VISIBLE_DEVICES` | `bin/scallama` | Visible GPUs; part of the launcher's `vector/` record key. |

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

Below compute capability 8.0, cuBLAS serves batch attention and may load library code after
start, so the split budget reserves 6 MiB for it. If the device refuses room for all slots, the
engine releases the optional part of the prompt buffer and retries the same split once.

`bin/scallama` defaults to a 6 GiB JVM heap (`SCALLAMA_HEAP=Ng` overrides). Host RAM and heap are
checked separately; a short heap is refused with the `SCALLAMA_HEAP` value to set.

| Diagnostic override | Effect |
|---|---|
| `SCALLAMA_DENSE_LAYOUT=float32\|q8\|prepared` | Force the CPU weight layout of the split prefix. |
| `SCALLAMA_DENSE_CPU_LAYERS=N` | Put exactly the first `N` layers on the CPU (`0` = all GPU). |
| `SCALLAMA_DENSE_BATCH=cpu\|stream` | Force CPU products or GPU-staged streaming for multi-row passes. |
| `SCALLAMA_DENSE_OVERLAP=0\|1` | Disable or force prefetch overlap for single rows. |
| `SCALLAMA_DENSE_DRAFT_REMEASURE=1` | Measure draft placement again, ignoring saved declines. |
| `SCALLAMA_DENSE_DRAFT_DEVICE=cpu\|cuda` | Force where the split draft runs. |
| `SCALLAMA_DENSE_TIMING=1` | Print per-phase timings and draft stats (forces fresh route timings). |

### Experts in a pass

Routers rank NaN as negative infinity after adding the bias; earlier experts win ties. With
`--exact`, CUDA can keep selection, grouping and products on the GPU for resident Q4_K, Q6_K,
Q4_0 and MXFP4 experts (up to 1,024 experts, 32 choices per token, 65,535 assignments per pass);
beyond that the host groups.

For Q4_K and Q6_K experts on cards with integer tensor cores, calibration also times grouped
products on a skewed batch of the layer's real weights, for mean loads of 8–128 rows per expert
and groups of 8–64 (32 at most with 16-bit inputs), against cuBLAS where available. Look for
`grouped Q4_K` or `grouped Q6_K` in the model description; `bench` prints the times. A saved
plan is kept until `tune` replaces it.

### Batches with a partial expert pool

With grouped integer tiles and no expert biases, the GPU chooses the top experts even when only
some are resident. The host reads only the chosen IDs (eight per row for Qwen4, instead of 256
scores) to update usage and check residency. If every choice hits, CUDA groups and mixes the
rows itself; a miss sends the shares to the host for the usual grouping, admission and
placement. Limits: 1,024 experts per layer, 32 choices per row, 65,535 per pass.

For CPU expert benchmarks, run `tools/measure/cpu_experts.sh MODEL 1 2 4 8 12` (set
`SCALLAMA_GGML_CPU` / `SCALLAMA_GGML_CPU_NATIVE` to compare with an external row library). For
encoder route checks, run `tools/measure/encoder-route-ab.sh all-minilm grouped`.

## Numerics in shared kernels

- **Normalization:** FP32, FP16 and quantized projections share one RMS calculation. Layer
  normalization repeats its reductions in double precision when the mean or variance overflows
  or the deviation is tiny against the mean.
- **Recurrent attention:** the tensor-core delta scan on 128-wide heads uses one FP16 scale per
  chunk; above a magnitude of 1,024 a block repeats its columns in token order.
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
  picks larger tiles; on GPT-OSS 20B that starts at 192 input rows. `SCALLAMA_EXPERTS=host` keeps
  grouping on the processor.
- Attention sinks enter the softmax once after slices merge
  ([GPT-OSS on CUDA](model-validation.md#gpt-oss-on-cuda)).

### HTTP output limits

HTTP streaming has bounded budgets: `SCALLAMA_SERVE_HANDOVER_ENTRIES` (256),
`SCALLAMA_SERVE_HANDOVER_BYTES` (≤ 1 MiB, scaled by heap), `SCALLAMA_SERVE_RESPONSE_BYTES`,
`SCALLAMA_SERVE_STREAM_WRITE_SECONDS` (10 s), `SCALLAMA_SERVE_PEER_POLL_MILLIS` (50 ms) and
`SCALLAMA_SERVE_WORK_SECONDS` (300 s). See [Serving limits](server.md).
