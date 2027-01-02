# Tests

Run the tests from the root of the source tree. You need sbt, Java 22 or newer, Git
(for the source export checks) and a C++17 compiler (`c++`).

```sh
sbt -batch testFull                      # everything
sbt -batch "testOnly scallama.TextSuite" # one suite
```

A test skips itself where the card or the model that it needs is missing. `tools/test-models.sh` fetches the two
small models (0.9 GB) that the hosted workflow has: `qwen3:0.6b` and SmolVLM-256M.

Use `testFull` after editing CUDA kernels: the incremental `test` task can reuse a result
after a change to `kernels.cu`.

The tools under `tools/measure` have Python tests of their own. They need no GPU and no
models. The hosted workflow runs them all, `testFull` only one case of them, so run them by hand after a change there:

```sh
python3 -B -m unittest discover -s tools/measure -p 'test_*.py'
```

`test_launcher.py` starts a JDK 22 or newer, and `test_mxfp4_kernels.py` and
`test_iq_kernels.py` compile with `c++` and the headers of the C++ standard library.

A property test failure prints the property, its seed and a shortened sequence of steps
that reproduces it. The rules suites check the project rules in [rules.md](rules.md).

## What the suites cover

- **Rules, style and numerics** run on the processor without model files, most text tests too.
- **Model suites** compare real models with fixed references: next-token log probabilities
  from an independent FP64 pass, exact against fast CUDA, prompt token IDs against the
  publisher tokenizer. The method and bounds are in [model-validation.md](model-validation.md#how-outputs-are-checked).
- **Chat formats** are compared with the templates in the model files. `PublishedTemplatesSuite` holds
  prompts that publishers' own templates wrote (`tools/measure/template_reference.py` records them).
  `tools/measure/template_check.py` does the same with random conversations, in the hosted workflow for
  the templates in `src/test/resources/templates` and by hand for any model file
  ([below](#comparing-a-chat-format-with-the-models-template)).
- **CUDA source checks** in `scallama.cuda.KernelNumbersSuite` run without a card. They compare
  launch dimensions, expert table fields, buffer sizes and entry points in the kernel sources with the values Scala
  uses. Run this suite when changing either side. It reads the sources without compiling them.
- **Expert pairs** in `scallama.cuda.PairDecoderSuite` compile the Q2_K and Q3_K products for
  the host. Unit vectors pick out each weight for comparison with the processor, for one and two
  inputs. A card is still needed to check device loads and the sum across a warp.
- **Card suites** (`BackendSuite` and most of the `scallama.cuda` suites) check the GPU kernels
  against the processor or fixed values. Where a card lacks a kernel or way of computing, the case checks
  what the engine chose instead.
- **Memory suites** (`GrowWhileParkedSuite`, `SlotPressureSuite`) check failed growth, recovery
  and active requests without filling the card: some cases limit real CUDA memory, others run on
  the processor with an allowance.

For a whole model family on a card, `tools/measure/verify.sh MODEL` checks fast against
exact predictions, known answers, a JSON schema, a tool call where the model makes them,
repeated greedy runs and four requests together. Where a part of the experts is not on the card,
greedy runs may differ, and that check then counts as skipped.

## Comparing layer states

For a prompt, start with [`scallama lens --compare cpu`](usage.md#compare-two-readings).
It shows the residual after each layer and the words predicted there.

Use fixed token IDs, including any start token, to find the first block where
two runs differ. From a source checkout, try the two-layer example with
Python 3 (standard library only) and the processor. Give each output a new path.

```sh
mkdir -p target
python3 tools/reference/tiny_layers.py target/tiny.gguf target/reference.trace 1 4 1
sbt -batch "Test/runMain scallama.model.LayerCompare capture cpu target/tiny.gguf target/cpu.trace 1 4 1"
sbt -batch "Test/runMain scallama.model.LayerCompare compare target/reference.trace target/cpu.trace"
```

The Python program makes the weights and calculates the states in double
precision. To supply your own states, pass flat vectors in order to its
`write_trace` function. For two builds, keep the same GGUF and IDs and capture
a file with each. On a difference the command prints the location and exits
with status 1. For a numerical difference it also prints the index and both
values. Pass two more numbers to `compare` to set the absolute and relative
limits, in that order. Use `0 0` for equal numeric values.

| Capture mode | Records |
|---|---|
| `cpu` | All the states below |
| `cpu-layers` | Only `layer residual` after each visit, one vector per stream |
| `cpu-residuals` | Input, residuals after both blocks and logits |
| `cuda`, `exact` | The same as `cpu-residuals`, using fast or exact CUDA |

For a reference that exposes only the hidden state after each layer, use
`cpu-layers`. Write one record per visit and stream with `block` set to
`layer` and `state` to `residual`. Take the last layer before final normalization.
The Python example writes this subset with `--layers`.

For a card against the processor use `cpu-residuals`. For two kernel choices
use `cuda` with the existing [tuning overrides](tuning.md) on separate runs.
The tool reads a causal text decoder on one backend, one token at a time,
with native KV storage. It does not cover batched prompts, graph replay,
paged caches, split execution or sampling. Start with a few tokens. A full
trace writes every recurrent matrix at every step and can grow large.

For Nemotron 3.5 Lightning, start with the checked-in model and the IDs
`1 7 11 23 5 41 13 7`. On a card run
`sbt -batch "testOnly *MambaCudaSuite *LightningExpertsSuite *LightningCudaPassSuite"`.
Check that none skipped. They check the recurrence, expert products,
split prompts, simultaneous sequences, rewinds, forks and parked prefixes.
Then compare `cpu-residuals` with `exact` and `cuda` on identical IDs. A
match on direct IDs says nothing about chat formatting or the tokenizer.

For Bonsai, `tools/reference/tiny_bonsai.py` writes the two-layer model in
`src/test/resources/bonsai`. Use the IDs `1 4 1 5 9 2` and `cpu-residuals` to
check the first prompt in `logits.json`. Use the script's `--expand` option
for a reference run with F32 matrices to isolate the head order from rounding
of inputs to quantized products. `BonsaiSuite` checks the logits from both runs.

For the pictures of NemoChonk, `tools/reference/nemo_vision.py` (needs NumPy) computes in double
precision what `src/test/resources/nemochonk/vision.json` holds: a random two-block image encoder,
the values after each of its steps for three pictures, and the logits of the tiny decoder for four
prompts with pictures. `PixtralVisionSuite` compares the processor, and the card where there is one.

```sh
OPENBLAS_NUM_THREADS=1 python3 tools/reference/nemo_vision.py target/vision.json
cmp target/vision.json src/test/resources/nemochonk/vision.json
```

For Mistral 5 Flash's log-decay floor and logit-space router bias,
`tools/reference/nemo_flash.py` (needs NumPy) computes both operations in double
precision from the publisher's formulas into `src/test/resources/nemochonk/flash_math.json`.
`NemoOpsSuite`, `NemoDeltaSuite` and `NemoExpertsSuite` compare against it.

```sh
OPENBLAS_NUM_THREADS=1 python3 tools/reference/nemo_flash.py target/flash_math.json
cmp target/flash_math.json src/test/resources/nemochonk/flash_math.json
```

A trace holds one run in execution order. `LayerTrace.compare` reads one pair of
records at a time. It stops at the first different label or length, or value outside the limits.
A missing record or a nonfinite value fails, even if both runs produced NaN.
An empty or truncated file cannot pass.

### File format

Start with the ASCII line `scallama-layers 1`. Each record has one ASCII line
with eight fields separated by single spaces, followed immediately by the
payload. Every line ends with one LF byte.

```text
position token layer visit block state stream count
```

The payload is `count` little-endian IEEE 754 float32 values, with no padding
or newline. The next line starts at the next byte. Finish with `end` and LF.
Use decimal integers except for the two names `block` and `state`. Use at most
256 characters before the LF and 1 to 16,777,216 values per record.

`position` counts tokens from zero and `token` is the vocabulary ID. `layer` is
the physical layer of the weights. `visit` counts layer executions from zero
for this token, including each trip through a loop. Without a loop it equals
`layer`. Both are -1 for the input and output. `stream` counts residual streams
from zero and is zero for everything else. Keep the same records in the same
order in both files. A record header for a key of four values might read
`1 4 2 2 attention key 0 4`.

For each token write the following records in order. The names in the list
are the `block state` fields.

1. `input residual` holds the token embedding after embedding scaling and
   normalization, before the layer stack starts. Inkling 2 applies its own
   input gain when the stack starts.
2. For each visit write the states of its first block, then the second.
   - Attention writes `attention key` and `attention value` as stored for
     this position, head by head, after any normalization and rotation.
     For NemoChonk, first write `index key` after affine LayerNorm if the
     context needs an index. Each key represents one token.
     A borrower writes neither. Where Qwen4 keeps an index, first write
     `index key` (raw), then `index pooled` if the token completes a block.
   - A recurrent layer writes `recurrent history` at the n-gram layer,
     `recurrent window` for the convolution and `recurrent matrix` for
     linear attention. Omit empty states. History and window rows run
     oldest first. Matrix order is value head, value component, key component,
     with the last dimension contiguous.
   - Inkling 2 writes both KV rows and `attention window` (key, value,
     post-attention channels). Its `experts window` follows the attention
     residual. These windows keep each channel's history together, oldest first.
   - Write `attention residual` or `recurrent residual` after the first
     block, then `ffn residual` or `experts residual` after the second,
     including shared experts. Write one row per stream in increasing order,
     before any final output mix.
     NemoChonk writes three residual rows after each block. Where a layer has
     only a mixer, its three rows are the last of that visit.
     Nemotron Lightning has one residual per visit, after Mamba, attention or
     experts. Its Mamba window holds three raw xBC rows, oldest first. Matrix
     order is head, channel, state index. The last index is contiguous.
3. `output logits` holds the vocabulary row after the output projection,
   scaling and any soft cap.

### What counts as rounding

For every record compare the largest absolute difference with
`absolute + relative * scale`, where the scale is the largest absolute value
in either copy of that record. This catches a single bad entry in a long
key, value, convolution window or recurrent matrix without dividing by small
entries. For a residual or the logits, also compare the root mean square
(RMS) of the differences with the same formula using the larger of the two
RMS values as scale. This catches drift across the vector that one large
activation could otherwise hide. Each stream gets its own check.

The logit lens and `LayerCompare` read each stream in the same order and use
the same RMS distance. `LayerCompare` also sees the blocks inside a layer.
For Inkling 2 its last experts record precedes the final mix, which the lens
includes in the last layer.

The defaults are `1e-5` absolute and `1e-3` relative. The absolute term gives
near-zero rows some room for cancellation. The relative term allows about
two half-precision rounding errors at unit scale (half a step there is
2⁻¹¹). Accumulated error can exceed these diagnostic thresholds.
A low-precision product or a close choice between experts can cross them
without a defect. Check the first reported block at higher precision.

For `lens --compare`, let *d* be the relative RMS distance. The lens reports
*d* for each cell and checks its rise since the preceding layer read at the
same position and stream, starting from zero. For this check it treats RMS
errors up to `1e-5` as zero. It marks a rise over the larger of `0.001` and
eight times the median *d* at the first layer read, across positions and streams.
The RMS error must also exceed `1e-5 + 0.001 × scale`. A single selected layer has
only those trace limits. Eight is a heuristic to single out large jumps. Slow
drift and a difference already widespread at the first layer can go unmarked.

`LensResidualSuite` compares clean processor runs, then removes a query,
router, recurrent output or one Qwen4 injection row from the decoded weights.
`LensCompareCudaSuite` compares all pairs of processor, default CUDA and exact
CUDA readings on four small models. Run both with `sbt -batch "testOnly *LensResidualSuite *LensCompareCudaSuite"`
and check for skips.

## Comparing a chat format with the model's template

The engine writes prompts with formats of its own and does not run the template in the file. This
tool makes random conversations with tools, calls and reasoning, lets both write the prompt, and prints
the smallest conversations for which the texts or the token IDs differ. It needs Python with `jinja2`, and no card:

```bash
sbt cpuExpertClasspath
python3 tools/measure/template_check.py qwen3.5:0.8b granite4.2:3b
python3 tools/measure/template_check.py --published
```

With `--published` it takes the templates in `src/test/resources`, as the hosted workflow does. Add the
template of a new format there if its licence allows that. Otherwise it takes names from the model store, or JSON files with the `architecture`, `template`, `bos` and
`eos` of a model you do not have. Some differences are meant to be there. The tool holds a list of them with
the reasons, and does not print them.

## Counting CUDA calls without a card

With a C compiler (`cc`), run
`CUDA_VISIBLE_DEVICES= nice sbt -J-Xmx5g -batch "testOnly scallama.cuda.CountDriver*Suite"`.
`CountDriverSuite` builds the recording driver for a child JVM. It loads a five-layer Llama
from `SlidingWindowFixture` in exact mode, which leaves out timed choices. The driver
returns logits that pick token 3. No kernel runs, so the counts say nothing about
answers or elapsed time.

The four-token prompt gives the first output token. Each decode step gives one more.
The suite prints counts and byte totals and writes the calls in order to
`target/count-driver.trace`. A launch gives the kernel and its grid. A graph records
nodes when built and lists them again in insertion order on replay. One replay is
one driver submission. Waits count explicit synchronizations. Downloads are counted
separately even when they block.

A second JVM must give the same trace. A third adds a four-byte upload, a
`scale` launch and a context wait inside decode step 2. The suite checks the
three extra calls in order and every other call through that step.

The suite also runs two and four conversations in one pass, and one conversation that
writes while another reads its prompt. Four more suites count other cases in the same
way, each with the repeated run and the extra calls:

| Suite | What it counts |
|---|---|
| `CountDriverMoeSuite` | Mixtures with all experts on the card (Qwen3.5 MoE and Qwen3 MoE) in exact mode. |
| `CountDriverRecurrentSuite` | Linear attention and short convolutions: steps, saving the state, going back to it, and a second conversation that starts from it. |
| `CountDriverFastSuite` | Fast mode with Q4_K and Q6_K weights. It stores the choices that a load would time beforehand, so nothing is timed. |
| `CountDriverPartialMoeSuite` | A mixture with four experts on the card and twelve in host memory: uploads, streams, events and waits. |

Fast mode with experts in host memory is not counted: there, measured times decide which
experts are uploaded.

## Checking an older runtime

Build on Java 25 and point `JAVA22_HOME` at a Java 22 installation, then run the same
compiled classes on Java 22. Rebuilding with the older compiler can hide a binary mismatch
(for example, the function argument of `ScopedValue.Carrier.call` changed between
[Java 22](https://docs.oracle.com/en/java/javase/22/docs/api/java.base/java/lang/ScopedValue.Carrier.html)
and [Java 25](https://docs.oracle.com/en/java/javase/25/docs/api/java.base/java/lang/ScopedValue.Carrier.html);
the engine uses `Carrier.run` on both).

```sh
sbt -batch cpuExpertClasspath
"$JAVA22_HOME/bin/java" --enable-native-access=ALL-UNNAMED --add-modules=jdk.incubator.vector \
  -cp "$(cat target/cpu-expert-classpath)" org.junit.runner.JUnitCore \
  scallama.ScopedSuite scallama.DenseLoadingSuite
```

## Hardware and model files

Suites skip cases that need a missing card, model file or media tool. Set
`CUDA_VISIBLE_DEVICES=""` to run without a card on a machine that has one.

The full suite needs about 24 GB of host memory; on a smaller machine run one model suite at
a time. Cases that park conversations in host memory skip where the host cannot spare a GiB
beyond the eighth the engine keeps free.

| Suite | Needs |
|---|---|
| `BackendSuite` | An NVIDIA card and the CUDA libraries ([CUDA setup](install-reference.md#which-cuda)) |
| `EngineSuite` | `qwen3:0.6b`; other cases use `qwen3:0.6b-q8_0`, `llama3.2:1b`, `granite4.2:8b`, `gemma4:12b`, `gemma4:e2b`, `qwen3-embedding:0.6b`, `embeddinggemma-2:740m` ([getting a model](install-reference.md#getting-a-model)) |
| `DecisionSuite` | `qwen3:0.6b`, `kev:0.8b-q8_0`, `tev1:0.8b`, `nimble:9b`, `d3:2b`, `d1:3b`, `d1-omni:600m`, `clef-flash:9b` |
| `SmolVLMSuite` | SmolVLM-256M and SmolVLM-500M Q8_0 files and their F16 projectors in `${XDG_CACHE_HOME:-$HOME/.cache}/scallama/models` |
| `VideoSuite` | FFmpeg and FFprobe for the file-based cases |
| `EncoderParitySuite`, `EncoderContextSuite` | The encoder models in the local store; saved inputs and vectors in `tools/measure/fixtures`. `EncoderContextSuite` runs BGE-M3 at 8,192 positions, with `SCALLAMA_ENCODER_LONG=1` |

The rules and model registry suites skip checks that need private workflow scripts or
release records when those files are absent.

Compiled kernels and card trials are kept in the folder `kept` under the build's `target`,
one per checkout. A fresh checkout pays its kernel compiles and card trials once.

## Checking sustained speed

`tools/measure/against.sh` compares a candidate build with a reference build on the same
card. On an idle card, run `tools/measure/against.sh --record` on the reference build to keep
a card fixture, then `tools/measure/against.sh` on the candidate with the same weights. Keep
other builds, tests and GPU work idle during both. `COMMIT` labels a build in a source export
(default `export`); `MODELS` limits recording to the named models and keeps the other rows.

**How a sample is taken.** Each build warms its JVM cache once per model. Then each of five
samples is its own process that generates 1,500 tokens per request at widths 1, 2 and 4, after
waiting for the card to cool to `COOL_TO` (60 °C by default). The two builds take turns
(reference, candidate, candidate, reference, …), so both medians see
the same mix of card states. At each width the five rates are sorted and the lowest and highest
dropped; the spread is 100 × (fourth − second) / fourth.

**Prompt lookup is off in every timed run** (`SCALLAMA_LOOKUP=0`). Its gain depends on the text a
run happens to generate and can change a rate several times over. Kept rows end in `plain`;
rows without it were timed with lookup on and must be recorded again.

**Every sample records what the card did:** highest temperature, power against the limit, and
how often the driver lowered the clock for power or heat. Read a loss with that line beside it.

**The merge gate** decides by one request of four mid-size models: `mistral:7b`, `gemma2:9b`,
`granite4.2:8b` and `gemma4:12b` (two older and two recent families, different matrix widths).

| Result | Meaning | Exit status |
|---|---|---:|
| lost | median loss over 3% at one request on any of the four | fails |
| not decisive | a middle-three spread over 3% on either side; repeat once and keep both logs, a second such result fails | 4 |
| unavailable | the card lacks one of the four models, or the reference build predates the report | 3 |

The candidate must pass against the reference build and against any current kept figure.
Two and four requests are reported for information. `qwen3:0.6b` is too small to time (fixed
costs and scatter dominate); the gate only runs it once.

**The release check** compares all three widths with the kept figures. One request uses the
same limits, with `LOSS` (default 3%) as the loss limit. At two and four requests a loss
larger than `LOSS` counts as lost only if it also exceeds the middle-three spread on each side.
Recording needs a single-request spread within `LOSS`.

`against.sh` also reports differences in the kernel plans printed by `bench`; a changed plan can
explain a timing change. To compare two saved logs directly:
`awk -f tools/measure/plans.awk first.log second.log`. A failed build or invalid report fails
the check.

## Test settings

| Variable | What it changes |
|---|---|
| `SCALLAMA_SCRATCH` | Directory for measurement and test wrapper logs. |
| `SCALLAMA_ENCODER_CUDA` | Set to `1` to run the encoder checks on CUDA. |
| `SCALLAMA_ENCODER_HTTP` | Set to `1` to check the HTTP endpoints in the encoder suite. |
| `SCALLAMA_ENCODER_LONG` | Set to `1` for the full-context encoder checks. |
| `SCALLAMA_ENCODER_REFERENCE` | Directory of captured encoder responses. |
| `SCALLAMA_TEST_DENSE_ADMISSION` | Set to `1` to reject new GPU allocations after a dense split or a partial expert pool is ready. The check runs after each pass and at shutdown. Expert replacement within preallocated slots is allowed. Without it the engine allows the allocation and warns once. |
| `SCALLAMA_TEST_SMALL_MODELS` | Set to `1` after `tools/test-models.sh`: a test fails where the tests do not find the small models, which would skip otherwise. The hosted workflow sets it. |
| `SCALLAMA_TEST_ROUTES` | Set to `1` to print, for each layer of a processor run in `MoePrecision`, the experts of the last row, every row's set, and how far the last expert chosen is ahead of the first one left out. |
| `SCALLAMA_TEST_KV_CACHE` | Select `auto`, `native` or `q8` for the conversation cache in the `MoePrecision` GPU run. |
| `SCALLAMA_TEST_STRICT_KL` | Set to `1` to apply the ordinary error bound to every position in `Qwen3MoeLogitsSuite`. |
| `SCALLAMA_TEST_PLAN` | Set to `1` to print the compute plans selected in `MoePrecision`. |
| `SCALLAMA_TEST_BENCH_PLAN` | Set to `1` to calibrate `MoePrecision` for a 1,024-row batch. |
| `SCALLAMA_BENCH_PACKED` | Prepared weights file to map in `CpuExpertBench`. |
| `SCALLAMA_PROPERTY_CASES` | Number of cases per property test; each case is checked against every property of the test. The default seed is fixed so failures can be repeated. |
| `SCALLAMA_KV_GROWTH` | `host`: a conversation cache grows by way of host memory. |
| `SCALLAMA_KERNEL_CODE` | `ptx`: compile and keep the kernels as PTX instead of code for the card. |
| `SCALLAMA_GGML_CPU`, `SCALLAMA_GGML_CPU_NATIVE` | Libraries with the row products of ggml, for `tools/measure/cpu_experts.sh` to compare with. |

### Timing and the start script

None of these is needed to use the engine. The first three slow it down or fill its log.

| Variable | What it does |
|---|---|
| `SCALLAMA_PROFILE` | `1` times every kernel and prints the times at the end. `passes` also reports each prompt pass for a single request, including the time outside the timed operations. |
| `SCALLAMA_DENSE_TIMING` | `1`: for a model that is split between card and processor, print the time of each phase and what the draft did. The routes are timed anew. |
| `SCALLAMA_ENCODER_TIMING` | `1`: log the stages of a request to an encoder (with `SCALLAMA_PROFILE=0`). |
| `SCALLAMA_LAUNCHER`, `SCALLAMA_VECTOR_RECORD` | Set by `bin/scallama` itself: how it was started, and the file in which a load asks for a restart with vectors; the request for a larger heap goes into a file beside it. Leave both unset. |
