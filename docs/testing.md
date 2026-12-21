# Tests

Run the tests from the root of the source tree. You need sbt, Java 22 or newer, and Git
(for the source export checks).

```sh
sbt -batch testFull                      # everything
sbt -batch "testOnly scallama.TextSuite" # one suite
```

Use `testFull` after editing CUDA kernels: the incremental `test` task can reuse a result
after a change to `kernels.cu`.

The Python tests under `tools/measure` need no GPU and no models. Run them by hand from
the root of the source tree:

```sh
python3 -B -m unittest discover -s tools/measure -p 'test_*.py'
```

`tools/measure/test_launcher.py` starts a real JDK 22 or newer for the case that dumps
threads. `tools/measure/test_mxfp4_kernels.py` compiles the unpackers with `c++` and the
C++ standard library headers. Hosted CI runs `sbt -batch testFull` only.

A property test failure prints the property, its seed and the shortest sequence of steps
that reproduces it. The rules suites check the project rules in [rules.md](rules.md).

## What the suites cover

- **Rules, style, text and numerics** run on the processor without model files.
- **Model suites** compare real models with fixed references: next-token log probabilities
  from an independent FP64 pass, exact against fast CUDA, prompt token IDs against the
  publisher tokenizer. The method and bounds are in [model-validation.md](model-validation.md#how-outputs-are-checked).
- **Card suites** (`BackendSuite` and the `scallama.cuda` suites) check each GPU kernel
  against the processor. Where a card lacks a kernel or way of computing, the case checks
  what the engine chose instead.
- **Memory suites** (`GrowWhileParkedSuite`, `SlotPressureSuite`) use real CUDA memory with
  a fixed arena allowance to check failed growth, recovery and active requests without
  filling the card.

For a whole model family on a card, `tools/measure/verify.sh MODEL` checks fast against
exact predictions, known answers, a JSON schema, a tool call, repeated greedy runs and four
requests together.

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
| `DecisionSuite` | `kev:0.8b-q8_0`, `tev1:0.8b`, `nimble:9b`, `d3:2b`, `d1:3b`, `d1-omni:600m`, `clef-flash:9b` |
| `SmolVLMSuite` | SmolVLM-256M and SmolVLM-500M Q8_0 files and their F16 projectors in `${XDG_CACHE_HOME:-$HOME/.cache}/scallama/models` |
| `VideoSuite` | FFmpeg and FFprobe for the file-based cases |
| `EncoderParitySuite`, `EncoderContextSuite` | The encoder models in the local store; saved inputs and vectors in `tools/measure/fixtures`. `EncoderContextSuite` runs BGE-M3 at 8,192 positions |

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
(reference, candidate, candidate, reference, …) under one measurement lock, so both medians see
the same mix of card states. At each width the five rates are sorted and the lowest and highest
dropped; the spread is 100 × (fourth − second) / fourth.

**Prompt lookup is off in every timed run** (`SCALLAMA_LOOKUP=0`). Its gain depends on the text a
run happens to generate and can change a rate several times over. Kept rows end in `plain`;
rows without it were timed with lookup on and must be recorded again.

**Every sample records what the card did:** highest temperature, power against the limit, and
how often the driver lowered the clock for power or heat. Read a loss with that line beside it.

**The merge gate** times one request of four mid-size models: `mistral:7b`, `gemma2:9b`,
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
the check at once.

## Test settings

| Variable | What it changes |
|---|---|
| `SCALLAMA_SCRATCH` | Directory for measurement and test wrapper logs. |
| `SCALLAMA_ENCODER_CUDA` | Set to `1` to run the encoder checks on CUDA. |
| `SCALLAMA_ENCODER_HTTP` | Set to `1` to check the HTTP endpoints in the encoder suite. |
| `SCALLAMA_ENCODER_LONG` | Set to `1` for the full-context encoder checks. |
| `SCALLAMA_ENCODER_REFERENCE` | Directory of captured encoder responses. |
| `SCALLAMA_TEST_DENSE_ADMISSION` | Set to `1` to reject new GPU allocations after a dense split or a partial expert pool is ready. The check runs after each pass and at shutdown. Expert replacement within preallocated slots is allowed. Without it the engine allows the allocation and warns once. |
| `SCALLAMA_TEST_ROUTES` | Set to `1` to print, for each layer of a processor run in `MoePrecision`, the experts of the last row, every row's set, and how far the last expert chosen is ahead of the first one left out. |
| `SCALLAMA_TEST_KV_CACHE` | Select `auto`, `native` or `q8` for the conversation cache in the `MoePrecision` GPU run. |
| `SCALLAMA_TEST_STRICT_KL` | Set to `1` to apply the ordinary error bound to every position in `Qwen3MoeLogitsSuite`. |
| `SCALLAMA_TEST_PLAN` | Set to `1` to print the compute plans selected in `MoePrecision`. |
| `SCALLAMA_TEST_BENCH_PLAN` | Set to `1` to calibrate `MoePrecision` for a 1,024-row batch. |
| `SCALLAMA_BENCH_PACKED` | Prepared weights file to map in `CpuExpertBench`. |
| `SCALLAMA_PROPERTY_CASES` | Number of cases per property test; each case is checked against every property of the test. The default seed is fixed so failures can be repeated. |
