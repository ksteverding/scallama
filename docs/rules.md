# Project rules

Automated invariants enforced by the test suites. For coding style see [docs/style.md](style.md); for development principles see `CLAUDE.md` and `docs/internal/workflow.md`.

## Code style (`StyleSuite`)
- No `null` (use `Option`), no casts (`asInstanceOf`) or type tests (`isInstanceOf`), no `return`.
- Tokens are ranked by `Top`, never by a `sortBy` on the logits: a ranking written by hand has its own order for equal scores and for NaN.
- No `ListMap`, which walks all its entries for each one it finds: a map that keeps its order is a `VectorMap`.
- `while` and `var` are restricted to explicitly justified numeric/stateful sites.
- A command's options reach an engine through `EngineArgs`: no other place makes `EngineOptions` from them.
- `CudaBackend(...)` in the engine says what becomes of stable batching: its default is for the tests.
- What a request says is encoded as text: a `PromptText`, or `parseSpecial = false`. Else a special token that is written in it counts.
- The sources whose scratch memory `DenseWorkspace` plans (`Recurrent`, `Attention`, `Kernels`) take no more of it besides: the plan would count too little.
- An option that a message names is one the program has.
- The block that counts itself last, and then reads what the others wrote, counts with an atomic that orders memory (`atom.acq_rel`), not with `atomicAdd`.
- What a sequence keeps on the device beside its cache is asked with `ModelConfig.statePlanes`, which counts the indexer's keys too. `devicePlanes` counts one part and is called only where the test says.
- A scoped value is given by `withValue` or `run`, not by `call`: that method has another type in Java 25, and a jar built there fails on Java 22 to 24.
- A model's buffers are allocated when it is made, not by a `lazy val` at first use: the plan of the card's memory would not see them.
- Text from outside (a request, the command line, a file) goes into a message through `Message.plain`: it may hold the mark that stands for a picture.
- Another shape or a part of a tensor is a `copy` of it. A new `TensorInfo` in the format of another loses the factors of NVFP4 and F8_E4M3.
- An optional kernel that is not there is an error or another way, never passed over (`foreach`): what it should have written would keep its old contents.
- Free host memory is asked of `HostRoom` or `SharedMemory`, not of `HostMemory.available`: a card that shares the memory has taken a part of it.
- A wait sleeps. Only the wait for an upload spins (`Thread.onSpinWait`).
- Main source files stay at or under 400 lines of code (excluding comments and blanks).
- Public signatures return named types rather than tuples; nine older ones that do not are listed in the test.
- Vector API code avoids `VO_MATHLIB` operators whose results vary across JVM compilation tiers.
- A suite that asks for a card extends `CardSuite`, whose time limits are longer on the software card.
- No test waits inside `assert`, whose lock would keep the test's other threads from theirs: `assertWaited` waits first.
- No placeholder tests (`assume(false)` outside a `catch`, or empty/`()`/`???` test bodies).

## Rules on typed code (`TypedRulesSuite`)
The suite reads the trees that the compiler writes beside the classes, so it knows the type of every value. Each rule has a sample in `TypedSamples.scala` that it must find.
- An allocation takes no product of `Int`s: `Sizes.elements(rows, width)` refuses what an `Int` cannot hold, where `rows * width` would allocate a small buffer that is then written past its end. In the packages of the models and of their pictures and sound that also holds for a product that first gets a name, a field of a class is no product of two `Int`s unless `Math.multiplyExact` makes it, and what is required of a product there is asked with a factor as `Long`.
- A product is widened before it is computed (`rows.toLong * width`), not after.
- Code that reads a model file (the package `scallama.gguf` and every source whose name ends in `Config`) multiplies no two `Int`s unchecked: a file may say anything, and a product that wraps around reads its tensors at the wrong places.
- Outside `scallama.cuda` a memory fault is matched as `MemoryFault`, which every backend raises, never as `CudaError`.
- A `CudaError` is not caught without asking which one it is: a terminal fault must reach the engine.
- A call to the driver is not wrapped in a `Try` whose failure is thrown away: `CudaError.optional` gives `None` where the driver will not say, and lets a lost card be known.
- What a whole collection comes to (`max`, `sum`, `distinct`) is worked out before a pass over the same collection, not again for each of its elements.
- Code asks whether the device is `Cpu`, never whether it is `Cuda`: `Auto` takes the card too, and a condition on `Cuda` leaves it out.
- A match on `StrictToolFormat` or `KvCacheType` names every case, or its last branch refuses: a new case must not take a default unseen.

## Everything in turn
- `RequestMatrixSuite`: each field of each request, missing or with a value it does not expect, is answered or refused with a message for the caller; no such request makes the server fail or changes the next answer. What a protocol documents as a field's default is accepted on its route, and a field that counts takes no fraction.
- `ModelFileMatrixSuite`: a model file with one entry or tensor missing, of another type or at an edge is served or refused by name. New families join it through `Family.everyFamily`, and the next two through `Family.All`.
- `SimulationSuite`: random clients (turns, stop strings, JSON, log probabilities, clients that leave) against an engine with random settings get the text that the model alone gives, whatever is shared, parked, drafted or batched. On the software card, also on the oldest generation and on one that shares the host's memory, with so little memory that layers stay on the processor, and with refused allocations; everything is given back at the end. An answer that a rounding of the weights changes in the same way is not wrong. A failure names its case; `SCALLAMA_SIMULATE=FROM-TO` runs others. Three lists are complete or the suite fails: every option of the engine is drawn or named with a reason (`Scenario.Fixed`), every architecture has a small model or is named with what looks after it (`Family.Without`), and every weight type is in a model (`EveryType`). An exact engine is held to the scores of the processor. A model with a drafter must have drafted in its cases, with `adapting = false`, because by its clock the engine hardly ever drafts for models this small.
- `DrawnLayersSuite`: one layer at a time with shapes drawn at random (width and number of heads, layers beside others of any width, windows, several conversations, pages, each form of the cache, and experts of every weight type in every form) gives on each kind of card what the processor gives. A model file has a few shapes only, and the way through the kernels goes by the shape.
- `DrawnProductsSuite`: products of matrices of every weight type with inputs of any number and size, by every way that the card has for them, against sums in double precision. The bound is what the rounding of that way allows, also near both ends of what a float can hold where the way reaches so far.
- `DrawnBlocksSuite`: attention that reads chosen blocks, in shapes drawn at random: which blocks a row chooses and what it reads from them are the processor's, also with queries, keys and values near the ends of what a float can hold.
- `DrawnSessionsSuite`: whatever is done to sequences side by side (read in pieces, marked, cut back, begun with what another has read, a draft checked, read together), each goes on as a new one does that reads the same text, for each family, whole and with its layers divided over two backends. What is refused changes nothing, also where no cache can grow. A pass that breaks off anywhere, and a cache that is lost while it is made larger, leave a beginning of the text or nothing, also in a sequence that has forgotten its oldest rows.
- `PlannedPoolsSuite`: for thousands of drawn sizes, what the expert pools plan fits together on the card: the pools in whole pages, the workspace, the address tables that come later and the code that a library loads. Room that is left is offered.
- `SampledDraftsSuite`: a drafter may not change what a model says. With a seed the answer is the same with a drafter as without one; without a seed every letter comes as often at every place, over thousands of drawn answers. A test in which hardly anything was drafted fails, because it would prove nothing.
- `CallRoundTripSuite`: a tool call that a template writes into the history is read back the same from an answer: whole, cut into pieces anywhere, as a stream of its arguments, and never as finished where the answer ends in the middle. Each format with tools is in it, which the test checks against the classes that exist, with arguments of every declared kind and texts full of quotes, brackets and tags. A call after the thoughts is a call; one that is only thought of, has no name or lacks its end is none.
- `SteeredCallsSuite`: the grammar that steers a model allows the calls that its template writes, token by token: offered, demanded or named, strict or ordinary, after a thought or an aside, and beside a schema for the answer. The other way round, random text that the grammar of strict tools lets through is read back as a call of one of them, with an object as its arguments.
- `DrawnStreamsSuite`: for drawn answers with thoughts, asides, text and calls, the pieces of the stream put together, the whole answer and what the model said are the same, for the endpoints of Responses, Messages and chat completions.
- `SmallestCardSuite`: on the smallest software card on which a model starts, all slots fill their contexts at the same time and nothing runs out of memory. What the engine reckons at its start is what it takes.
- `AnswerTextSuite`: a model that samples any token of its vocabulary, through a whole engine: no marker of a picture gets into the text of an answer.
- `UnaskedContextSuite`: where nobody asks for a context, a card that holds 8,192 positions in the native format keeps it, and a card with room gives every family all the positions that it was trained for.
- `VideoRoomSuite`: with less room the pictures of a video get smaller, and there are fewer of them only where the smallest do not fit, for each way of showing a video.
- `CacheFormatsSuite`: each form of the cache with each family on `cpu`, `cuda` and `auto`: taken at the start and then by a prompt that fills the context, or refused at the start with the option's name.
- `SessionShortageSuite`: a card that refuses any one of the allocations of a new sequence holds afterwards what it held before.
- `StartsSuite`: for each family and form of the cache, with prefixes shared, the first request finds every kernel built.
- `UnaskedChoicesSuite`: from a small card to a large one, the cache never turns from the native format to 8 bits, no slot's context gets shorter and no drafter drops out; with plenty of memory nothing is given up.
- `HostedTestsSuite`: a test that needs a large downloaded model never runs in the hosted workflow, so a fault it knows can come back unseen. They are counted by file in `src/test/resources/tests-not-hosted.tsv`, and the counts only fall: a new test takes a small model of a fixture or one of the two that `tools/test-models.sh` fetches there.

## Kernels without a card (`tools/softcard`)
- The hosted workflow runs all tests a second time on a card that the processor plays: `tools/softcard/build.sh DIR`, then the tests with `CUDA_HOME=DIR`. Kernels are compiled as C++ and run thread by thread. A write past an allocation or, also through a pointer, past an array that the threads of a block share, an index past an array, an address that is no multiple of the size of its value, a shift by more bits than a number has, a missing barrier, an unwritten value and threads that wait for each other become errors. `check.cpp` shows for each of them that the software card still sees it.
- It refuses what a card refuses (a grid with more than 65,535 rows of blocks, a block with more than 48 KiB of shared memory that was not asked for, or with more than that kind of card has; an instruction that came with a later generation than the kernel is compiled for), lets fewer blocks of a kernel that reads pages fit at once, as some compilers do, and as a card that is part of the host calls only half of its room free, as such a driver does.
- The threads of a block run forwards or backwards, and in two of four launches one warp goes as far as it can before the others start. So a value that one warp overwrites while another has still to read it gives a wrong number there.
- The card's own queue and each stream do their work as late as the calls allow. A copy on a stream of its own that no kernel was told to wait for comes too late every time, one that was not told to wait for the kernels before it overwrites what they still read, and memory of the host that is given back or written again before its copy is done is noticed. What waits for what is as [NVIDIA describes it](https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html).
- It says nothing about speed, so nothing is timed on it: of several ways an engine takes the first, and the drawn suites deal out another to each case (`DealtTrials`). A timer that a test gives a clock of its own goes by that clock, and a suite about the timing itself says `byTheClock`. A test about time or about NVIDIA's compiler skips there: `assume(!SoftCard.present, SoftCard.Reason)`.
- It takes a hundred times as long as a real card. A test that crosses many cases takes there a part of them that still has each value of each (`SoftCard.spread`), or smaller numbers that ask the same.

## Text of the kernels (`KernelTextSuite`)
- A float becomes a half through `saturated()` or with a limit of 65504 beside it. The few other places are listed in the test, each with the reason why it is right.
- No kernel counts in `long`, which has 32 bits on Windows: `size_t` or `long long`.
- A barrier written in assembler (`bar.sync`, `membar`) names `"memory"`: without it the compiler may move shared reads and writes past it.

## Privacy, hygiene & boundaries (`RulesSuite`)
- Tracked files contain no personal home directories, RFC 1918 private IPs, email addresses, or private rental amounts/caps.
- Scripts and sources never kill processes by command-line pattern (`pkill -f`, `killall`, `pgrep -f | xargs kill`).
- Packages respect the import boundaries of [docs/design.md](design.md).
- A hosted workflow (`.github`) runs GitHub's own actions only, each named by the commit of its release; another program comes from the signed archive of the runner's system, or is checked against a digest written in its step.
- A hosted workflow starts sbt with `--server`. Otherwise the process that an earlier step left behind answers, without the card and without the part of the tests that the step names, and all that needs a card skips. The job also fails when no test ran a kernel (`lib64/used`).
- The hosted workflow runs every `test_*.py` of `tools`, found by its name. A test that nothing starts breaks without being noticed.
- Paths, Scala source files, and test suites referenced in active docs exist, and referenced scripts are executable.
- The `git archive` source export includes the public project, excludes internal records (`.gitattributes`), contains no links to excluded files, and names other engines only for compatibility and credit, never to compare.
- The README and the public pages link only to files that the packed archive of `sbt dist` holds; a source file is named as code.
- Tests never fail solely because an optional model file is not installed (skip with `assume` unless explicitly requested).
- The test JVM keeps its cache inside the checkout (`SCALLAMA_CACHE_DIR`) and disables HotSpot's `PerMethodRecompilationCutoff`.
- A compiler warning fails a development build (`-Werror` in `strict.sbt`): cached and incremental builds show a warning once and then hide it. The source export leaves `strict.sbt` out, so a release built with a newer JDK or Scala is not stopped by a warning that version adds. A deliberate exception is marked where it stands, e.g. `@nowarn("msg=Catching Throwable")` with its reason.

## Configuration & model registry (`RulesVariablesSuite`, `RulesFieldsSuite`, `TuningOptionsSuite`, `TestedModelsSuite`)
- Every `SCALLAMA_` environment variable read by code/scripts is documented, and every documented one has a real reader.
- System/external environment variables read by the engine and launchers are listed in [docs/tuning.md](tuning.md).
- Every field and figure that a guide of the server names in code style (`like_this`) is in a string of the engine's sources.
- Any environment variable that acts as an opt-in speed switch is listed as debt in [docs/tuning.md](tuning.md) and `TODO.md`.
- Override option values documented in [docs/tuning.md](tuning.md) match the exact values accepted by the code.
- A version from 0.3.1 on has a record in which every must-pass model of the toplist passed (development checkout only).
- Every model in `TestedModels` has a corresponding row with evidence in [docs/models.md](models.md).
