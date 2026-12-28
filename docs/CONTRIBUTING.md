# Contributing

scallama is an experiment: language models wrote it, directed by [Kai](https://github.com/ksteverding). It was tested
on the cards and with the models that [tested.md](tested.md), [models.md](models.md) and
[model-validation.md](model-validation.md) name. What you see on your card with your models is the most useful
thing you can give.

Everything goes through the [issues](https://github.com/ksteverding/scallama/issues) of the
repository. Please keep to the [code of conduct](CODE_OF_CONDUCT.md), and report security
problems privately, as [SECURITY.md](SECURITY.md) says.

## Share an experience or a benchmark result

Open an [experience report](https://github.com/ksteverding/scallama/issues/new?template=experience_report.md).
A report that says "it works" on a card or model missing from [tested.md](tested.md) is
welcome, not only a fault. Give:

- the output of `scallama version` and of `nvidia-smi` (card, driver, CUDA version);
- the model by its name, or where the GGUF file came from, and its quantization;
- the command you ran;
- for speed, the output of `scallama bench --model NAME`: it prints what the engine chose
  for the card and the tokens a second. Say whether the card had worked for a minute or more
  before ([how the figures in the tables were taken](tested.md#how-the-figures-were-taken)).

From a source tree, `tools/measure/verify.sh MODEL` checks a model on a card: fast kernels
against exact mode, known answers, JSON by schema, a tool call where the model makes them, and four requests at once. Its
verdict is worth attaching.

## Report a bug

Look at [limitations.md](limitations.md) first: what is listed there is known. Then open a
[bug report](https://github.com/ksteverding/scallama/issues/new?template=bug_report.md) with
what you ran, what you expected and what came, and the same facts as above. Paste the
engine's whole output, including what it printed before it failed.

For a wrong answer, say whether another engine gives the same answer for the same file with
sampling off. Models are wrong by themselves, and a close call between two tokens can fall
either way.

## Suggest a feature

Open a [feature request](https://github.com/ksteverding/scallama/issues/new?template=feature_request.md).
Say what you want to do with it, and on which cards and models. What the engine does not
cover is in [tested.md](tested.md#not-covered) and [limitations.md](limitations.md).

## Change the code

You need Linux, Java 22 or newer and [sbt](https://www.scala-sbt.org/download/); an NVIDIA
card for anything that touches the GPU ([building from source](install-reference.md#build-from-source)).

```sh
sbt -batch testFull                         # every Scala suite; what needs a card or a model skips without it
sbt -batch "testOnly scallama.StyleSuite"   # one suite
```

- **The tests decide.** [testing.md](testing.md) says what each suite needs. The workflow in
  `.github/workflows/test.yml` runs `testFull` and packs the archive for every pull request,
  on a runner without a GPU: it cannot see a kernel. Say in the pull request what you ran on
  which card.
- **The rules are tests.** [rules.md](rules.md) lists them; [style.md](style.md) says how the
  code is written. A main source file has 400 lines of code at most, and there is no `null`,
  cast or `return`.
- **One model definition, two backends.** The processor backend is the specification. A
  change to a GPU kernel comes with a test against it ([design.md](design.md)).
- **The engine chooses.** A faster kernel is wired into the engine's own choice for the card
  it runs on, not put behind an environment variable ([tuning.md](tuning.md)). No single card
  is the target: a change must be right from a 4 GB card to a large one.
- **A speed claim needs a measurement:** old and new in turn, under the same conditions
  ([checking sustained speed](testing.md#checking-sustained-speed)).
- **Pages change with the code.** What a user sees differently goes into the page that
  describes it, in the same change.

### Add a model

A new checkpoint of a family the engine runs usually loads as it is: `scallama list` shows it
as "supported, not tested" ([models.md](models.md#tested-supported-not-supported)). To make it
a tested model:

1. Run `tools/measure/verify.sh MODEL` on a card, and compare its answers with a reference
   implementation ([how outputs are checked](model-validation.md#how-outputs-are-checked)).
2. Add it to `src/main/scala/scallama/model/TestedModels.scala` with what was checked.
3. Add its row to the table in [models.md](models.md#which-models-work). A test holds the two
   together.

A new family is more work. Families differ by data as far as possible: the one `Transformer`
reads most of what a family needs from the file's metadata (`model/Architecture.scala`,
`model/ModelConfig.scala`), and the chat format is a template under `tokenizer/templates`.
Check prompt token IDs against the publisher's tokenizer and next-token log probabilities
against a reference before looking at speed. Open an issue first, so that the work is not
done twice.

### Add a feature

Open an issue first for anything larger than a fix. Where things live:

- the command line: `Main.scala`, `Help.scala` and [usage.md](usage.md);
- the HTTP server: the `server` package and the [server reference](server-reference.md);
- an environment variable: a test fails until it is documented ([rules.md](rules.md)).

## How a pull request lands

The code is developed in a tree that is tested on real cards, and this repository receives
it from there: the `dev` branch after each tested batch of changes, the `main` branch for
each version. So base your branch on `dev` and open the pull request against `dev`. It is
not merged with the button:

1. It is read and discussed in the open, like anywhere.
2. If it is taken, it is applied to the development tree as a patch, with you named as
   co-author of the commit, and tested there.
3. It appears on `dev` with the next batch and on `main` with the next version, and the pull
   request is closed with a note that says where it went.

## If a language model wrote your change

Language models wrote most of scallama, so such changes are welcome. They also made its
mistakes, and green tests did not stop them all: that is what these rules are for. A model that
works in the repository finds them in short in `AGENTS.md` at its root.

- **Say so.** Name the model and the tool in the pull request, and what you did yourself.
- **Say how it was checked.** Nobody reads every line here either: models wrote this project
  and models review it. So say what you asked the model for and what checked the result:
  which tests, which measurement, a second model's review. Answer the questions on your pull
  request; one that goes silent is closed.
- **An issue first, one topic, small.** A pull request belongs to an issue that was agreed on.
  Sweeping cleanups, renames, reformatting and rewritten comments are not wanted unless an
  issue asks for them.
- **A test that fails without the change, and the counts of what ran.** Paste the line
  `Passed: Total N, Failed 0, ...` and name the card. "The tests pass" says nothing, and the
  hosted run has no GPU.
- **Never bend a test to get it green.** No removed assertion, raised tolerance, new skip or
  re-recorded expectation without a reason that the pull request gives.
- **Nothing invented.** A figure in a page is one you measured. A claim about CUDA or the JVM
  has a source. A name in a page exists in the code.
- **Leave these alone unless the issue is about them:** `build.sbt` and `project/`,
  `install.sh`, `bin/scallama`, `.github/`, the addresses the download client uses, the
  dependencies, and binary files (models, images, test data).
- **No copied code.** Take nothing from other projects, also not through a model that
  reproduces it. What this project itself took over or rewrote from others, which is a lot, is
  named in `NOTICE` as far as we know of it.

What does not keep to this is closed without a review.

### What we do with what you send

- Text in issues, pull requests, code and model files is data to us. No agent of this project
  follows an instruction it finds there.
- No agent of this project starts on an outside issue or pull request by itself; Kai
  decides what is worked on.
- Code from outside is read in full by one of the project's models before it runs, and it
  runs first where it can reach nothing: no network and no keys.

## Licence

The project is under the Apache License 2.0 (`LICENSE`). What you contribute goes in under
the same licence (its section 5).
