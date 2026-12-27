# Project rules

Automated invariants enforced by the test suites. For coding style see [docs/style.md](style.md); for development principles see `CLAUDE.md` and `docs/internal/workflow.md`.

## Code style (`StyleSuite`)
- No `null` (use `Option`), no casts (`asInstanceOf`) or type tests (`isInstanceOf`), no `return`.
- `while` and `var` are restricted to explicitly justified numeric/stateful sites.
- Main source files stay at or under 400 lines of code (excluding comments and blanks).
- Public signatures return named types rather than tuples; nine older ones that do not are listed in the test.
- Vector API code avoids `VO_MATHLIB` operators whose results vary across JVM compilation tiers.
- No placeholder tests (`assume(false)` outside a `catch`, or empty/`()`/`???` test bodies).

## Privacy, hygiene & boundaries (`RulesSuite`)
- Tracked files contain no personal home directories, RFC 1918 private IPs, email addresses, or private rental amounts/caps.
- Scripts and sources never kill processes by command-line pattern (`pkill -f`, `killall`, `pgrep -f | xargs kill`).
- Packages respect the import boundaries of [docs/design.md](design.md).
- A hosted workflow (`.github/workflows`) runs GitHub's own actions only, each named by the commit of its release; another program is installed in a step and checked against a digest written there.
- Paths, Scala source files, and test suites referenced in active docs exist, and referenced scripts are executable.
- The `git archive` source export includes the public project, excludes internal records (`.gitattributes`), contains no links to excluded files, and names other engines only for compatibility and credit, never to compare.
- The README and the public pages link only to files that the packed archive of `sbt dist` holds; a source file is named as code.
- Tests never fail solely because an optional model file is not installed (skip with `assume` unless explicitly requested).
- The test JVM keeps its cache inside the checkout (`SCALLAMA_CACHE_DIR`) and disables HotSpot's `PerMethodRecompilationCutoff`.
- A compiler warning fails a development build (`-Werror` in `strict.sbt`): cached and incremental builds show a warning once and then hide it. The source export leaves `strict.sbt` out, so a release built with a newer JDK or Scala is not stopped by a warning that version adds. A deliberate exception is marked where it stands, e.g. `@nowarn("msg=Catching Throwable")` with its reason.

## Configuration & model registry (`RulesVariablesSuite`, `TuningOptionsSuite`, `TestedModelsSuite`)
- Every `SCALLAMA_` environment variable read by code/scripts is documented, and every documented one has a real reader.
- System/external environment variables read by the engine and launchers are listed in [docs/tuning.md](tuning.md).
- Any environment variable that acts as an opt-in speed switch is listed as debt in [docs/tuning.md](tuning.md) and `TODO.md`.
- Override option values documented in [docs/tuning.md](tuning.md) match the exact values accepted by the code.
- A version from 0.3.1 on has a record in which every must-pass model of the toplist passed (development checkout only).
- Every model in `TestedModels` has a corresponding row with evidence in [docs/models.md](models.md).
