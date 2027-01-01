package scallama

import java.nio.file.{Files, Path}
import scallama.RulesFiles.{isScala, isShell, linesOf, tracked}
import scallama.RulesPatterns.Allowed

/** Holds the tracked files to the rules of `docs/rules.md` and `docs/design.md` that live as
  * prose and that a program can check. Each test names, for every offence, the file, the line
  * and the rule, so that a coder can mend it without reading this file. A failure is a
  * decision: the file changes, or the rule gets an exception with a reason, here.
  *
  * The environment variables are held by `RulesVariablesSuite`.
  */
class RulesSuite extends RulesHolds:
  test("the tracked files are read") {
    assume(RulesFiles.tracked.nonEmpty, "the tracked files are not where the tests run")
    assert(tracked.contains("README.md") && textFiles.length > 10000, s"${tracked.size} files, ${textFiles.length} lines")
  }

  private lazy val textFiles: Seq[Line] = tracked.flatMap(RulesFiles.lines)

  // Nothing tracked names a home directory, a private network or a mail address

  private val rootPath = ("/ro" + "ot").r

  /** What the rule lets through. Two recorded logs of rented instances are here; a case that
    * is legitimate (a placeholder in a document, an address in a tokenizer fixture) is added
    * with the file it is in and the reason.
    */
  private val homeAllowed: Seq[Allowed]    = Seq(
    // Recorded output of Ollama on rented instances, kept as it was written: the paths are the instance's, not ours.
    Allowed("research/experiments/ollama18/results/gemma4-first-ollama-warm.txt", rootPath, "a recorded log of a rented instance"),
    Allowed("research/experiments/ollama18/results/gemma4-ollama-warm.txt", rootPath, "a recorded log of a rented instance"),
  )
  private val addressAllowed: Seq[Allowed] = Seq.empty
  private val mailAllowed: Seq[Allowed]    = Seq.empty

  private def named(rule: String, find: String => Seq[String], allowed: Seq[Allowed]): Unit =
    val offences = for
      line  <- textFiles
      found <- find(line.text)
      if !allowed.exists(_.lets(line, found))
    yield s"${line.where}: '$found' -- $rule"
    holds(rule, offences)

  test("no tracked file names a home directory") {
    named("docs/rules.md: no tracked file names a home directory; write $HOME or a placeholder such as the name 'you'", RulesPatterns.homeDirectories, homeAllowed)
  }

  test("no tracked file names an address in a private network") {
    named("docs/rules.md: no tracked file names an address in a private network; use a placeholder host name", RulesPatterns.privateAddresses, addressAllowed)
  }

  test("no tracked file names a mail address") {
    named("docs/rules.md: no tracked file names a mail address; leave it out or describe it", RulesPatterns.mailAddresses, mailAllowed)
  }

  // Nothing tracked names an amount of money of a rental

  /** What the rule lets through: the public prices of an offer, in the documents that quote
    * them, each with its reason. A rate an hour or a gigabyte is a price anyone may read; what
    * this project paid or may spend is in `private/`, not here.
    */
  private val moneyAllowed: Seq[Allowed] = Seq(
    Allowed("docs/internal/testing-comparisons.md", RulesPatterns.publicPrice, "the rental page quotes the public prices of the offers it booked"),
    Allowed("docs/internal/testing-comparisons.md", RulesPatterns.commandBound, "the rental command's example of its own per-run bound, under the owner's cap"),
    Allowed("docs/performance.md", RulesPatterns.publicPrice, "the performance page quotes the public download price of an offer it did not run"),
    Allowed("research/other-engines-magnitude.md", RulesPatterns.publicPrice, "the experiment records the public price of the card it ran on"),
    Allowed("tools/rent/offers.sh", RulesPatterns.publicPrice, "the offer tool's example says what a public rate and a download cost"),
    Allowed("tools/rent/run.sh", RulesPatterns.commandBound, "the rental command's example of its own per-run bound, under the owner's cap"),
    Allowed("research/experiments/ollama18/", RulesPatterns.commandBound, "the rented experiment's command line gives its own per-run bound, under the owner's cap"),
    Allowed("research/experiments/pascal/", RulesPatterns.commandBound, "the rented experiment's command line gives its own per-run bound, under the owner's cap"),
    Allowed("research/experiments/gate2/results/", ".+".r, "recorded model answers: their amounts are the models' arithmetic, not this project's spending"),
    Allowed("research/experiments/model-routing/results/", ".+".r, "recorded model answers: their amounts are the models' arithmetic, not this project's spending"),
  )

  test("no tracked file names an amount of money of a rental") {
    val rule = "docs/rules.md: no amount of money, total or cap of rentals in a tracked file; the ledger and the cap stay in private/"
    val offences = for
      line  <- textFiles
      found <- RulesPatterns.rentalAmounts(line.text)
      if !moneyAllowed.exists(_.lets(line, found))
    yield s"${line.where}: '$found' -- $rule"
    holds(rule, offences)
  }

  test("the check for an amount of money finds a rental's total and lets a public price be") {
    val sign   = "$"
    val total  = sign + "20"
    val cents  = sign + "0.283/hour"
    val bound  = "--max-" + "usd " + "0.30"
    assertEquals(RulesPatterns.rentalAmounts(s"the rentals cost $total in total"), Seq(total))
    assertEquals(RulesPatterns.rentalAmounts(s"the cap of the rentals is $total"), Seq(total))
    assertEquals(RulesPatterns.rentalAmounts(s"a rental with $bound"), Seq(bound))
    assertEquals(RulesPatterns.rentalAmounts(s"a file of $total bytes"), Nil)
    assertEquals(RulesPatterns.rentalAmounts("$1 and ${VAR} and $name are shell text"), Nil)
    for price <- Seq(cents, "USD " + "0.039 a GB", "0.04 " + "USD a GB", "USD " + "0.202 an hour") do
      assert(RulesPatterns.publicPrice.matches(price), price)
    assert(!RulesPatterns.publicPrice.matches(total), "a total is a public price")
    assert(RulesPatterns.commandBound.matches(bound))
    assert(!RulesPatterns.commandBound.matches("USD " + "12"), "a bare amount is a command bound")
    val privateTotal = Line("TODO.md", 1, s"the rentals cost $total in total")
    assert(!moneyAllowed.exists(_.lets(privateTotal, total)), "a private total in another document is let through")
    val quoted = Line("docs/internal/testing-comparisons.md", 1, s"an offer listed at $cents")
    assert(moneyAllowed.exists(_.lets(quoted, cents)), "a public price in the rental page is refused")
    val folder = Allowed("research/experiments/gate2/results/", ".+".r, "recorded model answers")
    assert(folder.lets(Line("research/experiments/gate2/results/x.jsonl", 1, "x"), total))
    assert(!folder.lets(Line("research/experiments/gate2/x.jsonl", 1, "x"), total), "a folder lets another folder through")
  }


  test("the patterns of those rules find what they are for and let a placeholder be") {
    val home = "/ho" + "me/"
    assertEquals(RulesPatterns.homeDirectories(s"cd ${home}alice/work and ${home}you/work and ${home}USER/x and $$HOME/x"), Seq(s"${home}alice/"))
    assertEquals(RulesPatterns.homeDirectories("see /Us" + "ers/bob/x"), Seq("/Us" + "ers/bob/"))
    val root = "/ro" + "ot"
    assertEquals(RulesPatterns.homeDirectories(s"cd $root/work, x=$root and ($root) then $root.\n"), Seq.fill(4)(root))
    assertEquals(RulesPatterns.homeDirectories(s"cc -I$root/k and ${"$"}{DIR:-$root/x} and (-L$root/lib)"), Seq.fill(3)(root))
    assertEquals(RulesPatterns.homeDirectories(s"foo-b$root/x src/main$root/x ./$root/x $$HOME$root ~$root $root-fs ${root}ed https://host$root/x"), Nil)
    assertEquals(RulesPatterns.homeDirectories("C:" + "\\" + "Us" + "ers" + "\\" + "carol"), Seq("C:" + "\\" + "Us" + "ers" + "\\"))
    val inside = Seq(("10.", "1.2.3"), ("172.", "16.0.9"), ("172.", "31.255.1"), ("192.", "168.0.10")).map(_ + _)
    assertEquals(RulesPatterns.privateAddresses(inside.mkString(" and ")), inside)
    assertEquals(RulesPatterns.privateAddresses("127.0.0.1 0.0.0.0 172.32.0.1 8.10.1.2.3 1.10.2.3.4 192.169.1.1 10.1.2 version 3.10.1.2"), Nil)
    assertEquals(RulesPatterns.mailAddresses("write to a.b" + "@example.org, not to " + "@here or there@ or x@y"), Seq("a.b" + "@example.org"))
  }

  // No process is stopped by a pattern

  private val stopRule = "docs/rules.md: stop engines by process (`pgrep -x java`, or by the process id the script started), never by a pattern: the pattern matches the shell that calls it"

  test("no shell script and no Scala source stops processes by pattern") {
    val code     = tracked.filter(file => isScala(file) || isShell(file))
    val offences = linesOf(code.contains).filterNot(line => RulesPatterns.isComment(line.text)).filter(line => RulesPatterns.stopsByPattern(line.text))
    holds(stopRule, offences.map(line => s"${line.where}: '${line.text.trim}' -- $stopRule"))
  }

  test("the pattern for stopping by pattern finds the forms and lets the exact name be") {
    val kill = "pk" + "ill"
    val all  = "kill" + "all"
    val look = "pg" + "rep"
    assert(Seq(s"$kill -f foo", s"  $kill -9 -f foo", s"$kill -9f foo", s"$kill --full foo", s"$all java", s"$look -f foo | xargs kill", s"kill $$($look -f foo)").forall(RulesPatterns.stopsByPattern))
    assert(Seq(s"$kill -x ollama", s"$kill -P $$job; kill $$job", s"$look -x java", s"$kill -x java; ls -f", "kill -9 $job").forall(!RulesPatterns.stopsByPattern(_)))
  }

  // Import boundaries (docs/design.md)

  /** A package that may not know another, with the sentence of `docs/design.md` it comes from. */
  private final case class Boundary(from: String, mayNotKnow: Seq[String], because: String)

  private val everything = Seq("gguf", "tokenizer", "model", "backend", "cpu", "cuda", "vision", "audio", "video", "decision", "sampling", "server", "pull")
  private val machineSide = Seq("cuda", "server")

  private val boundaries = Seq(
    Boundary("gguf", everything.filter(_ != "gguf"),
      "design.md, table: `gguf` is the 'Memory-mapped GGUF parser with typed metadata access', the bottom of the diagram: it reads a file and knows nothing of what is built on it"),
    Boundary("tokenizer", Seq("cuda", "server", "backend", "cpu", "model", "vision", "audio", "video", "decision", "sampling", "pull"),
      "design.md, table: `tokenizer` is tokenization, streaming UTF-8 assembly, the response reader and the chat templates: text in, tokens out, below the engine and beside the model in the diagram"),
    Boundary("model", Seq("server", "cuda"),
      "design.md, diagram: `Main / OpenAiServer` are the front ends at the top; the model is below the engine and cannot know the HTTP layer; decisions: `Backend` has abstract members, so `Transformer` cannot depend on where data lives (the host's memory is `backend.HostMemory`, a shortage is a `backend.MemoryFault`)"),
    Boundary("backend", Seq("cuda", "server", "tokenizer"),
      "design.md, 'One model definition, two backends': `Backend` is abstract and CUDA is one implementation of it; table: `backend` holds the trait and the CPU reference"),
    Boundary("cpu", Seq("cuda", "server", "tokenizer"),
      "design.md, table: `cpu` is a 'Standalone packed expert feed-forward kernel': the reference side knows nothing of the card"),
    Boundary("sampling", Seq("cuda", "server", "backend", "cpu"),
      "design.md, table: `sampling` is temperature, top-k, top-p and schema-constrained JSON: plain logic over tokens"),
    Boundary("decision", machineSide,
      "design.md, table: `decision` holds 'Questions about a state and their answers': no card and no HTTP"),
    Boundary("vision", machineSide, "design.md, diagram: the image encoders sit under the engine and run on `Backend`, never on CUDA directly"),
    Boundary("audio", machineSide, "design.md, diagram: the sound encoders sit under the engine and run on `Backend`, never on CUDA directly"),
    Boundary("video", machineSide, "design.md, table: `video` reads video files and lays them out among tokens: no card, no HTTP"),
    Boundary("server", Seq("cuda", "backend", "cpu"),
      "design.md, diagram: `OpenAiServer` talks to `Engine`, the facade; CUDA is below the `Backend` trait, far from the HTTP layer"),
    Boundary("cuda", Seq("server", "tokenizer", "sampling"),
      "design.md, diagram: the CUDA bindings are the bottom of the stack and know nothing of the front ends or of text"),
    Boundary("pull", Seq("cuda", "server", "backend"),
      "design.md, table: Ollama model lookup and pulling are about files, not about the card or the HTTP server"),
  )

  private def inPackage(pkg: String)(file: String): Boolean = file.startsWith(s"src/main/scala/scallama/$pkg/") && isScala(file)

  // A hosted workflow runs GitHub's own actions only

  test("a hosted workflow uses GitHub's own actions only, each named by a commit") {
    val foreign = RulesFiles.linesOf(_.startsWith(".github/")).flatMap(line => RulesPatterns.foreignActions(line.text).map(found => s"${line.where}: $found"))
    holds("docs/rules.md: a workflow runs `actions/NAME@COMMIT` only, since a moved tag or another publisher's action changes what runs; install another program in a step and check it against a digest", foreign)
  }

  test("a hosted workflow starts sbt in the foreground") {
    val lingering = RulesFiles.linesOf(_.startsWith(".github/")).flatMap(line => RulesPatterns.lingeringSbt(line.text).map(found => s"${line.where}: $found"))
    holds("docs/rules.md: without --server the sbt of an earlier step answers, with the environment of that step: no card, and not the part of the tests that is asked for", lingering)
    assertEquals(RulesPatterns.lingeringSbt("  run: CUDA_HOME=x sbt -batch testFull\n  sbt --server -batch testFull\n  name: sbt\n  # sbt -batch"), Seq("run: CUDA_HOME=x sbt -batch testFull"))
  }

  test("the check of a workflow's actions finds a tag and another publisher, and lets a commit of GitHub's be") {
    val commit = "0123456789abcdef" * 2 + "01234567"
    assertEquals(RulesPatterns.foreignActions(s"      - uses: actions/checkout@$commit # v4"), Nil)
    assertEquals(RulesPatterns.foreignActions("      - uses: actions/checkout@v4"), Seq("actions/checkout@v4"))
    assertEquals(RulesPatterns.foreignActions(s"        uses: sbt/setup-sbt@$commit"), Seq(s"sbt/setup-sbt@$commit"))
    assertEquals(RulesPatterns.foreignActions("        run: echo uses: nothing"), Nil)
  }

  test("the packages keep to the boundaries of docs/design.md") {
    val offences = for
      boundary <- boundaries
      line     <- linesOf(inPackage(boundary.from))
      target   <- boundary.mayNotKnow
      if RulesPatterns.refersTo(line.text, target)
    yield s"${line.where}: package ${boundary.from} refers to package $target -- ${boundary.because}; move what is shared to the lower package or go through `Backend`"
    holds("docs/design.md, the layout: a package does not know the ones above or beside it that the document puts away from it", offences)
  }

  test("the boundary check finds an import in each of its forms and not a comment") {
    val pkg = "cu" + "da"
    assert(Seq(s"import scallama.$pkg.Driver", s"import scallama.{loop, $pkg}", s"import $pkg.Driver", s"  val x = scallama.$pkg.HostMemory.fitsKv").forall(RulesPatterns.refersTo(_, pkg)))
    assert(Seq(s"// import scallama.$pkg.Driver", s"import scallama.${pkg}ish.X", "import scala.collection.mutable", s" * see scallama.$pkg.Driver").forall(!RulesPatterns.refersTo(_, pkg)))
  }

  // A test asserts what the card and the installed models have

  private val absentModelRule = "docs/rules.md: a model that is not installed is a skip (assume), not a failure; an assertion that it is there belongs under an if on the variable that asks for it"

  test("no test fails where a model is not installed") {
    val tests = tracked.filter(file => file.startsWith("src/test/") && isScala(file))
    val offences = for
      file <- tests
      lines = RulesFiles.lines(file).toIndexedSeq
      at <- RulesPatterns.failsOnAbsentModel(lines.map(_.text))
    yield s"${lines(at).where}: '${lines(at).text.trim}' -- $absentModelRule"
    holds(absentModelRule, offences)
  }

  test("the check for a missing model finds an assertion on the lookup and a request to install, and lets a request and a skip be") {
    val (lookup, setUp) = ("ModelStore." + "resolve", "ins" + "tall")
    def found(lines: String*) = RulesPatterns.failsOnAbsentModel(lines.toIndexedSeq)
    assertEquals(found(s"val path = $lookup(name).toOption", "assert(path.isDefined, s\"needs $$name\")"), Seq(1))
    assertEquals(found("val ok = 1", s"assert(ok, s\"$setUp $$name before running\")"), Seq(1))
    assertEquals(found(s"val path = $lookup(name)", "assume(path.isRight, \"absent\")"), Nil)
    assertEquals(found(s"val path = $lookup(name)", "if card then", "  assert(Fixtures.hasCuda)", "  assert(path.isRight, \"asked for\")"), Nil)
    assertEquals(found(s"val path = $lookup(name)", "// assert(path.isRight)", s"assert(Files.exists(dir.resolve(\"$setUp.sh\")))"), Nil)
  }

  test("the tests of a checkout keep what a backend keeps in a folder of that checkout") {
    val here = Path.of("").toAbsolutePath.normalize
    val kept = sys.env.get("SCALLAMA_CACHE_DIR").map(Path.of(_).toAbsolutePath.normalize)
    assert(kept.exists(_.startsWith(here)), s"SCALLAMA_CACHE_DIR is $kept, not a folder of $here")
  }

  test("the test JVM recompiles a method however often its compiled code guessed wrong") {
    val vm = java.lang.management.ManagementFactory.getPlatformMXBean(classOf[com.sun.management.HotSpotDiagnosticMXBean])
    assertEquals(vm.getVMOption("PerMethodRecompilationCutoff").getValue, "-1")
  }

  // Incremental and cached builds compile only what changed, so a warning shows once and then
  // hides.
  // A release leaves the file out: a newer JDK or Scala must not stop a user's build with a new warning.
  test("a warning of the compiler fails a development build, and a release builds without -Werror") {
    assert(!Files.readString(Path.of("build.sbt")).contains("\"-Werror\""), "build.sbt: -Werror belongs in strict.sbt, which a release leaves out")
    assert(RulesFiles.leftOutBy(RulesFiles.lines(".gitattributes").map(_.text)).contains("strict.sbt"), ".gitattributes: strict.sbt needs export-ignore")
    if !RulesFiles.archived then
      assert(Files.readString(Path.of("strict.sbt")).contains("\"-Werror\""), "strict.sbt: scalacOptions need -Werror (docs/rules.md)")
  }

  // The tools, paths, sources and suites the active documents name are there

  private val archiveLogs = Set("docs/performance.md", "docs/encoder-validation.md", "docs/gpt-oss-validation.md")

  /** The active documents a reader or agent is sent to (excluding append-only benchmark/validation logs). */
  private val toolDocuments =
    val briefs = tracked.filter(file => file.startsWith(".opencode/") && file.endsWith(".md"))
    val docs   = tracked.filter(file => file.startsWith("docs/") && file.endsWith(".md") && file.count(_ == '/') == 1 && !archiveLogs(file))
    ("CLAUDE.md" +: "AGENTS.md" +: "README.md" +: docs).distinct ++ briefs

  private val namedPaths: Seq[(Line, String)] =
    for
      line <- toolDocuments.filter(tracked.contains).flatMap(RulesFiles.lines)
      path <- RulesPatterns.toolPaths(line.text)
    yield (line, path)

  /** The test classes by their qualified names, and the tracked Scala sources by file name. */
  private lazy val suiteClasses: Set[String] =
    val declared = "(?m)^\\s*(?:(?:final|abstract)\\s+)*(?:class|trait)\\s+([A-Za-z0-9_]+)".r
    val inPackage = "(?m)^package\\s+([A-Za-z0-9_.]+)".r
    tracked.filter(file => file.startsWith("src/test/") && isScala(file)).flatMap { file =>
      val source = RulesFiles.text(file).getOrElse("")
      val prefix = inPackage.findFirstMatchIn(source).fold("")(_.group(1) + ".")
      declared.findAllMatchIn(source).map(prefix + _.group(1))
    }.toSet
  private lazy val scalaFiles: Set[String] = tracked.filter(isScala).map(file => file.split('/').last).toSet

  private def exists(reference: RulesPatterns.Reference): Boolean = reference match
    case RulesPatterns.Reference.PathNamed(path)   => RulesFiles.exists(path)
    case RulesPatterns.Reference.SourceNamed(file) => scalaFiles(file)
    case RulesPatterns.Reference.SuiteNamed(suite) =>
      if suite.contains('.') then suiteClasses(suite) else suiteClasses.exists(_.endsWith("." + suite))

  test("every path, source file and suite that a document or an agent's brief names exists") {
    val offences = for
      line      <- toolDocuments.filter(tracked.contains).flatMap(RulesFiles.lines)
      reference <- RulesPatterns.references(line.text) if !exists(reference) && !leftOutOfArchive(reference)
    yield s"${line.where}: ${reference.name} does not exist -- mend the name in the document (the file or the suite may have moved) or restore it"
    holds("docs/rules.md: a document and an agent's brief name only paths, sources and suites that are there", offences)
  }

  /** A release archive leaves out what `.gitattributes` marks export-ignore (`docs/internal`, `research`):
    * a public document may still name it, and the archive's suite run on a rented card is no place to fail.
    */
  private def leftOutOfArchive(reference: RulesPatterns.Reference): Boolean = reference match
    case RulesPatterns.Reference.PathNamed(path) => RulesFiles.leftOut(path)
    case _                                       => false

  test("the paths an archive leaves out are read from .gitattributes") {
    val attributes = Seq("# notes", "/docs/internal export-ignore", "/TODO.md export-ignore", "*.png binary", "docs/x export-ignore")
    assertEquals(RulesFiles.leftOutBy(attributes), Seq("docs/internal", "TODO.md"))
  }

  test("a tree is an exported one where it has none of the paths an archive leaves out, with or without a git index") {
    val leftOut = Seq("docs/internal", "TODO.md")
    assert(RulesFiles.exportedBy(leftOut, _ => false), "an archive, or a repository made from one")
    assert(!RulesFiles.exportedBy(leftOut, _ => true) && !RulesFiles.exportedBy(leftOut, _ == "TODO.md"), "a development checkout, whole or with a record missing")
    assert(!RulesFiles.exportedBy(Nil, _ => false), "nothing is left out")
  }

  test("the reference check reads paths, source names and suites, and lets a placeholder be") {
    import RulesPatterns.Reference.*
    assertEquals(RulesPatterns.references("see src/main/scala/scallama/Engine.scala, docs/rules.md and research/x/NAME.cu."),
      Seq(PathNamed("src/main/scala/scallama/Engine.scala"), PathNamed("docs/rules.md"), PathNamed("research/x/*.cu")))
    assertEquals(RulesPatterns.references("Engine.scala and `scallama.cuda.RowSharingSuite`, ArgsSuite, scallama.NameSuite"),
      Seq(SourceNamed("Engine.scala"), SuiteNamed("scallama.cuda.RowSharingSuite"), SuiteNamed("ArgsSuite")))
    assertEquals(RulesPatterns.references("https://example.org/docs/x and ../../docs/testing.md and a.docs/b"), Nil)
    assert(exists(SuiteNamed("scallama.RulesSuite")) && exists(SuiteNamed("RulesSuite")) && exists(SourceNamed("Engine.scala")))
    assert(!exists(SuiteNamed("scallama.cuda.RulesSuite")) && !exists(SourceNamed("NoSuchThing.scala")) && !exists(PathNamed("src/no/such")))
  }

  test("every shell script and bin/ program that a document names can be run") {
    val offences = namedPaths.filter((_, path) => !path.contains("*") && Files.isRegularFile(Path.of(path)) && (path.endsWith(".sh") || path.startsWith("bin/")))
      .filterNot((_, path) => Files.isExecutable(Path.of(path))).map((line, path) =>
        s"${line.where}: $path is not executable -- git update-index --chmod=+x $path")
    holds("a document that tells people to run a script names one that runs", offences)
  }

  test("tool paths in exported guides ship in the archive") {
    val files = RulesExport.archive.files
    val absent = for
      (line, path) <- namedPaths if files(line.file)
      pattern = java.nio.file.FileSystems.getDefault.getPathMatcher(s"glob:$path")
      if !files.exists(file => pattern.matches(Path.of(file)) || file.startsWith(path.stripSuffix("/") + "/"))
    yield s"${line.where}: $path is missing from the source archive"
    holds("docs/rules.md: commands in the exported guides ship with them", absent)
  }

  private val engineName = """(?i)ollama|\b(?:llama\.cpp|vllm|lm[ -]?studio|tensorrt[- ]llm|sglang|llamafile|koboldcpp|exllamav?2?|mlx[- ]lm)\b""".r

  test("engine names in comparisons include common inference runtimes") {
    for name <- Seq("Ollama", "llama.cpp", "vLLM", "LM Studio", "TensorRT-LLM", "SGLang", "llamafile", "KoboldCpp", "ExLlamaV2", "MLX-LM") do
      assert(engineName.findFirstIn(s"faster than $name").isDefined, name)
  }

  test("exported Markdown uses other engine names only for compatibility and credit") {
    val documents = RulesExport.archive.files.toVector.sorted.filter { file =>
      val lower = file.toLowerCase(java.util.Locale.ROOT)
      Seq(".md", ".markdown", ".mdown", ".mkd", ".mkdn", ".mdx").exists(lower.endsWith)
    }
    val compatibility = Seq(
      "(?i)Ollama (?:model )?store|Ollama(?:'s|’s) (?:model store|registry|manifest)",
      "(?i)(?:manifests/registry\\.ollama\\.ai|/var/lib/ollama|/usr/share/ollama/\\.ollama/models|~/\\.ollama/models|application/vnd\\.ollama\\.image\\.[a-z]+)",
      "(?i)ollama pull|with Ollama installed(?=:\\*\\* `ollama pull)|scallama pull` takes Ollama(?:'s)? names|by Ollama's name, from Ollama's registry",
      "(?i)/usr/local/lib/ollama|\\bOLLAMA_MODELS\\b|ollama show --modelfile",
      "(?i)/api/embed` \\| Ollama text embedding request|Ollama (?:embed API|embed handler)|https://(?:docs\\.ollama\\.com/api/embed|github\\.com/ollama/ollama/blob/[^/]+/server/routes\\.go)",
      "(?i)https://ollama\\.com/library/[^)\\s]+|ollama stop|unloads an Ollama model",
      """`vllm-d3`""",
      """\[llama\.cpp and ggml\]\(https://github\.com/ggml-org/llama\.cpp\)""", // the credit for what was built on
      """\[GGUF reference graph\]\(https://github\.com/ggml-org/llama\.cpp/blob/[^)]+\)""",
    ).map(_.r)
    val offences = for
      file <- documents
      line <- RulesFiles.lines(file)
      remaining = compatibility.foldLeft(line.text)((text, pattern) => pattern.replaceAllIn(text, ""))
      if engineName.findFirstIn(remaining).nonEmpty
    yield s"${line.where}: ${line.text.trim}"
    holds("docs/rules.md: user-facing documents name other engines only for compatibility and credit", offences)
  }

  test("the source archive includes the public project and omits internal records") {
    val required = Seq("README.md", "AGENTS.md", "LICENSE", ".gitattributes", "src/", "bin/", "docs/install.md", "docs/limitations.md")
    val internal = Set(
      "CLAUDE.md", "TODO.md", "docs/encoder-validation.md", "docs/gpt-oss-validation.md",
      "docs/performance.md", "tools/measure/dense_admission.sh", "tools/measure/encoder-round5.sh",
      "tools/measure/qwen_moe_choices.py", "tools/measure/test_qwen_moe_choices.py", "strict.sbt",
    )
    val internalDirs = Seq(".opencode/", "docs/internal/", "research/", "tools/agent/", "tools/rent/")
    val files = RulesExport.archive.files
    val absent = required.filterNot { path =>
      if path.endsWith("/") then files.exists(_.startsWith(path))
      else files(path)
    }.map(path => s"missing from the archive: $path")
    val leaked = files.toVector.sorted.filter { file =>
      internal(file) || internalDirs.exists(file.startsWith)
    }.map(file => s"internal file in the archive: $file")
    holds("docs/rules.md: the archive contains the public project and omits internal records", absent ++ leaked)
  }

  test("files in the source archive do not link to internal records") {
    holds("docs/rules.md: public files link only to exported project paths", RulesExport.archive.internalLinks)
  }

  test("the pages of the packed archive link only to files it holds") {
    holds("docs/rules.md: the README and the public pages link to nothing `sbt dist` leaves out; name a source file as code instead", RulesExport.archive.unpackedLinks)
  }
