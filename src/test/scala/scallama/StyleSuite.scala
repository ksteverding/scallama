package scallama

import java.nio.file.{Files, Path}
import scala.jdk.CollectionConverters.*
import scala.util.Using

/** Holds the main sources to the rules of `docs/style.md` that a program can check. A failure
  * here is not a bug but a decision to make: either the code changes, or the rule gets an
  * exception with a reason, in this file.
  */
class StyleSuite extends munit.FunSuite:
  private val root = Path.of("src/main/scala/scallama")

  /** A source file: its path below the root, its code without comments and string literals, and with the literals. */
  private final case class Source(name: String, code: String, spoken: String)

  private def sourcesBelow(root: Path): Seq[Source] =
    Using.resource(Files.walk(root))(_.iterator.asScala.filter(p => p.toString.endsWith(".scala") || p.toString.endsWith(".java")).toList).sortBy(_.toString).map { path =>
      val text = Files.readString(path)
      val code = text
        .replaceAll("(?s)/\\*.*?\\*/", "")               // block comments
        .replaceAll("\"\"\"(?s).*?\"\"\"", "\"\"")        // multi-line strings
        .replaceAll("\"(?:[^\"\\\\\\n]|\\\\.)*\"", "\"\"") // strings
        .replaceAll("//[^\\n]*", "")                      // line comments
      Source(root.relativize(path).toString, code, text.replaceAll("(?s)/\\*.*?\\*/", "").replaceAll("(?m)^ *//.*$", ""))
    }

  private lazy val sources = sourcesBelow(root)

  test("vector code uses no math-library operators") {
    // These are the unary and binary operators marked VO_MATHLIB in JDK 25.
    // Match the operator name itself so qualified names and import aliases are both covered.
    val operator = """\b(SIN|COS|TAN|ASIN|ACOS|ATAN|EXP|LOG|LOG10|CBRT|SINH|COSH|TANH|EXPM1|LOG1P|ATAN2|POW|HYPOT)\b""".r
    val offences = for
      source <- sourcesBelow(Path.of("src")) if source.code.contains("jdk.incubator.vector")
      name <- operator.findAllIn(source.code)
    yield s"${source.name} uses $name"
    assert(offences.isEmpty, offences.mkString("docs/rules.md: vector math-library operators\n", "\n", ""))
  }

  private def count(source: Source, word: String): Int = s"\\b$word\\b".r.findAllIn(source.code).size

  /** Fails with the files in which `word` occurs more often than `allowed` says (0 by default). */
  private def limit(word: String, allowed: Map[String, Int] = Map.empty): Unit = limitOf(s"'$word'", allowed)(count(_, word))

  private def limitOf(what: String, allowed: Map[String, Int])(found: Source => Int): Unit =
    assume(Files.isDirectory(root), "the sources are not where the tests run")
    val over = sources.map(s => (s.name, found(s), allowed.getOrElse(s.name, 0))).filter((_, found, most) => found > most)
    assert(over.isEmpty, over.map((name, found, most) => s"$name: $found, allowed $most").mkString(s"$what in ", "; ", ""))

  // Public signatures return named results, not tuples (docs/style.md)

  /** The lines of a source with comments and string contents taken out, the lines kept in
    * their places, so that a declaration is reported where it is.
    */
  private def codeLines(path: Path): Seq[String] =
    def blank(m: scala.util.matching.Regex.Match): String = "\n" * m.matched.count(_ == '\n')
    val text = Files.readString(path)
    val noBlocks = "(?s)/\\*.*?\\*/".r.replaceAllIn(text, blank)
    val noTriple = "\"\"\"(?s).*?\"\"\"".r.replaceAllIn(noBlocks, blank)
    noTriple.replaceAll("\"(?:[^\"\\\\\\n]|\\\\.)*\"", "\"\"").replaceAll("//[^\\n]*", "").linesIterator.toSeq

  /** The declarations of a source with their continuation lines joined: a parameter list or
    * a result type that goes on to the next line is one declaration.
    */
  private def declarations(lines: Seq[String]): Seq[(Int, String)] =
    val found = List.newBuilder[(Int, String)]
    var i     = 0
    while i < lines.length do
      if lines(i).contains("def ") then
        val start = i
        var text  = lines(i)
        def open(s: String) = s.count(_ == '(') > s.count(_ == ')')
        while (open(text) || text.trim.endsWith(":") || text.trim.endsWith("(") || text.trim.endsWith(",")) && i + 1 < lines.length do
          i += 1
          text = text + " " + lines(i).trim
        found += (start + 1) -> text
      i += 1
    found.result()

  private val template   = "^(?:(?:private(?:\\[[^]]*\\])?|protected(?:\\[[^]]*\\])?|final|sealed|abstract|open|inline|case|implicit)\\s+)*(?:object|class|trait|enum|extension)\\s+([A-Za-z_][A-Za-z0-9_]*)".r
  private val restricted = "\\b(?:private|protected)\\b".r

  /** The nearest template a declaration at `at` is a member of, and whether any template
    * around it is private or protected; none inside a method or a value.
    */
  private def enclosing(lines: Seq[String], at: Int): Option[(String, Boolean)] =
    var i          = at - 1
    var indent     = lines(at).takeWhile(_ == ' ').length
    var nearest    = Option.empty[String]
    var closed     = false
    var local      = false
    var done       = false
    while i >= 0 && !done do
      val trimmed = lines(i).trim
      // The closing line of a template's parameter list is part of the header, not the
      // declaration that encloses what follows it.
      if trimmed.nonEmpty && !trimmed.matches("^[)\\]}].*") then
        val less = lines(i).takeWhile(_ == ' ').length
        if less < indent then
          template.findFirstMatchIn(trimmed) match
            case Some(found) =>
              if nearest.isEmpty then nearest = Some(found.group(1))
              val keywordAt = "(?:object|class|trait|enum|extension)\\b".r.findFirstMatchIn(trimmed).map(_.start).getOrElse(0)
              if restricted.findFirstIn(trimmed.take(keywordAt)).isDefined then closed = true
              indent = less
            case None =>
              local = true
              done = true
      i -= 1
    if local then None else nearest.map(_ -> closed)

  /** The result type of a declaration, where it is a tuple; none for a private or protected
    * declaration, a function type, a parenthesized single type or a result given a name.
    */
  private def tupleResult(declaration: String): Option[String] =
    val defAt = declaration.indexOf("def ")
    def named = "\\b(?:private|protected)\\b".r.findFirstIn(declaration.take(defAt)).isDefined
    if defAt < 0 || named then None
    else
      val after = declaration.drop(defAt + 4)
      val name  = after.takeWhile(c => c.isLetterOrDigit || c == '_')
      var depth = 0
      var colon = -1
      var equal = -1
      var i     = 0
      while i < declaration.length && equal < 0 do
        declaration.charAt(i) match
          case '(' | '[' => depth += 1
          case ')' | ']' => depth = math.max(0, depth - 1)
          case ':' if depth == 0 => colon = i
          case '=' if depth == 0 => equal = i
          case _ =>
        i += 1
      val result = if colon < 0 then "" else declaration.drop(colon + 1).trim
      if result.startsWith("Tuple") && result.contains("[") then
        val inner = result.dropWhile(_ != '[').drop(1).takeWhile(_ != ']')
        Option.when(inner.contains(","))(name)
      else if !result.startsWith("(") then None
      else
        var close = -1
        var d     = 0
        var j     = 0
        while j < result.length && close < 0 do
          result.charAt(j) match
            case '(' => d += 1
            case ')' => d -= 1; if d == 0 then close = j
            case _ =>
          j += 1
        if close < 0 then None
        else
          val tuple = result.substring(0, close + 1)
          val tail  = result.drop(close + 1).trim
          var commas = 0
          var nested = 0
          for c <- tuple do
            c match
              case '(' | '[' => nested += 1
              case ')' | ']' => nested -= 1
              case ',' if nested == 1 => commas += 1
              case _ =>
          Option.when(!tail.startsWith("=>") && commas > 0)(name)

  /** The public declarations of a source whose result is a tuple, as `Template.name` with
    * the line they are on. A declaration inside a method or a value is not public; a
    * top-level declaration has no template and is named by itself.
    */
  private def tupleResults(lines: Seq[String]): Seq[(String, Int)] =
    for
      (number, text) <- declarations(lines)
      name           <- tupleResult(text)
      context = enclosing(lines, number - 1)
      if !context.exists(_._2)
      if context.isDefined || lines(number - 1).takeWhile(_ == ' ').isEmpty
    yield context.fold(name)((outer, _) => s"$outer.$name") -> number

  /** Where a public signature still returns a tuple. A name leaves this list when its result
    * gets a name. A tuple result that is not listed fails the test.
    */
  private val tupleResultsOwed: Set[String] = Set(
    "tokenizer/Messages.scala: Message.unapply",
    "sampling/Sampler.scala: Sampler.tokenLogProb",
    "cuda/CompileTarget.scala: CompileTarget.capability",
    "StartReport.scala: Board.on",
    "model/inkling2/Inkling2Attention.scala: Inkling2Attention.keys",
    "model/inkling2/Inkling2Attention.scala: Inkling2Attention.run",
    "model/inkling2/Inkling2Attention.scala: Inkling2Attention.values",
    "model/inkling2/Inkling2Conv.scala: Inkling2Conv.convolve",
    "model/inkling2/Inkling2Ffn.scala: Inkling2Ffn.postConv",
  )
  private val tupleResultCount = 9

  test("public signatures return named results, not tuples") {
    assume(Files.isDirectory(root), "the sources are not where the tests run")
    val found = Using.resource(Files.walk(root))(_.iterator.asScala.filter(_.toString.endsWith(".scala")).toList).sortBy(_.toString)
      .flatMap(path => tupleResults(codeLines(path)).map((name, number) => s"${root.relativize(path)}: $name" -> number))
    val newOnes = found.filterNot((name, _) => tupleResultsOwed(name)).map((name, number) => s"$name (line $number) returns a tuple: give the result a named type")
    val gone    = tupleResultsOwed.diff(found.map(_._1).toSet).toSeq.sorted.map(name => s"$name is on the list of counted exceptions but no longer returns a tuple: take it out and lower the count")
    val over    = Option.when(found.size > tupleResultCount)(s"${found.size} public tuple results, counted exceptions $tupleResultCount: a new one is not a debt")
    assert(newOnes ++ gone ++ over.toSeq == Nil, (newOnes ++ gone ++ over.toSeq).mkString("\n"))
  }

  test("the check for a tuple result knows a named result, a function type, a nested one and a member") {
    val sample = Seq(
      "def top(at: Int): (Int, Int) = (at, at)",
      "object Sample:",
      "  def pair(at: Int): (Int, Int) = (at, at)",
      "  def tuple2(at: Int): Tuple2[Int, Int] = (at, at)",
      "  def named(at: Int): Pair = Pair(at, at)",
      "  def function(at: Int): (Int, Int) => Boolean = _ => true",
      "  def single(at: Int): (Int) = at",
      "  def nested(at: Seq[(Int, Int)]): Seq[(Int, Int)] = at",
      "  private def hidden(at: Int): (Int, Int) = (at, at)",
      "  protected def guarded(at: Int): (Int, Int) = (at, at)",
      "  def outer(at: Int): Int =",
      "    def inner(other: Int): (Int, Int) = (other, other)",
      "    inner(at)",
      "  def spread(",
      "    at: Int,",
      "  ): (Int, Int) = (at, at)",
      "private[tokenizer] object Hidden:",
      "  def pair(at: Int): (Int, Int) = (at, at)",
      "private final class Closed:",
      "  def pair(at: Int): (Int, Int) = (at, at)",
    )
    assertEquals(tupleResults(sample).map(_._1), Seq("top", "Sample.pair", "Sample.tuple2", "Sample.spread"))
    assertEquals(tupleResult("  def pair(at: Int): (Int, Int) = (at, at)"), Some("pair"))
    assertEquals(tupleResult("  def function(at: Int): (Int, Int) => Boolean = _ => true"), None)
    assertEquals(tupleResult("  def single(at: Int): (Int) = at"), None)
    assertEquals(tupleResult("  def nested(at: Seq[(Int, Int)]): Seq[(Int, Int)] = at"), None)
    assertEquals(tupleResult("  def tuple2(at: Int): Tuple2[Int, Int] = (at, at)"), Some("tuple2"))
  }


  test("the sources are read") {
    assume(Files.isDirectory(root), "the sources are not where the tests run")
    assert(sources.length > 30 && sources.exists(s => s.name == "Loops.scala" && count(s, "while") > 0), sources.map(_.name))
  }

  test("absence is an Option: no null") { limit("null") }

  test("a map that keeps its order is a VectorMap: a ListMap walks all its entries each time, and a model file has thousands") { limit("ListMap") }

  test("tokens are ranked by Top: a ranking written by hand has its own order for equal scores and for NaN") {
    val byHand = """\bsort(By|With)\b[^\n]*\blogits?\(""".r
    assume(Files.isDirectory(root), "the sources are not where the tests run")
    assertEquals(sources.filter(s => s.name != "Top.scala" && byHand.findFirstIn(s.code).isDefined).map(_.name), Nil)
    assert(byHand.findFirstIn("ids.sortBy(i => (-logits(i), i))").isDefined)
  }

  test("the seed of an answer goes through Sampler.random: Random begins alike for neighbouring seeds") {
    val seeded = """\bnew Random\((?!\))|\bRandom\((?!\))""".r
    assume(Files.isDirectory(root), "the sources are not where the tests run")
    assertEquals(sources.filter(s => seeded.findFirstIn(s.code).isDefined).map(_.name).sorted, Seq("Bench.scala", "sampling/Sampler.scala"))
  }

  test("a command's options reach an engine through EngineArgs: made by hand elsewhere, they once left one out") {
    val made = """(?<!class )\bEngineOptions\((?!\))""".r
    limitOf("EngineOptions made", Map("EngineArgs.scala" -> 2, "EngineLoader.scala" -> 1))(s => made.findAllIn(s.code).size)
  }

  test("who opens a card for a model says what becomes of stable batching: embeddings once went without it") {
    val opened = """(?<!class )(?<!extends )\bCudaBackend\((?!\))[^\n]*""".r
    limitOf("CudaBackend opened without stableBatching", Map.empty)(s => opened.findAllIn(s.code).count(!_.contains("stableBatching =")))
  }

  test("what a request says is encoded as text: a special token in it once ended the turn") {
    // These encode what the engine itself writes, or a `PromptText`, which knows the caller's parts.
    val encoded = """\b(?:tokenizer|tok)\.encode\([^\n]*""".r
    limitOf("encode without parseSpecial", Map("PromptEncoder.scala" -> 10, "decision/Decider.scala" -> 8, "Engine.scala" -> 1, "Watching.scala" -> 1,
      "LensEnglish.scala" -> 1, "Main.scala" -> 1, "tokenizer/SampledText.scala" -> 1))(s => encoded.findAllIn(s.code).count(!_.contains("parseSpecial")))
  }

  test("the sources that the workspace's plan counts take no other memory: the plan would count too little") {
    val besides = """\b(?:memory|arena)\.scratch\(""".r
    val counted = Map("cuda/Recurrent.scala" -> 3, "cuda/Attention.scala" -> 1, "cuda/Kernels.scala" -> 1, "cuda/DenseWorkspace.scala" -> 1)
    limitOf("scratch memory beside the plan", counted)(s => if counted.contains(s.name) then besides.findAllIn(s.code).size else 0)
  }

  test("an option that a message names is one the program has") {
    val literal = "(?s)\"\"\"(.*?)\"\"\"|\"((?:\\\\.|[^\"\\\\\\n])*)\"".r
    val option = """(?<![\w-])--([a-z][a-z0-9-]*)""".r
    // What every command has, the start script's own, the Java runtime's, the kernel compiler's, and one of another converter.
    val others = Set("help", "version", "rebuild", "add-modules", "std", "gpu-architecture", "include-path", "ple")
    val known = CliOption.values.map(_.name).toSet ++ others
    val unknown = for source <- sources; text <- literal.findAllIn(source.spoken); found <- option.findAllMatchIn(text) if !known(found.group(1))
      yield s"${source.name}: $found"
    assertEquals(unknown, Nil)
  }

  test("a kernel that is not there is not passed over: what it should have written would keep its old contents") {
    val skipped = """kernels?\.[\w.()]+\.foreach\(""".r
    limitOf("optional kernels launched by foreach", Map.empty)(s => skipped.findAllIn(s.code).size)
  }

  test("what a sequence keeps on the device is asked of the configuration: only these count the planes of a part of it") {
    val parts = Map("LoadParts.scala" -> 1, "NemoMemory.scala" -> 2, "model/ModelConfig.scala" -> 1, "model/NextToken.scala" -> 1, "model/Qwen4Config.scala" -> 1,
      "cuda/CudaStateParking.scala" -> 1, "cuda/DenseRecurrent.scala" -> 1, "cuda/Recurrent.scala" -> 1)
    limitOf("counting planes", parts)(s => """\.devicePlanes\(""".r.findAllIn(s.code).size)
  }

  test("a scoped value is given by withValue or run: a jar with Java 25's call does not run on Java 22") {
    val call = """\bScopedValue\s*\.where\([^\n]*\)\s*\.call\b""".r
    limitOf("ScopedValue's call", Map.empty)(s => call.findAllIn(s.code).size)
  }

  test("a model's buffers are allocated when it is made: what comes at first use is missing in the plan of the card's memory") {
    val later = """\blazy val [^=\n]*=[^\n]*\balloc\(""".r
    // One value that stands for no buffer, the processor's own, and those of passes that only some models or requests make.
    val known = Map("model/Layers.scala" -> 5, "model/LogitRows.scala" -> 1, "model/LayerPass.scala" -> 1, "model/WholeText.scala" -> 1,
      "model/Transformer.scala" -> 1, "backend/StoredProducts.scala" -> 2)
    limitOf("buffers allocated at first use", known)(s => later.findAllIn(s.code).size)
  }

  test("another shape or a part of a tensor is a copy of it: a new one loses the factors of its format") {
    val made = """\bTensorInfo\([^\n]*\b\w+\.tpe\b[^\n]*""".r
    // The file's own directory is where a tensor comes from.
    limitOf("a tensor made anew in another's format", Map("gguf/Gguf.scala" -> 1))(s => made.findAllIn(s.code).count(!_.contains(".factors")))
  }

  test("text from outside goes into a message through Message.plain: it may hold the mark that stands for a picture") {
    val message = """\bMessage\(Role\.(?:User|System|Developer), (?!")[^\n]*""".r
    val content = """(?<![.\w])Content\([^\n]*""".r
    limitOf("a message's text without Message.plain", Map.empty)(s => message.findAllIn(s.code).count(!_.contains("Message.plain(")))
    // Its own class, no content at all, the joined parts of a list, and the mark of a picture itself.
    val settled = Map("server/RequestParser.scala" -> 3, "server/MessageParts.scala" -> 1)
    limitOf("a request's content without Message.plain", settled)(s =>
      if settled.contains(s.name) then content.findAllIn(s.code).count(!_.contains("Message.plain(")) else 0)
  }

  test("free host memory is asked of HostRoom or SharedMemory: a card that shares it has taken a part") {
    val read = """\bHostMemory\.available\b""".r
    limitOf("HostMemory.available", Map("cuda/DenseBudget.scala" -> 2, "cuda/SharedMemory.scala" -> 2, "cuda/PinnedPages.scala" -> 1,
      "model/SessionCache.scala" -> 1))(s => read.findAllIn(s.code).size)
  }

  test("no casts and no type tests") {
    limit("asInstanceOf")
    limit("isInstanceOf")
  }

  test("no return") { limit("return") }

  test("a type is imported, not written with its whole package") {
    val packagePath = """\b(?:scala|java|javax|scallama)(?:\.[a-z][a-z0-9_]*)*\.[A-Z][A-Za-z0-9_]*\b""".r
    // These short names would hide a type of Scala's own.
    val scalaOwn = Set(
      "java.lang.Boolean", "java.lang.Byte", "java.lang.Character", "java.lang.Double",
      "java.lang.Float", "java.lang.Integer", "java.lang.Long", "java.lang.Math", "java.lang.Short",
      "java.lang.StringBuilder", "java.math.BigDecimal",
      "java.util.List", "java.util.Map", "java.util.Set",
      "scala.collection.Map", "scala.collection.Set", "scala.collection.Seq", "scala.collection.Iterable",
      "scala.collection.mutable.Map", "scala.collection.mutable.Set",
    )
    limitOf("whole package names", Map(
      // The short name means something else in the file.
      "Requests.scala"             -> 1, // StrictToolFormat has a case Mistral
      "server/EmbeddingEndpoint.scala" -> 1, // Encoding has a case Base64
      // The file is at its limit of lines, and the import would be one more.
      "Scheduler.scala"            -> 6,
      "backend/CpuBackend.scala"   -> 2,
      "cuda/CacheStorage.scala"    -> 4,
      "model/SessionCache.scala"   -> 3,
      // Branches that are not merged yet change these files.
      "Engine.scala"               -> 9,
      "Main.scala"                 -> 8,
      "PromptEncoder.scala"        -> 4,
      "SchedulerCompute.scala"     -> 2,
      "Steps.scala"                -> 2,
      "Support.scala"              -> 1,
      "audio/Lfm3Voice.scala"      -> 3,
      "backend/Backend.scala"      -> 2,
      "backend/EncoderOps.scala"   -> 1,
      "backend/Footprint.scala"    -> 1,
      "cuda/Comparing.scala"       -> 1,
      "cuda/Cuda.scala"            -> 4,
      "cuda/CudaBackend.scala"     -> 7,
      "cuda/CudaTuning.scala"      -> 1,
      "cuda/DenseBudget.scala"     -> 3,
      "cuda/DenseDevice.scala"     -> 11,
      "cuda/DenseEntries.scala"    -> 1,
      "cuda/DenseHistory.scala"    -> 1,
      "cuda/DenseOverlap.scala"    -> 5,
      "cuda/DraftPlacement.scala"    -> 8,
      "cuda/DensePlan.scala"       -> 2,
      "cuda/DevExperts.scala"      -> 1,
      "cuda/DeviceMemory.scala"    -> 1,
      "cuda/EncoderMemory.scala"   -> 1,
      "cuda/EncoderPassTrials.scala" -> 1,
      "cuda/ExpertCache.scala"     -> 1,
      "cuda/HybridExperts.scala"   -> 1,
      "cuda/FileStore.scala"            -> 1,
      "cuda/KernelCode.scala"      -> 1,
      "cuda/PinnedExperts.scala"   -> 1,
      "cuda/PowerLimit.scala"      -> 3,
      "cuda/Products.scala"        -> 4,
      "cuda/RowProducts.scala"     -> 5,
      "cuda/Trials.scala"          -> 2,
      "decision/Ask.scala"         -> 2,
      "decision/Question.scala"    -> 2,
      "gguf/Gguf.scala"            -> 1,
      "model/Architecture.scala"   -> 1,
      "model/DensePlacement.scala" -> 5,
      "model/Layers.scala"         -> 1,
      "model/ModelConfig.scala"    -> 1,
      "model/ModelStore.scala"     -> 2,
      "model/NativeSpeculation.scala" -> 1,
      "model/Transformer.scala"    -> 11,
      "model/WholeText.scala"      -> 4,
      "pull/Puller.scala"          -> 1,
      "server/AgentRoutes.scala"   -> 2,
      "server/AnswerStream.scala"  -> 6,
      "server/HttpIngress.scala"   -> 3,
      "server/OpenAiRoutes.scala"  -> 12,
      "server/HttpError.scala"       -> 6,
      "tokenizer/BoundedJson.scala" -> 1,
      "tokenizer/HarmonyStream.scala" -> 1,
      "tokenizer/Tokenizer.scala"  -> 2,
      "video/Ffmpeg.scala"         -> 2,
      "vision/Gemma3Vision.scala"  -> 1,
      "vision/Gemma4Tower.scala"   -> 1,
      "vision/Idefics3Vision.scala" -> 1,
      "vision/Lfm3Vision.scala"    -> 1,
      "vision/PixtralEncoder.scala" -> 1,
      "vision/PixtralPixels.scala" -> 1,
    )) { source =>
      packagePath.findAllIn(source.code.linesIterator.filterNot(_.trim.startsWith("import ")).mkString("\n")).filterNot(scalaOwn).size
    }
  }

  test("while only where the numeric helpers and two queues need it") {
    limit("while", Map(
      "cpu/ExpertTeam.scala"      -> 2, // worker and completion monitor conditions
      "cpu/ExpertKernel.scala"    -> 1, // walk an expert's routing slots without allocating
      "Loops.scala"               -> 8, // the helpers themselves
      "Lru.scala"                 -> 1, // evicting down to the budget
      "tokenizer/Tokenizer.scala" -> 1, // the queue of candidate pairs
    ))
  }

  // Workers that looked out for their next job for 50 µs before they slept cost a pass up to 15 % (4ba1e32e).
  test("a wait sleeps: only that for an upload, which ends within microseconds, spins") {
    limit("onSpinWait", Map("cuda/ExpertUploads.scala" -> 1))
  }

  test("a var is a decision") {
    limit("var", Map(
      "backend/BatchVectors.scala"        -> 9, // paired SIMD dot and value accumulators
      "backend/AttentionVectors.scala"    -> 5, // SIMD accumulators for products and page softmax reductions
      "cpu/DenseWeights.scala"            -> 11, // packed nibbles, two singletons and four pairs of vector sums in registers
      "cpu/DenseDots.scala"               -> 8, // SIMD accumulators for the eight tokens of a verification burst
      "cpu/MxBlock.scala"                 -> 1, // one floating accumulator for the integer block dots
      "cpu/ExpertRows.scala"              -> 7, // SIMD and scalar dot accumulators
      "cpu/ExpertKernel.scala"            -> 6, // current layer, input, activation, route sizes and slot cursor
      "cpu/ExpertTeam.scala"              -> 5, // worker mailbox, lifetime, failures and interrupt restoration
      "Loops.scala"                      -> 15, // counters and accumulators of the helpers
      "Lru.scala"                        -> 1, // the total cost kept
      "Metrics.scala"                    -> 4, // histogram position, occupancy, time of the last device memory sample and lookup counter selection
      "IdleMemory.scala"                 -> 1, // the time that copies of idle sequences may take now
      "Parking.scala"                    -> 1, // the last runs of a step, of which the fastest is what it takes for a page
      "Scoped.scala"                      -> 1, // carry one result out of the JVM's synchronous Runnable
      "ResponseMemory.scala"              -> 2, // size of the generated result and reserved capacity, with one owner at a time
      "OutputHandover.scala"              -> 1, // cumulative bytes published by the single producer
      "Engine.scala"                     -> 1, // closed
      "Preparation.scala"                -> 5, // remaining memory, pixels, output samples, video visits and source decode work on the request thread
      "PromptEncoder.scala"              -> 1, // the next source number
      "DraftLength.scala"                -> 1, // the round being timed and its start
      "Copying.scala"                    -> 1, // the text that is copied from, the round being timed and whose check is settled
      "LookupGate.scala"                 -> 6, // quiet opportunities and how many are waited for, bursts checked, tokens drafted and kept lately, and bursts that paid
      "Job.scala"                        -> 8, // terminal result awaiting slot release, progress and timeline
      "Predicting.scala"                 -> 1, // the single lane's shifted prediction prefix
      "Scheduler.scala"                  -> 3, // slots, running and the speed of passes
      "SlotShortage.scala"               -> 1, // the count of slots said last
      "model/DenseDraftGate.scala"       -> 2, // speculative time owed and the interval until the next probe, per request
      "model/SessionCache.scala"         -> 7, // the cache a sequence has now, or its rows in host memory, the positions it has memory for, the rows that stay and what was taken out, its pool, and why the cache was lost
      "model/SessionHistory.scala"       -> 4, // retained scores, the fixed prefill prefix, the cache_salt of the request, and what one reader has seen
      "model/latent/GlmCache.scala"      -> 1, // the committed and prepared rows and their absolute positions, owned by one sequence
      "sampling/ConstrainedSampler.scala" -> 2, // grammar position of a single completion, and whether its answer's message has ended
      "StopFilter.scala"                 -> 0,
      "Talk.scala"                       -> 1, // where a spoken answer is
      "backend/CpuBackend.scala"         -> 2, // the four sums of the dot product; the pool a cache is given
      "backend/CpuKvOut.scala"           -> 1, // the first page not yet let go
      "backend/KvPages.scala"            -> 3, // each table's mappings and prepared extent, and each page's owner count
      "cuda/Uploaded.scala"              -> 1, // what was uploaded last and where
      "cuda/CudaBackend.scala"           -> 1, // the pool a cache is given
      "cuda/CacheStorage.scala"          -> 1, // whose rows the block for gathered rows holds a copy of
      "cuda/DenseDevice.scala"            -> 1, // current staging-slot occupant
      "backend/HeapMemory.scala"         -> 2, // headroom for one search and the last collection across placement and serving
      "cuda/DenseTarget.scala"            -> 1, // loaded target the backend must close
      "cuda/Attention.scala"             -> 1, // the plans the calibration measured
      "cuda/Foresight.scala"             -> 11, // the launches walked and those before; the pass before; what stands as foreseen and its graph; the walk; two counts; a program's length, upload count and use of physical page addresses
      "cuda/DecodedWeights.scala"        -> 5, // what is reserved and wanted; the memory and whether it was asked for; where the next weight is written
      "cuda/DeviceMemory.scala"          -> 3, // scratch, peak bytes and whether everything was released
      "cuda/PagePool.scala"              -> 1, // number of occupied pages in each slab
      "cuda/ExpertUses.scala"             -> 2, // shared scale for lazy ageing of the two rankings, and how often an expert changed its place
      "cuda/ExpertPromotions.scala"       -> 5, // withdrawn byte ranges, worker receipt, copy bandwidth, consecutive failures and unspent decode credit
      "cuda/HybridExperts.scala"          -> 3, // steps so far and of the pass, and whether new observations await a checkpoint
      "cuda/ExpertCache.scala"           -> 6, // reserved, usage, lending, use at the last look and the time of uploads, and pinned memory
      "cuda/ExpertLending.scala"         -> 2, // passes since the last look at unused memory, and what more of it would save since then
      "cuda/ExpertWorkspace.scala"       -> 2, // the borrower and the least that was unused
      "cuda/ExpertStage.scala"           -> 2, // the layer whose experts are staged, and what is on its way for the next
      "cuda/MissShares.scala"            -> 1, // how long a kind of work has lately taken beside what was expected
      "cuda/Products.scala"              -> 4, // what calibration measured, how thoroughly, and the plans from it; how many batches of the pass at hand follow each other
      "gguf/Gguf.scala"                  -> 1, // the reader's position in the file
      "model/Streams.scala"              -> 2, // the rows of a pass can become more once before readiness; whether the last lookup of n-gram rows waited for the disk
      "model/SpeculativeGenerator.scala" -> 8, // proposal and verification measurements; pending, finished, next
      "model/TextEncoder.scala"          -> 1, // reusable input staging on the encoder worker, grown to the largest pass
      "model/PredictionLayer.scala"      -> 2, // which rows of which sequence the layer has read, and those that wait; whether it computes with what it has on the device
      "model/LayerMemory.scala"          -> 3, // whether a sequence's own state is ahead of its last mark; the first place its rings still serve; the states a check goes back to
      "model/LayerPass.scala"            -> 2, // size and storage of the prompt residual can change once before readiness; the draft that reads the layers
      "model/DFlashDrafter.scala"        -> 1, // the rows of the target's sequences that the draft has read
      "model/DSparkBlock.scala"          -> 1, // rows of the pass captured last
      "model/DSparkDrafter.scala"        -> 1, // the rows of the single active target sequence that the draft has read
      "model/DraftModel.scala"           -> 1, // the sequences that the small model has read
      "model/Dispensable.scala"          -> 1, // whether a proposer computes with what it has on the device
      "model/TappedRows.scala"           -> 1, // rows of the pass it saw last
      "server/HttpIngress.scala"         -> 5, // the answer's headers and work, its SSE writer and its pulse, owned by the handler; the transfer under way and its alarm, under the alarm's lock
      "server/AnswerStream.scala"        -> 2, // tool calls sent in a stream and whether its writer has started
      "server/ChatEvents.scala"          -> 2, // tool calls sent in a stream, and whether the answer has started
      "server/MessagesEvents.scala"      -> 3, // the open block of the answer, whether it has started and how it ended
      "server/ResponsesEvents.scala"     -> 4, // the item currently open in the answer, whether it has started, how it ended and the number of its next event
      "tokenizer/ResponseReader.scala"   -> 2, // the reader's mode; whether it skips whitespace
      "tokenizer/SampledText.scala"     -> 1, // the unfinished sampled token across callbacks
      "tokenizer/HarmonyStream.scala"   -> 1, // the active header or body of one response
      "tokenizer/MuseGlimmerStream.scala" -> 1, // the active header or body of one response
      "tokenizer/Inkling2Stream.scala"  -> 1, // the active header or body of one response
      "tokenizer/Tokenizer.scala"        -> 1, // bytes of an incomplete character
    ))
  }

  // No placeholder tests (docs/rules.md)

  /** A test that is skipped always or does nothing: `assume(false` (except on the line after a
    * `catch`, where it skips when the sandbox refuses a socket) and a body that is empty, `()` or
    * `???`. Whether a body asserts something cannot be read from its text without false hits
    * (most delegate to a helper that asserts), so only these two forms are refused.
    */
  private def placeholders(name: String, lines: Seq[String]): Seq[String] =
    val skipped = "\\bassume\\(\\s*false\\b".r
    val empty   = "\\btest\\(\"\"[^{\\n]*\\)\\s*\\{\\s*(?:\\(\\)|\\?\\?\\?)?\\s*\\}".r
    val always = lines.indices.filter { i =>
      skipped.findFirstIn(lines(i)).isDefined && !lines.take(i).findLast(_.trim.nonEmpty).exists(_.contains("catch"))
    }.map(i => s"$name:${i + 1}: assume(false) skips the test always")
    val text   = lines.mkString("\n")
    val nothing = empty.findAllMatchIn(text).map(m => s"$name:${text.take(m.start).count(_ == '\n') + 1}: the test's body does nothing").toSeq
    always ++ nothing

  test("no test is a placeholder: none skipped always, none with an empty body") {
    val tests = Path.of("src/test/scala")
    assume(Files.isDirectory(tests), "the test sources are not where the tests run")
    val files = Using.resource(Files.walk(tests))(_.iterator.asScala.filter(_.toString.endsWith(".scala")).toList).sortBy(_.toString)
    assert(files.length > 100, files.length)
    val offences = files.flatMap(path => placeholders(tests.relativize(path).toString, codeLines(path)))
    assert(offences.isEmpty, offences.mkString("docs/rules.md: placeholder tests\n", "\n", ""))
  }

  // Its limits are made for a real card, and mean nothing on the software card.
  test("a suite that asks for a card is a CardSuite") {
    val tests = Path.of("src/test/scala")
    assume(Files.isDirectory(tests), "the test sources are not where the tests run")
    val asks = Seq("Fixtures.hasCuda", "SoftCard.present")
    val offences = Using.resource(Files.walk(tests))(_.iterator.asScala.filter(_.toString.endsWith("Suite.scala")).toList).sortBy(_.toString)
      .filter { path =>
        val code = codeLines(path)
        code.exists(line => asks.exists(line.contains)) && code.exists(line => line.startsWith("class ") && line.contains(" extends munit.FunSuite"))
      }
    assert(offences.isEmpty, offences.mkString("docs/rules.md: a suite that asks for a card extends CardSuite\n", "\n", ""))
  }

  // munit holds a lock of the suite while it works out the condition of `assert`.
  private val WaitInAssert =
    """(?<![\w.])assert\((?:[^(),]|\((?:[^()]|\((?:[^()]|\([^()]*\))*+\))*+\))*?\.(?:await|tryAcquire|waitFor|awaitTermination|(?:get|join|poll)(?=\([^()]*(?:SECONDS|ofSeconds|ofMillis)))\(""".r

  test("no test waits inside assert: assertWaited waits before munit takes its lock") {
    val tests = Path.of("src/test/scala")
    assume(Files.isDirectory(tests), "the test sources are not where the tests run")
    val offences = Using.resource(Files.walk(tests))(_.iterator.asScala.filter(_.toString.endsWith(".scala")).toList).sortBy(_.toString)
      .flatMap(path => WaitInAssert.findAllIn(codeLines(path).mkString("\n")).map(found => s"$path: $found"))
    assert(offences.isEmpty, offences.mkString("docs/rules.md: waits inside assert\n", "\n", ""))
    def found(code: String) = WaitInAssert.findFirstIn(code).isDefined
    val (open, wait) = ("assert(", "done.await(5, SECONDS)")
    assert(Seq(s"$open$wait)", s"$open!$wait, 1)", s"${open}ended.get(3, TimeUnit.SECONDS).contains(1))", s"$open\n  f(x)(y) && $wait)").forall(found))
    assert(!Seq(s"assertWaited($wait)", s"${open}ready); $wait", s"${open}map.get(3).isEmpty)", s"${open}ready, $wait)").exists(found))
  }

  test("the placeholder check finds a skipped and an empty test and lets a skip after a catch be") {
    val q = "\""
    assertEquals(placeholders("A", Seq(s"  test($q$q) {", "    assume(false, ...)", "  }")).length, 1)
    assertEquals(placeholders("A", Seq(s"  test($q$q) {}", s"  test($q$q.tag(Slow)) { () }", s"  test($q$q) {", "  ???", "  }")).length, 3)
    assertEquals(placeholders("A", Seq("    catch case e: SocketException =>", "      assume(false, ...)", s"  test($q$q) { limit($q$q) }")), Nil)
  }

  /** A file has a limit on its code. What explains the code does not count: a comment never
    * makes a file too long, so nothing is gained by leaving one out.
    */
  test("no file has much code") {
    assume(Files.isDirectory(root), "the sources are not where the tests run")
    val long = sources.map(s => (s.name, s.code.linesIterator.count(_.exists(!_.isWhitespace)))).filter((_, lines) => lines > 400)
    assert(long.isEmpty, long.map((name, lines) => s"$name: $lines lines of code").mkString("; "))
  }
