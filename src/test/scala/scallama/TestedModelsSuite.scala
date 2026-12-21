package scallama

import scallama.gguf.{GgufFile, GgufSummary}
import scallama.model.{Architecture, HeaderName, Identity, LibraryName, TestedModel, TestedModels, Verified}
import scallama.tokenizer.{ChatFormat, ChatTemplate}
import java.nio.file.{Files, Path}

/** Which models the engine was tried with, how a model is known for one of them, and what
  * is said of one that is not: from headers that are made up here.
  */
class TestedModelsSuite extends MadeUpStore, NeedsInternalFiles:
  private def header(entries: (String, String | Int | Seq[String])*): GgufSummary =
    val file = Files.createTempFile("scallama-header", ".gguf")
    try
      Files.write(file, gguf(entries*))
      GgufFile.summary(file)
    finally Files.delete(file)

  private val qwen3      = header("general.architecture" -> "qwen3", "general.basename" -> "Qwen3", "general.name" -> "Qwen3 14B", "general.size_label" -> "14B")
  private val nameless   = header("general.architecture" -> "gemma3")
  private val newer      = header("general.architecture" -> "qwen35", "general.basename" -> "Qwen3.8", "general.size_label" -> "9B")
  private val encoder    = header("general.architecture" -> "bert", "general.name" -> "all-MiniLM-L6-v2")

  test("a model is known by its family, by Ollama's name for it where it was found by one, and by what its file calls it"):
    assertEquals(Identity.of(Some("qwen3:14b"), qwen3), Identity("qwen3", Some(LibraryName("qwen3", "14b")), Some(HeaderName("Qwen3", "14B"))))
    assertEquals(Identity.of(Some("gemma3"), nameless), Identity("gemma3", Some(LibraryName("gemma3", "latest")), None))
    // A file given by its path, a model of someone's namespace and one from Hugging Face have no name of Ollama's library.
    for name <- Seq(None, Some("someone/qwen3:14b"), Some("hf.co/someone/Qwen3-14B-GGUF:Q4_K_M")) do
      assertEquals(Identity.of(name, qwen3).library, None, name)
    // Where there is no base name the name stands for it, and a file without a size label has an empty one.
    assertEquals(Identity.of(None, encoder).header, Some(HeaderName("all-MiniLM-L6-v2", "")))
    assertEquals(Identity.of(None, header("general.name" -> "x")).family, "unknown")

  test("a model of the list is tested: by its name in a store, by its file given by a path, and in another quantization"):
    def tested(name: Option[String], file: GgufSummary) = Support.of(name, file) match
      case Support.Tested(model) => Some(model.name)
      case _                     => None
    assertEquals(tested(Some("qwen3:14b"), qwen3), Some("qwen3:14b"))
    assertEquals(tested(None, qwen3), Some("qwen3:14b"))
    assertEquals(tested(Some("hf.co/someone/Qwen3-14B-GGUF:Q8_0"), qwen3), Some("qwen3:14b"))
    assertEquals(tested(Some("qwen3:14b-q8_0"), header("general.architecture" -> "qwen3")), Some("qwen3:14b"))
    // Ollama's own file of gemma3:4b names nothing: it is known by the name it was found by.
    assertEquals(tested(Some("gemma3:4b"), nameless), Some("gemma3:4b"))
    assertEquals(tested(Some("qwen3.5"), header("general.architecture" -> "qwen35")), Some("qwen3.5:latest"))
    assertEquals(tested(None, encoder), Some("all-minilm:latest"))
    assertEquals(Support.of(Some("llama3.2:1b"), header("general.architecture" -> "llama")).word, "tested")

  test("a store tag that is shorter than the tried tag is found by the file header, not by the tag"):
    val kev = TestedModels.all.find(_.name == "kev:0.8b-q8_0")
    assert(kev.isDefined, "kev not in list")
    val byHeader = Identity("qwen35", Some(LibraryName("kev", "0.8b")), Some(HeaderName("kev", "0.8B")))
    val byTag    = Identity("qwen35", Some(LibraryName("kev", "0.8b")), None)
    assertEquals(TestedModels.find(byHeader), kev)
    assertEquals(TestedModels.find(byTag), None)

  test("a model of a family the engine runs that is not on the list is supported and not tested"):
    assertEquals(Support.of(Some("qwen3.8:9b"), newer), Support.Untested(Architecture.Qwen35))
    assertEquals(Support.of(None, newer), Support.Untested(Architecture.Qwen35))
    // Another size of a model that was tried was not tried.
    assertEquals(Support.of(Some("qwen3:8b"), header("general.architecture" -> "qwen3", "general.basename" -> "Qwen3", "general.size_label" -> "8B")), Support.Untested(Architecture.Qwen3))
    assertEquals(Support.of(Some("qwen3:140b"), header("general.architecture" -> "qwen3")), Support.Untested(Architecture.Qwen3))
    // A file that names nothing, given by its path, is not recognized: the weaker claim.
    assertEquals(Support.of(None, nameless), Support.Untested(Architecture.Gemma3))
    // A name of the list on a model of another family is not that model.
    assertEquals(Support.of(Some("qwen3:14b"), header("general.architecture" -> "llama")), Support.Untested(Architecture.Llama))
    assertEquals(Support.of(Some("someone/qwen3:14b"), header("general.architecture" -> "qwen3")), Support.Untested(Architecture.Qwen3))
    assertEquals(Support.Untested(Architecture.Qwen3).word, "supported, not tested")

  test("a family the engine does not run is not supported, and its refusal is one sentence that names it"):
    assertEquals(Support.of(None, header("general.architecture" -> "modern-bert")), Support.Unsupported("modern-bert"))
    assertEquals(Support.of(None, header("general.name" -> "x")), Support.Unsupported("unknown"))
    assertEquals(Support.Unsupported("modern-bert").word, "not supported")
    val refusal = Architecture.parse("modern-bert").left.getOrElse("")
    assert(refusal.startsWith("'modern-bert' is a family of models this engine does not run: it runs qwen3, qwen2, ") && refusal.endsWith("(docs/models.md lists the models that were tried)."), refusal)
    assert(!refusal.contains("\n") && Architecture.values.filter(_.runnable).forall(family => refusal.contains(family.id)) && !refusal.contains(Architecture.Inkling2Loop.id), refusal)

  test("nothing is said of a tested model, and one line of a model that was never tried"):
    assertEquals(Support.line("qwen3:14b", Support.of(Some("qwen3:14b"), qwen3), ChatFormat.OfFamily, tools = true), None)
    assertEquals(Support.line("modern-encoder", Support.Unsupported("modern-bert"), ChatFormat.Unknown, tools = false), None)
    val untested = Support.of(Some("qwen3.8:9b"), newer)
    assertEquals(
      Support.line("qwen3.8:9b", untested, ChatFormat.OfFamily, tools = true),
      Some("qwen3.8:9b is of a family this engine runs (qwen35), but the model itself is not on the list of models that were tried: " +
        "tool calls, reasoning or its chat format may not work as expected (docs/models.md has the list)."),
    )
    val marked = Support.line("tiny:1b", Support.Untested(Architecture.Llama), ChatFormat.ByMarks, tools = false).getOrElse("")
    assert(marked.endsWith("(docs/models.md has the list). Its chat format was recognized by its marker tokens, not by a template of its family: plain conversation, no tool calls."), marked)
    val raw = Support.line("tiny:1b", Support.Untested(Architecture.Llama), ChatFormat.Unknown, tools = false).getOrElse("")
    assert(raw.endsWith("Its chat format is not one this engine knows: it continues a text (--raw) and holds no conversation."), raw)
    for line <- Seq(marked, raw) do assert(!line.contains("\n") && line.contains("tiny:1b is of a family this engine runs (llama)"), line)

  test("a chat format is the family's, or one recognized by its marks, or none"):
    def found(family: String, marks: String*) = ChatTemplate.found(family, marks.toSet, None)
    assertEquals(found("qwen35"), ChatFormat.OfFamily)
    assertEquals(found("llama", "<|start_header_id|>"), ChatFormat.OfFamily)
    assertEquals(found("granite", "<|im_start|>"), ChatFormat.OfFamily)
    assertEquals(found("llama", "<|im_start|>"), ChatFormat.ByMarks)
    assertEquals(found("qwen2", "<｜User｜>", "<|im_start|>"), ChatFormat.ByMarks)
    assertEquals(found("granite", "<|start_of_role|>"), ChatFormat.Unknown)
    assertEquals(ChatTemplate.found("llama", Set.empty, Some("[INST] {{ .Prompt }} [/INST]")), ChatFormat.ByMarks)
    // What is picked is what was picked before the two ways were told apart.
    assertEquals(ChatTemplate.select("llama", Set("<|start_header_id|>")), Some(ChatTemplate.Llama3))
    assertEquals(ChatTemplate.select("granite", Set("<|start_header_id|>")), Some(ChatTemplate.Llama3))
    assertEquals(ChatTemplate.select("qwen2", Set("<｜User｜>", "<|im_start|>")), Some(ChatTemplate.Turns.DeepSeek))
    assertEquals(ChatTemplate.select("gemma3", Set.empty), Some(ChatTemplate.Gemma3))
    assert(ChatTemplate.select("llama", Set("<|im_start|>")).exists(_.toolSyntax.isEmpty))
    assertEquals(ChatTemplate.select("granite", Set.empty), None)

  test("the list names each model once, by a name of Ollama's library, with what was verified"):
    val names = TestedModels.all.map(_.name)
    assertEquals(names.distinct, names)
    assert(names.forall(_.matches("[a-z0-9.-]+:[a-z0-9._-]+")), names)
    assert(TestedModels.all.forall(_.verified.nonEmpty))
    // Each is found by its own name and, where its file names it, by its header.
    for model <- TestedModels.all do
      assertEquals(TestedModels.find(Identity(model.family.id, Some(LibraryName(model.name.takeWhile(_ != ':'), model.name.dropWhile(_ != ':').drop(1))), None)), Some(model))
      for header <- model.header do assertEquals(TestedModels.find(Identity(model.family.id, None, Some(header))), Some(model))
    assertEquals(TestedModels.all.find(_.name == "llama3.2:1b").map(_.verified), Some(Set(Verified.Text, Verified.Tools)))

  /** The first cell of each row of a table of docs/models.md, with the row. */
  private def modelRows: Seq[(String, String)] =
    Files.readString(Path.of("docs/models.md")).linesIterator.filter(_.startsWith("| ")).map(row => row.split('|')(1).trim -> row).toSeq

  /** Whether a cell of the table names `name`, with the default tag written as the page writes it. */
  private def names(cell: String, name: String): Boolean =
    val model = name.takeWhile(_ != ':')
    val tag   = name.drop(model.length + 1)
    val words = cell.split("[ ,]+").toSeq
    words.contains(name) || (words.exists(_.startsWith(s"$model:")) && words.contains(tag)) || (tag == "latest" && words.contains(model))

  test("every model of the list is in the table of docs/models.md"):
    assume(Files.isRegularFile(Path.of("docs/models.md")), "the docs are not where the tests run")
    val missing = TestedModels.all.map(_.name).filterNot(name => modelRows.exists((cell, _) => names(cell, name)))
    assertEquals(missing, Nil)

  /** The tested models whose row in docs/models.md says only that they work: no link that
    * names the model and no reference check described. A debt (`TODO.md`, "Models with no
    * written comparison"): each leaves this list when its row gets a comparison, and the
    * test below fails for one that has, so that the list only shrinks.
    */
  private val noWrittenComparison = Set.empty[String]

  private val anchorOf = "#+\\s*(.*)".r

  /** The anchors of a document: its headings, as GitHub writes them. */
  private def anchors(file: Path): Set[String] =
    Files.readString(file).linesIterator.collect { case anchorOf(heading) if heading.nonEmpty => heading }
      .map(_.replace("`", "").toLowerCase.replaceAll("[^a-z0-9 _-]", "").replace(' ', '-')).toSet

  /** What is wrong with a link of a row: nothing, or why it does not lead to a record. */
  private def brokenLink(target: String): Option[String] =
    if target.startsWith("http") then None
    else
      val (file, anchor) = target.span(_ != '#')
      val path           = Path.of("docs").resolve(if file.isEmpty then "models.md" else file)
      if !Files.isRegularFile(path) then Some(s"$target: no such document")
      else Option.when(anchor.nonEmpty && !anchors(path)(anchor.drop(1)))(s"$target: no such heading in $file")

  /** A link names a model where its address carries the model's own name, with the
    * punctuation that a heading or a path leaves out; a link of any other address is a
    * record of something else and is no evidence for this model.
    */
  private def linkNamesModel(target: String, name: String): Boolean =
    def normalized(text: String) = text.toLowerCase.replaceAll("[^a-z0-9]", "")
    val model                     = normalized(name.takeWhile(_ != ':'))
    model.nonEmpty && normalized(target).contains(model)

  private val comparator = "checked against a reference implementation|tokenizer library|verify\\.sh".r
  private val link       = "\\]\\(([^)\\s]+)\\)".r

  /** Words that say a capability was checked, as `docs/models.md` writes it. Text is the
    * checkpoint itself and is held by the comparison, not by a word.
    */
  private val capabilityWords: Map[Verified, Seq[String]] = Map(
    Verified.Tools     -> Seq("tool call", "function call", "tools"),
    Verified.Reasoning -> Seq("reason"),
    Verified.Images    -> Seq("image", "vision"),
    Verified.Sound     -> Seq("sound", "audio", "hear"),
    Verified.Video     -> Seq("video"),
    Verified.Speech    -> Seq("speech", "speak", "aloud"),
    Verified.Vectors   -> Seq("vector", "cosine", "dimension", "embedding"),
    Verified.Decisions -> Seq("decision", "probabilit"),
  )

  /** Whether a row gives evidence for the checkpoint: a link to a record that names the
    * model, or a reported reference check of the checkpoint.
    */
  private def checkpoint(row: String, model: TestedModel): Boolean =
    link.findAllMatchIn(row).exists(m => linkNamesModel(m.group(1), model.name)) || comparator.findFirstIn(row).isDefined

  /** What is wrong with the evidence of a model's row: the checkpoint, and each capability
    * the registry claims beyond text.
    */
  private def evidenceFaults(model: TestedModel, row: String): Seq[String] =
    val listed = noWrittenComparison(model.name)
    val compared = checkpoint(row, model)
    val missing = model.verified.filter(_ != Verified.Text).toSeq.sortBy(_.word).filterNot { capability =>
      capabilityWords.getOrElse(capability, Nil).exists(word => row.toLowerCase.contains(word))
    }
    val faults =
      Option.when(!listed && !compared)(s"${model.name}: its row in docs/models.md neither links to a record that names the model nor reports a reference check").toSeq ++
        missing.map(capability => s"${model.name}: its row does not say that ${capability.word} was checked") ++
        Option.when(compared && listed)(s"${model.name}: it has a link or a result now -- take it out of noWrittenComparison").toSeq
    faults

  test("each model of the list has a row that gives evidence for the checkpoint and for every capability claimed") {
    requireInternalFiles("TODO.md")
    assume(Files.isRegularFile(Path.of("docs/models.md")), "the docs are not where the tests run")
    val faults = TestedModels.all.map(_.name).flatMap { name =>
      modelRows.find((cell, _) => names(cell, name)).map(_._2).toSeq.flatMap { row =>
        val model  = TestedModels.all.find(_.name == name).getOrElse(fail(s"$name is not on the list"))
        val links  = link.findAllMatchIn(row).map(_.group(1)).toSeq
        val broken = links.flatMap(brokenLink).map(why => s"$name: link $why")
        broken ++ evidenceFaults(model, row)
      }
    }
    // A name on the list is a debt, and a debt is in TODO.md.
    val todo    = Files.readString(Path.of("TODO.md")).linesIterator.find(_.startsWith("- **Models with no written comparison")).getOrElse("")
    val undebted = noWrittenComparison.filterNot(name => todo.contains(name)).toSeq.sorted.map(name => s"$name is in noWrittenComparison but its line 'Models with no written comparison' in TODO.md does not name it")
    val unknown = noWrittenComparison.filterNot(name => TestedModels.all.exists(_.name == name)).toSeq.sorted.map(name => s"$name is in noWrittenComparison but not on the list")
    assertEquals(faults ++ unknown ++ undebted, Nil)
  }

  test("a link of any address is no evidence, and each claimed capability needs its word") {
    val model = TestedModel("qwen3:14b", Architecture.Qwen3, None, Set(Verified.Text, Verified.Tools, Verified.Images))
    assertEquals(evidenceFaults(model, "works; [notes](limitations.md#limitations)").size, 3)
    assertEquals(evidenceFaults(model, "works, with images; a tool call was checked; answers checked against a reference implementation"), Nil)
    assertEquals(evidenceFaults(model, "works; [the comparison](model-validation.md#qwen3-14b)").size, 2)
    assert(linkNamesModel("model-validation.md#qwen3-14b", "qwen3:14b"))
    assert(linkNamesModel("model-validation.md#gemma-2", "gemma2:2b"))
    assert(linkNamesModel("https://huggingface.co/google/embeddinggemma-2", "embeddinggemma-2:740m"))
    assert(!linkNamesModel("limitations.md#limitations", "qwen3:14b"))
    assert(!linkNamesModel("model-validation.md#gemma-2", "qwen3:14b"))
    val reasoning = TestedModel("gpt-oss:20b", Architecture.GptOss, None, Set(Verified.Text, Verified.Reasoning))
    assertEquals(evidenceFaults(reasoning, "works; answers checked against a reference implementation"), Seq("gpt-oss:20b: its row does not say that reasoning was checked"))
    val decisions = TestedModel("d1:3b", Architecture.Lfm2, None, Set(Verified.Decisions))
    assertEquals(evidenceFaults(decisions, "works; probabilities checked against a reference implementation"), Nil)
  }
