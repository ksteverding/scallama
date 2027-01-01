package scallama

import java.nio.charset.StandardCharsets.US_ASCII
import java.nio.file.{Files, Path}
import scala.util.Using
import scallama.backend.KvCacheType
import scallama.cuda.CudaError
import scallama.model.{Input, Lens, LensAsk, LensLayers, LensPlan, LensPositions, LensReading, LensResiduals, LensTap, ModelConfig}
import scallama.server.RequestParser
import scallama.tokenizer.Tokenizer

/** Two readings of the same prompt. Each engine is closed before loading the next. */
private[scallama] object LensCompare:
  private type Load = (String, EngineOptions) => Engine

  private def refuse(why: String): Nothing = throw UsageError(s"--compare: $why")
  private def accepted[A](result: Either[Rejection, A]): A = result.fold(r => refuse(r.message), identity)

  def run(opts: Args)(load: Load): Unit =
    val name = opts.required(CliOption.Model)
    val other = opts.required(CliOption.Compare)
    val prompt = LensCommand.prompt(opts)
    val options = EngineArgs(opts, EngineArgs.DefaultParallel)
    val ask = LensCommand.ask(opts).copy(top = LensPicture.Listed)
    val request = if opts.flag(CliOption.Positions) then ask else ask.copy(positions = LensPositions.All)
    val html = opts.get(CliOption.Html).map(Path.of(_))
    val saved = other.endsWith(".json")
    if saved && !Files.isRegularFile(Path.of(other)) then refuse(s"$other is not a regular JSON file")
    // A GGUF input can have several parts and separate files for n-grams or images.
    for path <- html if Files.isRegularFile(path) do
      val header = Using.resource(Files.newInputStream(path))(_.readNBytes(4))
      if header.sameElements("GGUF".getBytes(US_ASCII)) ||
          saved && Files.isSameFile(path, Path.of(other)) then refuse("--html would overwrite a model or reading")
    val report =
      if saved then Using.resource(load(name, options))(fromFile(_, options, prompt, request, Path.of(other)))
      else
        try live(name, options, other, prompt, request, load)
        catch case error: CudaError.NoDevice if other == "exact" =>
          refuse(s"${error.reason}. --compare exact needs a CUDA GPU. For a single reading, use --backend cpu without --compare exact.")
    html match
      case _ if opts.flag(CliOption.Json) => println(ujson.write(report.json, indent = 2))
      case Some(path) =>
        Files.writeString(path, report.page)
        Console.err.println(s"Lens comparison written to $path")
      case None => report.lines.foreach(println)

  private def plan(engine: Engine, prompt: Prompt, ask: LensAsk): LensPlan =
    val effective = LensCommand.withDefaultEffort(prompt, engine)
    accepted(engine.lensPlan(effective, ask.copy(top = ask.top.min(engine.config.vocabSize))))

  private def nameOf(engine: Engine, options: EngineOptions): String =
    val exact = if options.exact then " exact" else ""
    s"${Path.of(engine.modelName).getFileName} (${engine.backendName}$exact, ${engine.kvCacheFormat} KV)"

  private final case class First(name: String, config: ModelConfig, tokenizer: Tokenizer, words: LensReading, states: LensResiduals):
    def check(engine: Engine, next: LensPlan): Unit =
      val b = engine.config
      if config.architecture != b.architecture || config.layers != b.layers || config.dim != b.dim ||
          config.streams != b.streams || config.vocabSize != b.vocabSize then
        refuse("the models differ in architecture, layer count, residual shape or vocabulary size")
      val vocab = engine.tokenizer
      if tokenizer.vocabSize != vocab.vocabSize || (0 until vocab.vocabSize).exists(i =>
          tokenizer.isSpecial(i) != vocab.isSpecial(i) || !tokenizer.rawBytes(i).sameElements(vocab.rawBytes(i))) then
        refuse("the two files have different vocabularies")
      samePrompt(words, next)

  private def samePrompt(words: LensReading, next: LensPlan): Unit =
    if !next.inputs.sameElements(Input.tokens(words.prompt.toArray)) then refuse("the prompt token IDs differ")

  private def live(name: String, options: EngineOptions, other: String, prompt: Prompt, ask: LensAsk, load: Load): LensReport =
    val (reference, settings) = other match
      case "cpu"   => name -> options.copy(device = Device.Cpu, exact = false, kvCacheType = KvCacheType.Native)
      case "exact" => name -> options.copy(device = Device.Cuda, exact = true, kvCacheType = KvCacheType.Native)
      case model   => model -> options
    LensResiduals.withFile { file =>
      val first = Using.resource(load(name, options)) { engine =>
        val requested = plan(engine, prompt, ask)
        val states = LensResiduals(engine.config, requested.taps, file)
        val words = finite(nameOf(engine, options))(accepted(LensRequests.read(engine, requested.copy(residuals = Some(states.save)))))
        First(nameOf(engine, options), engine.config, engine.tokenizer, words, states)
      }
      Using.resource(reachable(other)(load(reference, settings))) { engine =>
        val requested = plan(engine, prompt, ask)
        first.check(engine, requested)
        val words = finite(nameOf(engine, settings))(accepted(LensRequests.read(engine, requested.copy(residuals = Some(first.states.compare)))))
        LensReport(first.name, nameOf(engine, settings), first.tokenizer, first.words, words, Some(first.states.result))
      }
    }

  /** The processor unpacks most dense models to four bytes a weight, which the heap of a card's run does not hold. */
  private def reachable(other: String)(load: => Engine): Engine =
    try load
    catch case _: OutOfMemoryError if other == "cpu" =>
      refuse("the processor needs more Java heap for this model, about four bytes for each weight of a dense one. " +
        "Set SCALLAMA_HEAP if the host has that memory, or use --compare exact, which stays on the card.")

  /** A NaN is itself the answer to "where does it go wrong?", so it gets a sentence and not a stack of internals. */
  private def finite[A](reading: String)(read: => A): A =
    try read
    catch case LensResiduals.Nonfinite(tap, stream) =>
      refuse(s"$reading has a NaN or an infinity after layer ${tap.layer}, position ${tap.row}, stream $stream. " +
        "The layers read before it in that pass were finite. This is a fault of that run, and nothing after it can be compared.")

  private def savedReading(path: Path, tokenizer: Tokenizer): LensReading =
    // The JSON tree and the reading both need room. Refuse a large document before parsing it.
    val limit = (256L << 20).min(Runtime.getRuntime.maxMemory / 16).toInt
    val bytes = Using.resource(Files.newInputStream(path))(_.readNBytes(limit + 1))
    if bytes.length > limit then refuse(s"saved JSON exceeds $limit bytes, use a smaller reading")
    val json = RequestParser.document(bytes, "the saved reading").fold(error => refuse(error.message), identity)
    SavedLens.read(json, tokenizer)

  private def fromFile(engine: Engine, options: EngineOptions, prompt: Prompt, ask: LensAsk, path: Path): LensReport =
    val old = savedReading(path, engine.tokenizer)
    val layers = Lens.layers(engine.config, ask).fold(refuse, _.toSet)
    val rows = Lens.rows(ask.positions, old.prompt.length, 0).fold(refuse, identity)
    val shared = old.cells.filter(c => layers(c.layer) && rows.contains(c.position))
    if shared.isEmpty then refuse("no saved layer and position is in the requested reading")
    val restricted = ask.copy(layers = Some(LensLayers.Selected(shared.map(_.layer).distinct)),
      positions = LensPositions.Selected(shared.map(_.position).distinct))
    val requested = plan(engine, prompt, restricted)
    samePrompt(old, requested)
    val taps = shared.map(c => LensTap(c.layer, c.position)).toIndexedSeq
    val words = accepted(LensRequests.read(engine, requested.copy(taps = taps)))
    LensReport(nameOf(engine, options), s"saved ${path.getFileName}", engine.tokenizer, words, old.copy(cells = shared), None)
