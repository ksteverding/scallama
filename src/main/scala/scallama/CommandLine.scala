package scallama

import scallama.model.LensSteering

private[scallama] enum CliValue:
  case Value, Flag, Switch

import CliValue.*
import CommandLine.{EngineCommands, Generating}

/** Every option that a command reads has a spelling, a form for its value and the commands that use it. */
enum CliOption(val name: String, private[scallama] val value: CliValue, val commands: Set[String]):
  case EmbeddingModel extends CliOption("embedding-model", Value, Set("serve"))
  case Model extends CliOption("model", Value, EngineCommands ++ Set("inspect", "tokenize"))
  case Prompt extends CliOption("prompt", Value, Set("generate", "tokenize", "embed", "lens"))
  case Request extends CliOption("request", Value, Set("decide"))
  case Context extends CliOption("context", Value, EngineCommands)
  case Parallel extends CliOption("parallel", Value, EngineCommands)
  case System extends CliOption("system", Value, Set("chat", "generate", "lens"))
  case Tokens extends CliOption("tokens", Value, Set("bench"))
  case Runs extends CliOption("runs", Value, Set("bench"))
  case Requests extends CliOption("requests", Value, Set("bench"))
  case MaxTokens extends CliOption("max-tokens", Value, Set("chat", "generate", "lens"))
  case ReasoningEffort extends CliOption("reasoning-effort", Value, Set("chat", "generate", "lens"))
  case Think extends CliOption("think", Flag, Set("chat", "generate", "lens"))
  case Temp extends CliOption("temp", Value, Set("chat", "generate"))
  case TopK extends CliOption("top-k", Value, Set("chat", "generate"))
  case TopP extends CliOption("top-p", Value, Set("chat", "generate"))
  case MinP extends CliOption("min-p", Value, Set("chat", "generate"))
  case Seed extends CliOption("seed", Value, Set("chat", "generate"))
  case Image extends CliOption("image", Value, Set("generate"))
  case Audio extends CliOption("audio", Value, Set("generate"))
  case Video extends CliOption("video", Value, Set("generate"))
  case VideoParts extends CliOption("video-parts", Flag, Set("generate"))
  case Speak extends CliOption("speak", Value, Set("generate"))
  case ReadOut extends CliOption("read-out", Value, Set("generate"))
  case Voice extends CliOption("voice", Value, Set("generate"))
  case Language extends CliOption("language", Value, Set("generate"))
  case Host extends CliOption("host", Value, Set("serve", "stats"))
  case Port extends CliOption("port", Value, Set("serve", "stats", "lens"))
  case Watch extends CliOption("watch", Value, Set("stats", "lens"))
  case Json extends CliOption("json", Flag, Set("generate", "lens", "list", "stats"))
  case Backend extends CliOption("backend", Value, EngineCommands)
  case Gpu extends CliOption("gpu", Value, EngineCommands)
  case AtContextEnd extends CliOption("at-context-end", Value, EngineCommands)
  case Exact extends CliOption("exact", Flag, EngineCommands)
  case StableHistory extends CliOption("stable-history", Switch, Set("chat", "serve"))
  case Draft extends CliOption("draft", Value, Generating)
  case Projector extends CliOption("projector", Value, EngineCommands)
  case NgramTable extends CliOption("ngram-table", Value, EngineCommands)
  case ImageTokens extends CliOption("image-tokens", Value, EngineCommands)
  case Raw extends CliOption("raw", Flag, Set("generate", "lens"))
  case Logprobs extends CliOption("logprobs", Flag, Set("generate"))
  case KvCache extends CliOption("kv-cache", Value, EngineCommands)
  case PrefixSharing extends CliOption("prefix-sharing", Switch, EngineCommands)
  case StableBatching extends CliOption("stable-batching", Flag, EngineCommands)
  case Assistant extends CliOption("assistant", Value, Generating)
  case DraftLength extends CliOption("draft-length", Value, Generating)
  case DraftMinConfidence extends CliOption("draft-min-confidence", Value, Generating)
  case Top extends CliOption("top", Value, Set("lens", "generate"))
  case Layers extends CliOption("layers", Value, Set("lens"))
  case Positions extends CliOption("positions", Value, Set("lens"))
  case MaskPunctuation extends CliOption("mask-punctuation", Flag, Set("lens"))
  case Lens extends CliOption("lens", Value, Set("lens", "serve"))
  case Html extends CliOption("html", Value, Set("lens"))
  case From extends CliOption("from", Value, Set("lens"))
  case Gloss extends CliOption("gloss", Value, Set("lens"))
  case Beside extends CliOption("beside", Value, Set("lens"))
  case English extends CliOption("english", Flag, Set("lens"))
  case Compare extends CliOption("compare", Value, Set("lens"))
  case Steer extends CliOption("steer", Value, Set("lens"))
  case DraftsFor extends CliOption("drafts-for", Value, Set("list"))

  def flag: String = s"--$name"

private[scallama] object CommandLine:
  import CliOption.*

  val Commands: Seq[String] =
    Seq("run", "chat", "generate", "serve", "bench", "pull", "list", "embed", "decide", "tokenize", "inspect", "lens", "stats", "version", "help")
  val Generating = Set("chat", "generate", "serve", "bench")
  val EngineCommands = Generating ++ Set("embed", "decide", "lens")
  val RunChat = "run without a prompt"
  val RunGenerate = "run with a prompt"

  lazy val options: Seq[CliOption] = CliOption.values.toSeq
  private lazy val byName = options.map(option => option.name -> option).toMap
  def named(name: String): Option[CliOption] = byName.get(name)
  def optionsOf(command: String): Seq[CliOption] = options.filter(_.commands(command)).sortBy(_.name)

  private def places(option: CliOption): Seq[String] =
    val run =
      if option.commands("chat") && option.commands("generate") then Seq("run")
      else if option.commands("generate") then Seq(RunGenerate)
      else if option.commands("chat") then Seq(RunChat)
      else Nil
    option.commands.toSeq.sorted ++ run

  def refuseUnlessTaken(command: String, invokedAs: String, option: CliOption): Unit =
    if !option.commands(command) then
      throw UsageError(Messages.optionNotTaken(invokedAs, option.flag, places(option)))

  /** Detect the options even when the command's other arguments are positional. */
  def withoutOptions(command: String, arguments: List[String]): Unit =
    Args.parseFor(command, arguments.dropWhile(word => !word.startsWith("--")))
    ()

  final case class Invocation(command: String, options: Args)

  /** The prompt that `run MODEL` takes from its arguments, and the arguments after it.
    * The prompt is the word directly after the model, unless that word is an option,
    * or the word after `--`.
    */
  final case class PositionalPrompt(text: String, rest: List[String])

  def positionalPrompt(arguments: List[String]): Option[PositionalPrompt] = arguments match
    case "--" :: text :: tail => Some(PositionalPrompt(text, tail))
    case text :: tail if !Args.isOption(text) => Some(PositionalPrompt(text, tail))
    case _ => None

  def run(model: String, arguments: List[String]): Invocation =
    val (prompt, rest) = positionalPrompt(arguments).fold((Option.empty[String], arguments))(found => (Some(found.text), found.rest))
    if prompt.isDefined && Args.givesPrompt(rest) then
      throw UsageError("the prompt is given twice: after the model's name, and with --prompt")
    val generating = prompt.isDefined || Args.givesPrompt(rest)
    val command = if generating then "generate" else "chat"
    val invokedAs = if generating then RunGenerate else RunChat
    val words = s"${Model.flag}=$model" :: (prompt.map(text => s"${Prompt.flag}=$text").toList ::: rest)
    Invocation(command, Args.parseFor(command, words, invokedAs))

  private lazy val Sampling = Seq(Temp, TopK, TopP, MinP, Seed)
  private lazy val DraftSizing = Seq(DraftLength, DraftMinConfidence)
  private lazy val Media = Seq(Image, Audio, Video)
  private lazy val NonSpeculating = Media ++ Seq(Speak, ReadOut, Logprobs, Json)

  def plainGeneration(opts: Args): Boolean = !NonSpeculating.exists(opts.flag)

  /** These conflicts can be found from the command line, before any file or device is opened. */
  def checkCombinations(command: String, opts: Args): Unit =
    def reject(options: Seq[CliOption], why: String): Unit =
      options.find(opts.flag).foreach(option => throw UsageError(s"${option.flag} $why"))

    if opts.flag(ReasoningEffort) then opts.reasoningEffort: Unit
    if opts.flag(Raw) then reject(Seq(System, Think, ReasoningEffort) ++ Media, "requires a chat prompt, but --raw bypasses the chat template and media.")
    if command == "lens" then
      if opts.flag(Html) && opts.flag(Json) then throw UsageError("--html cannot be combined with --json; choose one output format.")
      val live = !opts.flag(Prompt) && !opts.flag(From) && !opts.flag(Compare)
      if live then reject(Seq(Html, Json, Steer, Positions, Beside, English), "needs --prompt. Without one the questions come from a page in the browser.")
      else reject(Seq(Port), "is for the page that takes the questions. It does not apply with --prompt, --from or --compare.")
      if opts.flag(Gloss) && !opts.flag(Html) && !live then throw UsageError("--gloss requires --html FILE.")
      if opts.flag(English) && !opts.flag(Html) then throw UsageError("--english requires --html FILE.")
      if opts.flag(Beside) then
        if !opts.flag(Html) then throw UsageError("--beside requires --html FILE.")
        reject(Seq(Steer, Compare), "does not apply with --beside, which draws two questions as they are.")
      if opts.flag(Compare) then
        reject(Seq(MaskPunctuation, Lens, Top, Watch, Gloss, English, MaxTokens), "does not apply with --compare, which compares the first ten unmasked tokens of the logit lens.")
        if opts.required(Compare) == "exact" then reject(Seq(Exact), "already selects exact arithmetic. Leave it out with --compare exact.")
      if !opts.flag(Html) && !opts.flag(Json) && !live then reject(Seq(MaxTokens), "writes a reply for the page or the JSON of a reading. Add --html FILE or --json.")
      if opts.flag(Steer) then reject(Seq(MaxTokens), "does not apply with --steer, which changes one prediction and writes no reply.")
      if opts.flag(Positions) then reject(Seq(MaxTokens), "does not apply with --positions, which names positions of the prompt.")
      if opts.flag(From) then
        if !opts.flag(Html) then throw UsageError("--from requires --html FILE.")
        reject(CliOption.values.toSeq.filterNot(Set(From, Gloss, Html)), "does not apply with --from, which draws a saved reading and loads no model.")
      else if opts.flag(Steer) && !opts.flag(Lens) then throw UsageError(LensSteering.RequiresLens)
    if command == "generate" then
      val modes = Seq(Logprobs, ReadOut, VideoParts, Speak).filter(opts.flag)
      if modes.size > 1 then throw UsageError(s"${modes.head.flag} cannot be combined with ${modes(1).flag}; choose one generation mode.")
      if DraftChoice.of(opts).model.nonEmpty then reject(Media ++ Seq(Speak, ReadOut, Logprobs), "cannot be combined with a draft model.")
      if !opts.flag(ReadOut) then reject(Seq(Voice, Language), "requires --read-out, which takes the voice and language of the reading.")
      if opts.flag(ReadOut) then
        reject(Seq(System, Think, ReasoningEffort, Raw, MaxTokens) ++ Media ++ DraftSizing, "does not apply with --read-out, which builds its own speech prompt and uses a fixed step limit.")
        opts.get(Voice).filterNot(voice => voice.equalsIgnoreCase("female") || voice.equalsIgnoreCase("male"))
          .foreach(voice => throw UsageError(s"--voice must be female or male, and '$voice' was given"))
      if opts.flag(VideoParts) then
        if !opts.flag(Video) then throw UsageError("--video-parts requires --video.")
        reject(Seq(System, Think, ReasoningEffort, Raw, MaxTokens, Image, Audio) ++ Sampling, "does not apply with --video-parts, which makes its own prompts and uses fixed sampling and token limits.")
      if !opts.flag(Logprobs) then reject(Seq(Top), "requires --logprobs when generating.")
      if opts.flag(Logprobs) then
        if DraftChoice.of(opts).insists then throw UsageError("with --logprobs, omit --draft or set it to off.")
        reject(Seq(MaxTokens) ++ Sampling ++ DraftSizing, "does not apply with --logprobs, which scores the first tokens without generating.")
      if opts.flag(Speak) then reject(DraftSizing, "does not apply with --speak, which generates without a speculative decoder.")
    if opts.text(Backend).contains(Device.Cpu.id) then
      val referenceOnCard = command == "lens" && opts.text(Compare).contains("exact")
      reject(if referenceOnCard then Seq(Exact) else Seq(Gpu, Exact), "requires --backend cuda.")
    if DraftSizing.exists(opts.flag) then
      val explicit = DraftChoice.of(opts).insists
      val allowsAutomatic = command == "chat" || command == "serve" || (command == "generate" && plainGeneration(opts))
      // Assume an eligible layout here. Whether the model has a usable decoder is known at load.
      val automatic = !explicit && allowsAutomatic &&
        Speculation.choosesPaired(EngineArgs(opts, defaultParallel = EngineArgs.DefaultParallel, speculating = true), sharing = false)
      if !explicit && !automatic then reject(DraftSizing, "requires an active draft model. Use --draft on|MODEL|FILE.")
