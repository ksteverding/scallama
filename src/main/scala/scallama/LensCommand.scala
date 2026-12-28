package scallama

import scallama.model.{LensAsk, LensCell, LensLayers, LensPositions, LensReading, LensToken}
import scallama.tokenizer.{Message, Role, Tokenizer}

/** `scallama lens`: the logit lens over one prompt, as a table to read or as JSON. */
object LensCommand:
  /** What the command's options ask for, as far as that can be known without the model. The
    * bounds on layers and positions need the model's size and the prompt's length; they are
    * checked by [[scallama.model.Lens.taps]].
    */
  def ask(opts: Args): LensAsk =
    val layers = opts.get(CliOption.Layers).filterNot(_ == "all").map { spec =>
      spec.split("-", -1).toList.map(_.toIntOption) match
        case List(Some(only)) if only >= 0                                => LensLayers(only, only)
        case List(Some(first), Some(last)) if first >= 0 && first <= last => LensLayers(first, last)
        case _                             => throw UsageError(s"--layers: '$spec' is not all, a layer or a range such as 10-20")
    }
    val positions = opts.get(CliOption.Positions).getOrElse("last") match
      case "last" => LensPositions.Last
      case "all"  => LensPositions.All
      case other  =>
        LensPositions.At(other.toIntOption.filter(_ >= 0).getOrElse(throw UsageError(s"--positions: '$other' is not last, all or a position at or after 0")))
    LensAsk(layers, positions, opts.int(CliOption.Top, LensAsk().top, least = 1))

  /** The prompt as `generate` makes it: in the chat template, or as it is with `--raw`. */
  def prompt(opts: Args): Prompt =
    if opts.flag(CliOption.Raw) then Prompt.Raw(opts.required(CliOption.Prompt))
    else
      val system = opts.text(CliOption.System).map(text => Message(Role.System, Message.plain(text))).toSeq
      Prompt.Chat(system :+ Message(Role.User, Message.plain(opts.required(CliOption.Prompt))), thinking = opts.flag(CliOption.Think), reasoningEffort = opts.reasoningEffort)

  /** The same prompt, with the model template's default reasoning effort where the options name none. */
  def withDefaultEffort(prompt: Prompt, engine: Engine): Prompt = prompt match
    case chat: Prompt.Chat => chat.copy(reasoningEffort = chat.reasoningEffort.orElse(engine.template.flatMap(_.defaultEffort)))
    case other             => other

  /** Builds the prompt and the ask from the command-line options, then runs the four-argument `run`. */
  def run(engine: Engine, opts: Args): Unit =
    run(engine, withDefaultEffort(prompt(opts), engine), ask(opts), opts.flag(CliOption.Json))

  /** The reading of a prompt and ask that the caller has already made, as a table or as JSON. */
  def run(engine: Engine, prompt: Prompt, ask: LensAsk, asJson: Boolean): Unit =
    val started = System.nanoTime()
    val reading = engine.lens(prompt, ask).fold(rejection => throw UsageError(rejection.message), identity)
    val millis  = (System.nanoTime() - started) / 1e6
    println(if asJson then ujson.write(json(engine.modelName, engine.tokenizer, reading), indent = 2) else table(engine.tokenizer, reading))
    val layers = reading.cells.map(_.layer).distinct.length
    Console.err.println(f"[${engine.backendName}] lens: ${reading.prompt.length} tokens, $layers layers x ${reading.cells.length / layers.max(1)} positions in $millis%.0f ms")

  /** A token's text with whitespace and control characters made visible: a space as `·`, a
    * line break as `\n`, a tab as `\t`, and any other control character by its code.
    */
  def printable(text: String): String = text.flatMap {
    case ' '                               => "·"
    case '\n'                              => "\\n"
    case '\t'                              => "\\t"
    case '\r'                              => "\\r"
    case c if Character.isISOControl(c) || Character.getType(c) == Character.FORMAT => f"\\u${c.toInt}%04x"
    case c                                 => c.toString
  }

  /** A table with one block for each position. Each layer gets a line with its likeliest
    * tokens and their probabilities; at the last position a final line shows what the model
    * itself puts out after the prompt.
    */
  def table(tokenizer: Tokenizer, reading: LensReading): String =
    def text(id: Int) = printable(tokenizer.decode(Seq(id)))
    val shown         = (reading.cells.flatMap(_.top) ++ reading.output).map(t => text(t.id).length).maxOption.getOrElse(1).min(16)
    def cell(t: LensToken) =
      val word = text(t.id)
      val cut  = if word.length > shown then word.take(shown - 1) + "…" else word
      f"${cut.padTo(shown, ' ')} ${100 * t.probability}%5.1f%%"
    def line(label: String, top: Seq[LensToken]) = f"$label%6s  " + top.map(cell).mkString("   ")
    val last = reading.prompt.length - 1
    val byPosition = reading.cells.groupBy(_.position).toSeq.sortBy(_(0)).map { (position, cells) =>
      val header = s"position $position of 0-$last, after '${text(reading.prompt(position))}'"
      val lines  = cells.sortBy(_.layer).map(c => line(c.layer.toString, c.top))
      val output = Option.when(position == last)(line("output", reading.output))
      (Seq(header, f"${"layer"}%6s  probabilities of the next token") ++ lines ++ output).mkString("\n")
    }
    byPosition.mkString("\n\n")

  /** A JSON value holding the likeliest tokens with their id, text, probability and logit,
    * grouped by layer and then by position. It also holds the prompt's tokens and what the
    * model itself puts out after the prompt.
    */
  def json(model: String, tokenizer: Tokenizer, reading: LensReading): ujson.Value =
    def token(id: Int)              = ujson.Obj("id" -> id, "text" -> tokenizer.decode(Seq(id)))
    def tokens(top: Seq[LensToken]) = top.map(t => ujson.Obj("id" -> t.id, "text" -> tokenizer.decode(Seq(t.id)), "probability" -> t.probability, "logit" -> t.logit.toDouble))
    def at(cells: Seq[LensCell])    = cells.sortBy(_.position).map(c => ujson.Obj("position" -> c.position, "top" -> tokens(c.top)))
    ujson.Obj(
      "model"  -> model,
      "prompt" -> reading.prompt.map(token),
      "layers" -> reading.cells.groupBy(_.layer).toSeq.sortBy(_(0)).map((layer, cells) => ujson.Obj("layer" -> layer, "positions" -> at(cells))),
      "output" -> ujson.Obj("position" -> (reading.prompt.length - 1), "top" -> tokens(reading.output)),
    )
