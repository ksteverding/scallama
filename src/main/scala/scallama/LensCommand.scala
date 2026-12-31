package scallama

import scallama.model.{JacobianLens, LensAsk, LensCell, LensLayers, LensPositions, LensReading, LensToken}
import scallama.server.LogProbsJson
import scallama.tokenizer.{Message, Role, Tokenizer}
import java.nio.{ByteBuffer, CharBuffer}
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import scala.annotation.{tailrec, unroll}
import scala.util.Using

/** `scallama lens`: the logit lens, or the Jacobian lens in the file of `--lens`, over one prompt, as a
  * table to read, as JSON or as a page for a browser.
  */
object LensCommand:
  /** What the command's options ask for, as far as that can be known without the model. The
    * bounds on layers and positions need the model's size and the prompt's length; they are
    * checked by [[scallama.model.Lens.taps]].
    */
  def ask(opts: Args): LensAsk =
    val page = opts.flag(CliOption.Html)
    val layers = opts.get(CliOption.Layers).filterNot(_ == "all").map { spec =>
      LensLayers.parse(spec).getOrElse(throw UsageError(s"--layers: '$spec' is not all, a layer, a range such as 10-20 or every:4"))
    }
    val positions = opts.get(CliOption.Positions).fold(if page then LensPositions.Latest(LensPicture.MostPositions) else LensPositions.Last) { spec =>
      LensPositions.parse(spec).getOrElse(throw UsageError(s"--positions: '$spec' is not last, last:200, all or a position at or after 0"))
    }
    LensAsk(layers, positions, opts.int(CliOption.Top, if page then LensPicture.Listed else LensAsk().top, least = 1), opts.flag(CliOption.MaskPunctuation))

  /** Runs `work` with what the options ask for. The file of a Jacobian lens is open meanwhile. A
    * caller that asks before it loads the model is told of a wrong file at once.
    */
  def asking[A](opts: Args)(work: LensAsk => A): A =
    val plain = ask(opts)
    opts.get(CliOption.Lens).fold(work(plain)) { path =>
      val lens = JacobianLens.open(Path.of(path)).fold(reason => throw UsageError(s"--lens: $reason"), identity)
      Using.resource(lens)(lens => work(plain.copy(matrices = Some(lens))))
    }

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

  /** Builds the prompt and the ask from the command-line options, then runs the lens. */
  def run(engine: Engine, opts: Args): Unit =
    asking(opts)(run(engine, withDefaultEffort(prompt(opts), engine), _, opts.flag(CliOption.Json), opts.get(CliOption.Html).map(Path.of(_))))

  /** The reading of a prompt and ask that the caller has already made: as a table, as JSON, or as a
    * page for a browser in the file `html`.
    */
  def run(engine: Engine, prompt: Prompt, ask: LensAsk, asJson: Boolean, @unroll html: Option[Path] = None): Unit =
    val started = System.nanoTime()
    val reading = engine.lens(prompt, ask).fold(rejection => throw UsageError(rejection.message), identity)
    val millis  = (System.nanoTime() - started) / 1e6
    val layers = reading.cells.map(_.layer).distinct.length
    val kind   = ask.matrices.fold("logit lens")(lens => "Jacobian lens" + lens.madeFor.fold("")(model => s" made for $model"))
    val lens   = if ask.maskPunctuation then s"$kind, punctuation hidden" else kind
    html match
      case Some(file) => Files.writeString(file, LensPicture.page(LensPicture.of(engine.modelName, lens, engine.tokenizer, reading))): Unit
      case None       => println(if asJson then ujson.write(json(engine.modelName, engine.tokenizer, reading, lens), indent = 2) else table(engine.tokenizer, reading))
    Console.err.println(f"[${engine.backendName}] $lens: ${reading.prompt.length} tokens, $layers layers x ${reading.cells.length / layers.max(1)} positions in $millis%.0f ms" +
      html.fold("")(file => s" -> $file"))

  /** Draws the page of `--html` from the reading in `json`, the file of `--from`. It takes no model. */
  private[scallama] def redraw(json: ujson.Value, opts: Args): Unit =
    val picture = LensPicture.saved(json).getOrElse(throw UsageError(
      s"--from: ${opts.required(CliOption.From)} has no reading of a lens in it. It takes what 'scallama lens --json' printed, or the server's whole answer to a request with \"lens\"."))
    val file = opts.required(CliOption.Html)
    Files.writeString(Path.of(file), LensPicture.page(picture)): Unit
    Console.err.println(s"${picture.model}, ${picture.lens} -> $file")

  /** Whether a token's text has a letter, a digit or an emoji in it. A part of a character, which
    * decodes to U+FFFD, counts as one: many letters of Chinese and Japanese take several tokens.
    */
  private[scallama] def isWordLike(text: String): Boolean = text.codePoints().anyMatch { c =>
    // Digits, "#", "*" and signs such as © have the emoji property, too.
    Character.isLetterOrDigit(c) || c == '\uFFFD' || (c > 0xff && Character.isEmoji(c))
  }

  /** The tokens left when punctuation is masked: neither special ones nor those without a word in them. */
  private[scallama] def wordFilter(tokenizer: Tokenizer): Int => Boolean =
    id => !tokenizer.isSpecial(id) && isWordLike(tokenizer.decode(Seq(id)))

  /** A token's text with whitespace and control characters made visible: a space as `·`, a
    * line break as `\n`, a tab as `\t`, and any other space, control or format character by its code.
    */
  def printable(text: String): String = text.flatMap {
    case ' '                               => "·"
    case '\n'                              => "\\n"
    case '\t'                              => "\\t"
    case '\r'                              => "\\r"
    case c if Character.isISOControl(c) || Character.isSpaceChar(c) || Character.getType(c) == Character.FORMAT => f"\\u${c.toInt}%04x"
    case c                                 => c.toString
  }

  /** The bytes of a token as `printable` text. A byte that is only a part of a character shows as `\xNN`. */
  private[scallama] def visible(bytes: Array[Byte]): String =
    val decoder = UTF_8.newDecoder()
    val in      = ByteBuffer.wrap(bytes)
    val out     = CharBuffer.allocate(bytes.length)
    @tailrec def rest(before: String): String =
      val step = decoder.decode(in, out.clear(), true)
      val text = before + printable(out.flip().toString)
      if step.isMalformed then rest(text + (0 until step.length).map(_ => f"\\x${in.get()}%02x").mkString) else text
    rest("")

  /** A table with one block for each position. Each layer gets a line with its likeliest
    * tokens and their probabilities; at the last position a final line shows what the model
    * itself puts out after the prompt.
    */
  def table(tokenizer: Tokenizer, reading: LensReading): String =
    def text(id: Int) = visible(tokenizer.bytes(id))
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

  /** A JSON value holding the likeliest tokens with their id, text, bytes, probability and logit,
    * grouped by layer and then by position. It also holds the kind of lens, the prompt's tokens and
    * what the model itself puts out after the prompt.
    */
  def json(model: String, tokenizer: Tokenizer, reading: LensReading, @unroll lens: String = "logit lens"): ujson.Value =
    def token(id: Int) = ujson.Obj("id" -> id, "text" -> tokenizer.decode(Seq(id)), "bytes" -> LogProbsJson.bytes(tokenizer.bytes(id)))
    def tokens(top: Seq[LensToken]) = top.map { t =>
      val entry = token(t.id)
      entry("probability") = t.probability
      entry("logit") = t.logit.toDouble
      entry
    }
    def at(cells: Seq[LensCell]) = cells.sortBy(_.position).map { c =>
      val entry = ujson.Obj("position" -> c.position, "top" -> tokens(c.top))
      c.outputRank.foreach(rank => entry("output_rank") = rank)
      entry
    }
    ujson.Obj(
      "model"  -> model,
      "lens"   -> lens,
      "prompt" -> reading.prompt.map(token),
      "layers" -> reading.cells.groupBy(_.layer).toSeq.sortBy(_(0)).map((layer, cells) => ujson.Obj("layer" -> layer, "positions" -> at(cells))),
      "output" -> ujson.Obj("position" -> (reading.prompt.length - 1), "top" -> tokens(reading.output)),
    )
