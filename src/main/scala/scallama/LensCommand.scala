package scallama

import scallama.model.{JacobianLens, LensAsk, LensCell, LensLayers, LensPositions, LensReading, LensSteerSpec, LensSteering, LensToken, LensWatch}
import scallama.server.LogProbsJson
import scallama.tokenizer.{Message, Role, Tokenizer}
import java.io.IOException
import java.nio.{ByteBuffer, CharBuffer}
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{AccessDeniedException, Files, NoSuchFileException, Path}
import scala.annotation.{tailrec, unroll}
import scala.util.{Try, Using}

/** `scallama lens`: the logit lens, or the Jacobian lens in the file of `--lens`, over one prompt, as a
  * table to read, as JSON or as a page for a browser.
  */
object LensCommand:
  /** The longest reply that the model writes for a page. With a prompt of everyday length it fits the page
    * with room to spare. It is chosen, not measured.
    */
  val ReplyTokens = 64

  /** What the command's options ask for, as far as that can be known without the model. The
    * bounds on layers and positions need the model's size and the prompt's length; they are
    * checked by [[scallama.model.Lens.taps]].
    */
  def ask(opts: Args): LensAsk =
    val page = opts.flag(CliOption.Html)
    val layers = opts.get(CliOption.Layers).filterNot(_ == "all").map { spec =>
      LensLayers.parse(spec).getOrElse(throw UsageError(s"--layers: '$spec' is not all, a layer, a range such as 10-20 or every:4"))
    }
    val steer = opts.get(CliOption.Steer).map(spec => LensSteerSpec.parse(spec).fold(reason => throw UsageError(s"--steer: $reason"), identity))
    val alone = steer.exists(_.strength != 0f) || opts.flag(CliOption.Compare)
    val reply = opts.int(CliOption.MaxTokens, if page && !alone then ReplyTokens else 0, least = 0)
    val usual =
      if reply > 0 then LensPositions.Conversation(LensPicture.MostPositions, reply)
      else if page then LensPositions.Latest(LensPicture.MostPositions)
      else LensPositions.Last
    val positions = opts.get(CliOption.Positions).fold(usual) { spec =>
      LensPositions.parse(spec).getOrElse(throw UsageError(s"--positions: '$spec' is not last, last:200, all or a position at or after 0"))
    }
    val watch = opts.get(CliOption.Watch).fold(Seq.empty[String])(spec => LensWatch.parseList(spec).fold(reason => throw UsageError(s"--watch: $reason"), identity))
    LensAsk(layers, positions, opts.int(CliOption.Top, if page then LensPicture.Searched else LensAsk().top, least = 1), opts.flag(CliOption.MaskPunctuation), steer = steer.filterNot(_.strength == 0f), watch = watch)

  /** The English meanings handed in with `--gloss`: a JSON object that maps each word to its meaning. */
  private[scallama] def gloss(opts: Args): Map[String, String] =
    opts.get(CliOption.Gloss).fold(Map.empty[String, String]) { path =>
      val file = Path.of(path)
      val bytes =
        try Files.readAllBytes(file)
        catch
          case _: NoSuchFileException   => throw UsageError(s"--gloss: ${Messages.missingFile(path)}")
          case _: AccessDeniedException => throw UsageError(s"--gloss: ${Messages.notPermitted(path)}")
          case error: IOException       => throw UsageError(s"--gloss: $path: ${Messages.text(error)}")
      val expected = s"""--gloss: $path must be a JSON object that maps each word to its meaning in English, for example {"抗议": "protest"}"""
      Try(ujson.read(new String(bytes, UTF_8)).obj.map((word, meaning) => word.strip -> meaning.str).toMap).getOrElse(throw UsageError(expected))
    }

  /** Runs `work` with what the options ask for. The file of a Jacobian lens is open meanwhile. A
    * caller that asks before it loads the model is told of a wrong file at once.
    */
  def asking[A](opts: Args)(work: LensAsk => A): A =
    val plain = ask(opts)
    opts.get(CliOption.Lens) match
      case None if plain.steer.isDefined => throw UsageError(LensSteering.RequiresLens)
      case None                          => work(plain)
      case Some(path) =>
        val lens = JacobianLens.open(Path.of(path)).fold(reason => throw UsageError(s"--lens: $reason"), identity)
        Using.resource(lens)(lens => work(plain.copy(matrices = Some(lens))))

  /** Whether the questions come from the page, because the options have none. */
  private[scallama] def live(opts: Args): Boolean = !opts.flag(CliOption.Prompt)

  /** The ask of a page that takes the questions. The options say what they say for `--html`. */
  private[scallama] def asPage(opts: Args, ask: LensAsk): LensAsk =
    replying(ask, opts.int(CliOption.MaxTokens, ReplyTokens, least = 0)).copy(top = opts.int(CliOption.Top, LensPicture.Searched, least = 1))

  /** The same ask with a reply of at most `tokens` tokens, and the most tokens of the reply of an ask. */
  private[scallama] def replying(ask: LensAsk, tokens: Int): LensAsk =
    val most = LensPicture.MostPositions
    ask.copy(positions = if tokens > 0 then LensPositions.Conversation(most, tokens) else LensPositions.Latest(most))
  private[scallama] def replyTokens(ask: LensAsk): Int = ask.positions match
    case LensPositions.Conversation(_, reply) => reply
    case _                                    => 0

  /** The prompt as `generate` makes it: in the chat template, or as it is with `--raw`. */
  def prompt(opts: Args): Prompt = prompt(opts, opts.required(CliOption.Prompt))

  private[scallama] def prompt(opts: Args, text: String): Prompt =
    if opts.flag(CliOption.Raw) then Prompt.Raw(text)
    else
      val system = opts.text(CliOption.System).map(text => Message(Role.System, Message.plain(text))).toSeq
      Prompt.Chat(system :+ Message(Role.User, Message.plain(text)), thinking = opts.flag(CliOption.Think), reasoningEffort = opts.reasoningEffort)

  /** What a person wrote in `prompt`, without what the chat template puts around it. */
  private[scallama] def asked(prompt: Prompt): Option[String] = prompt match
    case Prompt.Raw(text)  => Some(text)
    case chat: Prompt.Chat => chat.messages.findLast(_.role == Role.User).map(_.content)

  /** The same prompt, with the model template's default reasoning effort where the options name none. */
  def withDefaultEffort(prompt: Prompt, engine: Engine): Prompt = prompt match
    case chat: Prompt.Chat => chat.copy(reasoningEffort = chat.reasoningEffort.orElse(engine.template.flatMap(_.defaultEffort)))
    case other             => other

  /** Builds the prompt and the ask from the command-line options, then runs the lens. */
  def run(engine: Engine, opts: Args): Unit =
    asking(opts)(run(engine, withDefaultEffort(prompt(opts), engine), _, opts.flag(CliOption.Json), opts.get(CliOption.Html).map(Path.of(_)), gloss(opts), besides(opts, engine), opts.flag(CliOption.English)))

  /** The second question, where the page is to have two. */
  private[scallama] def besides(opts: Args, engine: Engine): Option[Prompt] =
    opts.get(CliOption.Beside).map(text => withDefaultEffort(prompt(opts, text), engine))

  /** The reading of a prompt and ask that the caller has already made: as a table, as JSON, or as a
    * page for a browser in the file `html`. The page can have the question `beside` next to it.
    * With `english` the model itself writes English beside what is in other letters.
    */
  def run(engine: Engine, prompt: Prompt, ask: LensAsk, asJson: Boolean, @unroll html: Option[Path] = None,
      @unroll gloss: Map[String, String] = Map.empty, @unroll beside: Option[Prompt] = None, @unroll english: Boolean = false): Unit =
    val started = System.nanoTime()
    val fitting = if html.isDefined then ask.copy(top = ask.top.min(engine.config.vocabSize)) else ask
    val reading = engine.lens(prompt, fitting).fold(rejection => throw UsageError(rejection.message), identity)
    ask.matrices.flatMap(_.warning(engine.config)).foreach(why => Console.err.println(s"warning: $why"))
    val control = ask.steer.filterNot(_.strength == 0f).map { spec =>
      val last = engine.config.layers - 1
      val baseline = LensAsk(Some(LensLayers(last, last)), top = 1, maskPunctuation = ask.maskPunctuation)
      val before = engine.lens(prompt, baseline).fold(r => throw UsageError(r.message), identity)
      steering(engine.tokenizer, spec, before, reading)
    }
    val millis  = (System.nanoTime() - started) / 1e6
    val layers = reading.cells.map(_.layer).distinct.length
    val lens   = nameOf(ask) + (if control.isDefined then ", steered (experimental)" else "")
    val notice = control.map(_("warning").str)
    html match
      case Some(file) =>
        def inEnglish(drawn: LensPicture): LensPicture =
          Console.err.println(s"The model writes the English of up to ${LensEnglish.words(drawn).length} words. Without a card this takes longer than the reading.")
          LensEnglish.added(engine, drawn).fold(rejection => throw UsageError(s"--english: ${rejection.message}"), identity)
        def page(prompt: Prompt, reading: LensReading) =
          val drawn = LensPicture.of(engine.modelName, lens, engine.tokenizer, reading).copy(gloss = gloss, steering = control, asked = asked(prompt))
          LensPicture.page(if english then inEnglish(drawn) else drawn)
        val first = page(prompt, reading)
        Files.writeString(file, beside.fold(first) { second =>
          LensPicture.beside(first, page(second, engine.lens(second, fitting).fold(rejection => throw UsageError(s"--beside: ${rejection.message}"), identity)))
        }): Unit
      case None =>
        if asJson then
          val data = json(engine.modelName, engine.tokenizer, reading, lens)
          control.foreach(c => data("steering") = c)
          asked(prompt).foreach(text => data("asked") = text)
          println(ujson.write(data, indent = 2))
        else
          val watchSection = reading.watch.fold("")("\n\n" + LensWatch.table(_, id => engine.tokenizer.decode(Seq(id))))
          println(control.fold("")(c => steeringTable(c) + "\n\n") + table(engine.tokenizer, reading) + watchSection)
    if asJson || html.isDefined then notice.foreach(Console.err.println)
    val reply = reading.answer.fold("")(tokens => s" and ${tokens.length} of the reply")
    (reading.answer, ask.positions) match
      case (Some(tokens), LensPositions.Conversation(_, most)) if tokens.length == most =>
        Console.err.println(s"The reply stops at $most tokens. --max-tokens N reads more or fewer.")
      case _ => ()
    Console.err.println(f"[${engine.backendName}] $lens: ${reading.prompt.length} tokens$reply, $layers layers x ${reading.cells.length / layers.max(1)} positions in $millis%.0f ms" +
      html.fold("")(file => s" -> $file"))

  /** The name of the lens that an ask reads with. */
  private[scallama] def nameOf(ask: LensAsk): String =
    val kind = ask.matrices.fold("logit lens")(lens => "Jacobian lens" + lens.madeFor.fold("")(model => s" made for $model"))
    if ask.maskPunctuation then s"$kind, punctuation hidden" else kind

  /** Compare the two output distributions at the same prompt. Decode the join as a whole
    * so a space, or its absence, is visible in context.
    */
  private def steering(tokenizer: Tokenizer, spec: LensSteerSpec, before: LensReading, after: LensReading): ujson.Obj =
    def prediction(reading: LensReading) = reading.output.headOption.fold(ujson.Obj("joined" -> tokenizer.decode(reading.prompt))) { t =>
      ujson.Obj("token" -> visible(tokenizer.bytes(t.id)), "probability" -> t.probability,
        "joined" -> tokenizer.decode(reading.prompt :+ t.id))
    }
    val percent = (BigDecimal(spec.strength.toString).abs * 100).bigDecimal.stripTrailingZeros.toPlainString
    ujson.Obj("strength" -> spec.strength.toDouble, "warning" -> s"Warning. Each push is $percent% of the state norm. ${LensSteering.ExperimentalNotice}",
      "without" -> prediction(before), "with" -> prediction(after))

  private def steeringTable(control: ujson.Obj): String =
    def column(label: String, key: String) =
      val result = control(key)
      val top = result.obj.get("token").fold("no visible piece")(t => f"${t.str} ${100 * result("probability").num}%.1f%%")
      Seq(label, top, ujson.write(result("joined")))
    val left = column("Without the push", "without")
    val right = column("With the push", "with")
    val width = left.map(_.length).max
    (control("warning").str +: left.zip(right).map((a, b) => a.padTo(width, ' ') + "   |   " + b)).mkString("\n")

  /** Draws the page of `--html` from the reading in `json`, the file of `--from`. It takes no model. */
  private[scallama] def redraw(json: ujson.Value, opts: Args): Unit =
    val picture = LensPicture.saved(json).getOrElse(throw UsageError(
      s"--from: ${opts.required(CliOption.From)} has no reading of a lens in it. It takes what 'scallama lens --json' printed, or the server's whole answer to a request with \"lens\"."))
    val file = opts.required(CliOption.Html)
    Files.writeString(Path.of(file), LensPicture.page(picture.copy(gloss = gloss(opts)))): Unit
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
    val guide = "Read down. Each row predicts the next piece. The mark · stands for a space. " +
      (if reading.cells.exists(_.position == last) then "The output row gives the model’s final prediction. " else "") +
      "No answer has been written."
    val byPosition = reading.cells.groupBy(_.position).toSeq.sortBy(_(0)).map { (position, cells) =>
      val header = s"position $position of 0-$last, after '${text(reading.prompt(position))}'"
      val lines  = cells.sortBy(_.layer).map(c => line(c.layer.toString, c.top))
      val output = Option.when(position == last)(line("output", reading.output))
      (Seq(header, f"${"layer"}%6s  next pieces and their probabilities") ++ lines ++ output).mkString("\n")
    }
    guide + "\n" + byPosition.mkString("\n\n")

  /** A JSON value holding the likeliest tokens with their id, text, bytes, probability and logit,
    * grouped by layer and then by position. It also holds the kind of lens, the prompt's tokens and
    * what the model itself puts out after the prompt. Where the model wrote a reply, its tokens are
    * there too. The state at a position chose the token at the next one.
    */
  def json(model: String, tokenizer: Tokenizer, reading: LensReading, @unroll lens: String = "logit lens"): ujson.Value =
    def token(id: Int) =
      val entry = ujson.Obj("id" -> id, "text" -> tokenizer.decode(Seq(id)), "bytes" -> LogProbsJson.bytes(tokenizer.bytes(id)))
      if tokenizer.isSpecial(id) then entry("special") = true
      entry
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
    val result = ujson.Obj(
      "model"  -> model,
      "lens"   -> lens,
      "prompt" -> reading.prompt.map(token),
      "layers" -> reading.cells.groupBy(_.layer).toSeq.sortBy(_(0)).map((layer, cells) => ujson.Obj("layer" -> layer, "positions" -> at(cells))),
      "output" -> ujson.Obj("position" -> (reading.prompt.length + reading.answer.fold(0)(_.length - 1).max(0) - 1), "top" -> tokens(reading.output)),
    )
    reading.answer.foreach(reply => result("reply") = reply.map(token))
    if reading.masked then result("mask_punctuation") = true
    reading.watch.foreach(w => result("watch") = LensWatch.json(tokenizer.bytes, w))
    result
