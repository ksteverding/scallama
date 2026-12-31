package scallama.tokenizer

import scallama.{CompletionResult, FinishReason}
import scala.annotation.{tailrec, unroll}
import scala.collection.mutable
import java.util.regex.Pattern
import JsonToolStream.{Call, Header, ObjectBody}
import templates.Qwen3CoderXml

/** A channel delta or tool event from an assistant response. */
enum ResponseEvent:
  case Content(text: String)
  case Reasoning(text: String)
  case Commentary(text: String)
  case Calls(calls: Seq[ToolCall])
  case CallStart(name: String)
  case Arguments(text: String)
  case CallEnd(valid: Boolean)

/** The reader of a format whose messages are frames of their own. Only sampled control tokens
  * open and close them (Harmony, Muse Glimmer, Inkling 2).
  */
private[tokenizer] trait FramedStream:
  protected val fragments = TokenFragments()
  protected def ordinary(text: String): Seq[ResponseEvent]
  protected def special(id: Int, text: String): Seq[ResponseEvent]

  final def feed(chunk: SampledText): Seq[ResponseEvent] =
    val pieces = Vector.newBuilder[ResponseEvent]
    fragments.read(chunk)(text => { pieces ++= ordinary(text); () }, (id, text) => { pieces ++= special(id, text); () })
    pieces.result()

  /** The pieces that remain when the response ends, with the token that stopped it, if one did. */
  def finish(stop: Option[Int]): Seq[ResponseEvent]

/** Splits the text that a model generates into answer, reasoning and tool calls as it streams
  * in.
  *
  * Text that could still be the beginning of a marker is held back until that is decided. The
  * default reader delivers complete tool calls. A streaming reader can also deliver the
  * argument text as it arrives. Without `tools`, call markers are ordinary text.
  *
  * @param opening the prefix already supplied by the prompt, with its special-token IDs
  * @param controls the mapping from vocabulary IDs to Harmony controls for this model, or to
  *                 the call markers of another format that are tokens of the vocabulary. A call
  *                 then opens only where that token was sampled, and the same characters
  *                 written as ordinary text stay text
  */
final class ResponseReader(template: ChatTemplate, thinking: Boolean, tools: Seq[ujson.Value], opening: SampledText = SampledText(""), streamArguments: Boolean = false,
                           autoTools: Boolean = false, repeatCalls: Boolean = false, controls: Map[Int, String] = Map.empty, oneCall: Boolean = false,
                           @unroll jsonAnswer: Boolean = false):
  /** A fresh reader for a client that accepts incremental tool arguments. */
  def streaming: ResponseReader = ResponseReader(template, thinking, tools, opening, streamArguments = true, autoTools = autoTools, repeatCalls = repeatCalls, controls = controls, jsonAnswer = jsonAnswer)

  /** A constrained automatic choice has a native call prefix or an ordinary answer. Once Llama
    * starts ordinary text, the text can be delivered immediately.
    */
  def automatic: ResponseReader = constrained(multiple = false, json = false)

  /** A constrained response may continue a completed envelope with another native call. */
  def parallel: ResponseReader = constrained(multiple = true, json = false)

  private[scallama] def constrained(multiple: Boolean, json: Boolean): ResponseReader =
    ResponseReader(template, thinking, tools, opening, streamArguments = true, autoTools = true, repeatCalls = multiple,
      controls = controls, jsonAnswer = json)

  /** For Muse Glimmer and Inkling 2: drops what the model writes after its first call. */
  def single: ResponseReader = ResponseReader(template, thinking, tools, opening, controls = controls, oneCall = true)

  private enum Mode:
    case Answer, Thinking

    /** Inside a tool call, which the given markers enclose. */
    case Calling(markers: Markers[String])
    case Coder(call: Qwen3CoderXml.Cursor, following: Boolean)
    case Gemma(call: GemmaToolStream.Cursor)
    case Mistral(call: MistralToolStream.Cursor)
    case Lfm2Moe(call: Lfm2MoeToolStream.Cursor)
    case NextCall(markers: Markers[String])
    case CallHeader(format: Pattern, following: Boolean = false)
    case AutoLlama(format: Pattern)
    case Arguments(call: Call, body: ObjectBody)
    case Envelope(call: Call, argumentsEnd: Int, body: ObjectBody)
    case AfterCall(valid: Boolean)
    case BufferedLlama(following: Boolean)
    case TrailingText

  private val Markers(thinkOpen, thinkClose) = template.reasoningMarkers
  private val syntax                  = template.toolSyntax.filter(_ => tools.nonEmpty)
  private val depth = BoundedJson.depth
  private val callMarkers             = syntax.flatMap(_.markers)
  private val closeTag                = callMarkers.map(_.close)
  private val jsonFormat              = Option.when(streamArguments && syntax.nonEmpty)(template).flatMap(JsonToolStream.format)
  private val mistralFormat = template match
    case m: templates.Mistral => m.format
    case _                    => templates.Mistral.Format.Plain
  // In a list, parallel calls go inside the same pair of brackets.
  private val anotherOpener = repeatCalls && !mistralFormat.list
  private lazy val names = tools.flatMap(t => ChatTemplate.function(t).objOpt.flatMap(_.get("name")).flatMap(_.strOpt)).toSet
  /** Unmarked messages stay buffered unless their prefix identifies a native JSON call. */
  private val wholeMessage = syntax.exists(_.markers.isEmpty)
  // A closing reasoning marker can come without an opening one when a model reasons although
  // the prompt told it not to. The marker is removed from the answer.
  private val openers      = template.thoughtMarkers.toSeq.flatMap(m => Seq(m.open, m.close)) ++ callMarkers.map(_.open)

  private def answerMode: Mode = jsonFormat match
    case Some(format) if wholeMessage => if autoTools then Mode.AutoLlama(format) else Mode.CallHeader(format)
    case _ => Mode.Answer

  private def startCall(m: Markers[String], following: Boolean): Mode = template match
    case _: ChatTemplate.Gemma4Family =>
      Mode.Gemma(GemmaToolStream.begin(Option.when(autoTools)(names), streamArguments && autoTools, depth))
    case _: ChatTemplate.NemoChonk | _: templates.Mistral if template.toolSyntax.nonEmpty =>
      Mode.Mistral(MistralToolStream.begin(streamArguments, depth, names, mistralFormat, multiple = !autoTools || repeatCalls))
    case _: templates.Lfm2MoeTemplate =>
      Mode.Lfm2Moe(Lfm2MoeToolStream.begin(streamArguments, depth, m))
    case _ if syntax.contains(Qwen3CoderXml) || template == ChatTemplate.Granite4 =>
      val granite = template == ChatTemplate.Granite4
      Mode.Coder(Qwen3CoderXml.begin(tools, streamArguments && (!granite || autoTools), constrained = autoTools, granite = granite, depth = depth), following)
    case _ => jsonFormat.fold(Mode.Calling(m))(Mode.CallHeader(_, following))

  private def afterCall(valid: Boolean, strictEnd: Boolean = false): Mode =
    if (repeatCalls || strictEnd) && valid then callMarkers.fold(Mode.Answer)(Mode.NextCall(_)) else Mode.Answer
  private val framed: Option[FramedStream] = template match
    case h: templates.Harmony     => Some(HarmonyStream(h.functions, tools, controls))
    case _: templates.MuseGlimmer => Some(MuseGlimmerStream(tools, controls, oneCall))
    case _: templates.Inkling2    => Some(Inkling2Stream(tools, controls, oneCall))
    case _ => None
  private var mode = if template.startsInReasoning(thinking) then Mode.Thinking else answerMode
  private val held     = new StringBuilder
  /** The opening call markers that are tokens of the vocabulary; empty where none is known. */
  private val sampledOpeners = if framed.nonEmpty then Map.empty[Int, String] else controls.filter((_, text) => callMarkers.exists(_.open == text))
  /** Where each sampled opening marker in the held text begins, counted back from the end of the
    * held text. Reading removes text from the front only, so the count changes when text
    * arrives.
    */
  private val sampledFromEnd = mutable.ArrayBuffer.empty[Int]
  private[tokenizer] def bufferedOpeners: Int = sampledFromEnd.size
  private val whole    = new StringBuilder
  // NemoChonk keeps whitespace inside a thought or prose. Before a JSON value or a call, the
  // grammar allows whitespace that belongs to neither.
  private def trimLeading = template match
    case _: ChatTemplate.NemoChonk => jsonAnswer && mode == Mode.Answer
    case _                        => true
  private var skipping = trimLeading

  // In a stream, the opening itself may announce the call and supply the first argument byte.
  // These events are kept for the first read, including a finish with no generated text.
  if opening.text.nonEmpty then
    if streamArguments && framed.isEmpty then hold(opening) else feed(opening): Unit

  /** Feeds `text` as sampled text with no token IDs; Harmony and the other formats both accept it. */
  def feed(text: String): Seq[ResponseEvent] = feed(SampledText(text))

  def feed(chunk: SampledText): Seq[ResponseEvent] = framed match
    case Some(stream) => stream.feed(chunk)
    case None =>
      hold(chunk)
      drain(Vector.empty)

  def sink(consume: ResponseEvent => Unit): SampledText => Unit = chunk => feed(chunk).foreach(consume)

  /** Read a whole result on a fresh reader, including the IDs of all delivered and consumed controls. */
  def replay(result: CompletionResult): Seq[ResponseEvent] = feed(result.sampled) ++ finish(result)

  /** Appends to the held text and notes where a sampled opening marker begins. A token split
    * between chunks is noted with the chunk where it begins.
    */
  private def hold(chunk: SampledText): Unit =
    if sampledOpeners.nonEmpty then
      sampledFromEnd.mapInPlace(_ + chunk.text.length)
      for token <- chunk.specials if token.from >= 0 && sampledOpeners.get(token.id).exists(_.length == token.until - token.from) do
        sampledFromEnd += chunk.text.length - token.from
    held ++= chunk.text

  /** Where `marker` first begins in the held text, or -1. An opening marker that is a token of
    * the vocabulary counts only where it was sampled.
    */
  private def find(marker: String, from: Int = 0): Int =
    if !sampledOpeners.valuesIterator.contains(marker) then held.indexOf(marker, from)
    else
      sampledFromEnd.filterInPlace(_ <= held.length)
      sampledFromEnd.iterator.map(held.length - _).filter(at => at >= from && held.startsWith(marker, at)).minOption.getOrElse(-1)

  /** Reads the held text part by part, as long as a part ends inside it. */
  @tailrec private def drain(out: Vector[ResponseEvent]): Vector[ResponseEvent] =
    step() match
      case Step.Next(pieces) => drain(out ++ pieces)
      case Step.Wait(pieces) =>
        // Thoughts and quoted arguments consume openers without searching for them.
        if sampledFromEnd.nonEmpty then sampledFromEnd.filterInPlace(_ <= held.length)
        out ++ pieces

  /** What reading on from the start of the held text gives. */
  private enum Step:
    /** The current part ended; the next one begins. */
    case Next(pieces: Seq[ResponseEvent])

    /** The current part continues beyond the held text. */
    case Wait(pieces: Seq[ResponseEvent])

  private def step(): Step = mode match
    case Mode.Answer                        => readAnswer()
    case Mode.Thinking                      => readThought()
    case Mode.NextCall(markers)             => nextCall(markers)
    case Mode.Gemma(call)                   => readGemma(call)
    case Mode.Lfm2Moe(call)                 => readLfm2Moe(call)
    case Mode.Mistral(call)                 => readMistral(call)
    case Mode.Coder(call, following)        => readCoder(call, following)
    case Mode.Calling(Markers(open, close)) => wholeCall(open, close)
    case Mode.AutoLlama(format)             => llamaPrefix(format)
    case Mode.CallHeader(format, following) => callHeader(format, following)
    case Mode.Arguments(call, body)         => arguments(call, body)
    case Mode.Envelope(call, end, body)     => envelope(call, end, body)
    case Mode.AfterCall(valid) => callMarkers match
      case Some(markers) => closeCall(markers.close, valid)
      case None          => llamaSeparator(valid)
    case Mode.BufferedLlama(_) => Step.Wait(Nil)
    case Mode.TrailingText     => Step.Wait(Option.when(held.nonEmpty)(ResponseEvent.Content(take(held.length))).toSeq)

  private final case class Opening(at: Int, marker: String)

  private def readAnswer(): Step =
    openers.map(o => new Opening(find(o), o)).filter(_.at >= 0).minByOption(_.at) match
      case Some(found) =>
        val opener = found.marker
        val before = part(cut(found.at, opener))
        enter(
          if opener == thinkOpen then Mode.Thinking
          else callMarkers.filter(_.open == opener).fold(Mode.Answer)(startCall(_, following = false))
        )
        Step.Next(before)
      case None => Step.Wait(part(take(held.length - openers.map(partial).maxOption.getOrElse(0))))

  private def readThought(): Step =
    held.indexOf(thinkClose) match
      case -1 => Step.Wait(part(take(held.length - partial(thinkClose))))
      case at =>
        val thoughts = part(cut(at, thinkClose))
        enter(if whole.isEmpty then answerMode else Mode.Answer)
        Step.Next(thoughts)

  private def nextCall(markers: Markers[String]): Step =
    held.delete(0, held.segmentLength(c => " \t\r\n".contains(c), 0))
    if anotherOpener && find(markers.open) == 0 then
      held.delete(0, markers.open.length)
      enter(startCall(markers, following = true))
      Step.Next(Nil)
    else if held.isEmpty || anotherOpener && held.length < markers.open.length && markers.open.startsWith(held.result()) then Step.Wait(Nil)
    else
      enter(Mode.TrailingText)
      Step.Next(Seq(ResponseEvent.CallEnd(false)))

  private def readGemma(call: GemmaToolStream.Cursor): Step =
    val (next, pieces) = call.read(held)
    next match
      case Some(cursor) => waitFor(Mode.Gemma(cursor), pieces)
      case None         => completeCall(pieces)

  private def readLfm2Moe(call: Lfm2MoeToolStream.Cursor): Step =
    val (next, pieces) = call.read(held)
    next match
      case Some(cursor) => waitFor(Mode.Lfm2Moe(cursor), pieces)
      case None         => completeCall(pieces)

  private def waitFor(next: Mode, pieces: Seq[ResponseEvent]): Step =
    enter(next)
    Step.Wait(pieces)

  private def completeCall(pieces: Seq[ResponseEvent]): Step =
    enter(afterCall(!pieces.contains(ResponseEvent.CallEnd(false))))
    Step.Next(pieces)

  private def readMistral(call: MistralToolStream.Cursor): Step =
    // An opener quoted inside a buffered list can never start another call.
    if mistralFormat.list then sampledFromEnd.clear()
    val (next, pieces) = call.read(held, from => find(MistralToolStream.Opening, from))
    val valid = !pieces.contains(ResponseEvent.CallEnd(false))
    next match
      case Some(cursor) => waitFor(Mode.Mistral(cursor), pieces)
      case None =>
        // The list occupies the rest of the message, even when it was malformed.
        if mistralFormat.list && !valid then enter(Mode.TrailingText)
        else enter(afterCall(valid, strictEnd = autoTools || mistralFormat.list))
        Step.Next(pieces)

  private def readCoder(call: Qwen3CoderXml.Cursor, following: Boolean): Step =
    call.advance(held) match
      case None => Step.Wait(Nil)
      case Some((next, pieces)) =>
        enter(next.fold(afterCall(!pieces.contains(ResponseEvent.CallEnd(false))))(Mode.Coder(_, following)))
        Step.Next(pieces)

  private def wholeCall(open: String, close: String): Step =
    // A call is passed on whole, once its closing marker has arrived.
    val stop = if syntax.exists(_.jsonArguments) then JsonToolStream.closingTag(held, close) else held.indexOf(close)
    stop match
      case -1 => Step.Wait(Nil)
      case at =>
        val payload = cut(at, close)
        enter(Mode.Answer)
        Step.Next(calls(payload, open + payload + close))

  private def llamaPrefix(format: Pattern): Step =
    import JsonToolStream.LlamaPrefix
    JsonToolStream.llamaPrefix(held) match
      case LlamaPrefix.Pending => Step.Wait(Nil)
      case LlamaPrefix.Reasoning(open, until) =>
        held.delete(0, until)
        enter(if open then Mode.Thinking else Mode.AutoLlama(format))
        Step.Next(Nil)
      case prefix =>
        enter(if prefix == LlamaPrefix.Call then Mode.CallHeader(format) else Mode.TrailingText)
        Step.Next(Nil)

  private def callHeader(format: Pattern, following: Boolean): Step =
    JsonToolStream.readHeader(format, held) match
      case Header.Pending => Step.Wait(Nil)
      case Header.Other =>
        enter(
          if wholeMessage && (following || JsonToolStream.startsLlamaObject(held)) then Mode.BufferedLlama(following)
          else callMarkers.fold(Mode.Answer)(Mode.Calling(_))
        )
        Step.Next(Nil)
      case Header.Named(name, at) =>
        val call = Call(name, take(at + 1), llama = wholeMessage)
        enter(Mode.Arguments(call, ObjectBody()))
        Step.Next(Seq(ResponseEvent.CallStart(name), ResponseEvent.Arguments("{")))

  private def arguments(call: Call, body: ObjectBody): Step =
    val (used, next) = body.scan(held, closeTag)
    val text = take(used)
    call.append(text)
    val fragments = Option.when(text.nonEmpty)(ResponseEvent.Arguments(text)).toSeq
    if next.depth == 0 then
      enter(Mode.Envelope(call, call.length, ObjectBody()))
      Step.Next(fragments)
    else
      continueObject(Mode.Arguments(call, next), fragments)

  private def envelope(call: Call, argumentsEnd: Int, body: ObjectBody): Step =
    val (used, next) = body.scan(held, closeTag)
    call.append(take(used))
    if next.depth == 0 then
      enter(Mode.AfterCall(BoundedJson.atDepth(depth)(call.valid(argumentsEnd))))
      Step.Next(Nil)
    else
      continueObject(Mode.Envelope(call, argumentsEnd, next), Nil)

  private def closeCall(close: String, valid: Boolean): Step =
    held.indexOf(close) match
      case -1 => Step.Wait(Nil)
      case at =>
        val before = cut(at, close)
        val prose = Option.when(before.exists(c => !c.isWhitespace))(ResponseEvent.Content(before))
        val ok = valid && prose.isEmpty
        enter(afterCall(ok))
        Step.Next(Seq(ResponseEvent.CallEnd(ok)) ++ prose)

  /** Llama can separate consecutive call objects with a semicolon. */
  private def llamaSeparator(valid: Boolean): Step =
    held.indexWhere(!_.isWhitespace) match
      case -1 =>
        held.clear()
        Step.Wait(Nil)
      case at if held(at) == ';' =>
        held.delete(0, at + 1)
        // Only a header read with the Llama pattern can reach this separator.
        enter(Mode.CallHeader(jsonFormat.get, following = true))
        Step.Next(Seq(ResponseEvent.CallEnd(valid)))
      case at =>
        // The trained Llama envelope occupies the message. Trailing prose is still
        // delivered, but it invalidates the envelope as a whole.
        held.delete(0, at)
        enter(Mode.TrailingText)
        Step.Next(Seq(ResponseEvent.CallEnd(false)))

  private def continueObject(next: Mode, fragments: Seq[ResponseEvent]): Step =
    closeTag.filter(m => held.startsWith(m)) match
      case Some(tag) =>
        held.delete(0, tag.length)
        enter(Mode.Answer)
        Step.Next(fragments :+ ResponseEvent.CallEnd(false))
      case None =>
        mode = next
        Step.Wait(fragments)

  /** Begins a part of the given kind. */
  private def enter(next: Mode): Unit =
    mode = next
    skipping = trimLeading

  /** Removes the held text up to and including the marker at `at`; returns what was before it. */
  private def cut(at: Int, marker: String): String =
    val before = held.substring(0, at)
    held.delete(0, at + marker.length)
    before

  /** Flush this reader with the ending recorded by the engine, including a consumed call stop. */
  def finish(result: CompletionResult): Seq[ResponseEvent] =
    finish(result.finish, result.stoppedBy)

  def finish(reason: FinishReason = FinishReason.Stop, stoppedBy: Option[Int] = None): Seq[ResponseEvent] =
    framed.fold(finishOther())(_.finish(stoppedBy.filter(_ => reason == FinishReason.Stop)))

  /** Flush the delivered prefix when a stream is cancelled before a result is available. */
  def cancel(): Seq[ResponseEvent] = framed.fold(finishOther())(_.finish(None))

  private def finishOther(): Seq[ResponseEvent] =
    val pending = if streamArguments then drain(Vector.empty) else Nil
    val rest = held.result()
    held.clear()
    pending ++ unfinished(rest)

  private def unfinished(rest: String): Seq[ResponseEvent] = mode match
    case Mode.Gemma(call) => call.unfinished(rest)
    case Mode.Mistral(call) => call.unfinished(rest)
    case Mode.Coder(call, following) =>
      if following then Seq(ResponseEvent.CallEnd(false)) else call.unfinished(rest)
    case Mode.Lfm2Moe(call) => call.unfinished(rest)
    case Mode.NextCall(_) => Option.when(rest.nonEmpty)(ResponseEvent.CallEnd(false)).toSeq
    case Mode.Arguments(_, _) | Mode.Envelope(_, _, _) => Seq(ResponseEvent.CallEnd(false))
    case Mode.AfterCall(valid) =>
      val prose = closeTag.filterNot(_.startsWith(rest.stripLeading())).map(_ => ResponseEvent.Content(rest))
      Seq(ResponseEvent.CallEnd(valid && wholeMessage)) ++ prose
    case Mode.AutoLlama(_) => Option.when(rest.nonEmpty)(ResponseEvent.Content(rest)).toSeq
    case Mode.CallHeader(_, _) if autoTools => Seq(ResponseEvent.CallEnd(false))
    case Mode.CallHeader(_, true) => Option.when(rest.nonEmpty)(ResponseEvent.Content(rest)).toSeq :+ ResponseEvent.CallEnd(false)
    case Mode.BufferedLlama(following) =>
      BoundedJson.atDepth(depth)(JsonToolStream.bufferedLlama(rest)) match
        case found if found.nonEmpty => Seq(ResponseEvent.Calls(found))
        case _ => Seq(ResponseEvent.Content(rest.trim)) ++ Option.when(following)(ResponseEvent.CallEnd(false))
    case Mode.CallHeader(_, false) => callMarkers match
      case Some(markers) => Seq(ResponseEvent.Content(markers.open + rest), ResponseEvent.CallEnd(false))
      case None          => finishText(rest)
    case Mode.Calling(markers) =>
      Seq(ResponseEvent.Content(markers.open + rest)) ++ Option.when(streamArguments)(ResponseEvent.CallEnd(false))
    case _ => finishText(rest)

  private def finishText(rest: String): Seq[ResponseEvent] =
    if wholeMessage && !autoTools then
      whole ++= rest
      val message = whole.result().trim
      if message.isEmpty then Nil
      else if jsonFormat.nonEmpty then Seq(ResponseEvent.Content(message))
      else calls(message, message)
    else part(rest)

  private def calls(payload: String, otherwise: String): Seq[ResponseEvent] =
    val found = BoundedJson.atDepth(depth) {
      if jsonFormat.nonEmpty then JsonToolStream.decode(payload, llama = false).toSeq else syntax.toSeq.flatMap(_.parse(payload, tools))
    }
    if found.nonEmpty then Seq(ResponseEvent.Calls(found))
    else Seq(ResponseEvent.Content(otherwise)) ++ Option.when(jsonFormat.nonEmpty)(ResponseEvent.CallEnd(false))

  private def take(n: Int): String =
    val s = held.substring(0, n)
    held.delete(0, n)
    s

  /** Text of the current part, without the whitespace it starts with. */
  private def part(s: String): Seq[ResponseEvent] =
    val shown = if skipping then s.dropWhile(_.isWhitespace) else s
    if shown.isEmpty then Nil
    else
      skipping = false
      mode match
        case Mode.Thinking => Seq(ResponseEvent.Reasoning(shown))
        case _ if wholeMessage && !autoTools =>
          whole ++= shown
          Nil
        case _ => Seq(ResponseEvent.Content(shown))

  /** Length of the longest suffix of the held text that is a proper prefix of `marker`. */
  private def partial(marker: String): Int =
    (Math.min(marker.length - 1, held.length) to 1 by -1).find(n => marker.startsWith(held.substring(held.length - n))).getOrElse(0)
