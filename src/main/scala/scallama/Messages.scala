package scallama

import scallama.tokenizer.ChatFormat
import java.net.UnknownHostException

/** What `--at-context-end` asks for: whether a sequence continues beyond its context, and whether
  * it keeps in pages outside the card what it cannot hold, where the option says.
  */
final case class ContextEnd(beyondContext: Boolean, pagesOut: Option[Boolean])

/** What a user is told when a command fails: a plain sentence that says what to do. It never
  * shows a class name or a stack trace.
  */
object Messages:
  private val Required = "requirement failed"

  /** Whether `error` is a failed `require`, which means a condition of the call was not met. */
  def isRequire(error: Throwable): Boolean = error match
    case e: IllegalArgumentException => Option(e.getMessage).exists(_.startsWith(Required))
    case _                           => false

  /** The text of a failure. It is the message without the "requirement failed:" that `require`
    * puts before it, or a plain statement when there is no message.
    */
  def text(error: Throwable): String =
    val message = Option(error.getMessage).getOrElse("").trim
    val plain   = if message.startsWith(Required) then message.drop(Required.length).stripPrefix(":").trim else message
    if plain.nonEmpty then plain else "something failed that has no message of its own"

  private[scallama] def memoryShortage(error: Throwable): Boolean = backend.MemoryFault.shortage(error).isDefined

  /** What is said when the Java heap is full. `--backend cpu` meets this first, because it
    * keeps every weight as a 32-bit number in the heap. The next size to try is twice the one
    * that was too small.
    */
  def heapFull(maxBytes: Long): String =
    val gigabytes = Math.max(1L, Math.round(maxBytes / 1073741824.0))
    s"error: the Java heap is full (it is ${gigabytes}g). Start again with a larger one, for example SCALLAMA_HEAP=${gigabytes * 2}g, or with a smaller --context."

  /** What a user is told about `error`: a full Java heap (`heapFull`), or memory outside the
    * heap (native memory, threads), which a larger heap does not provide.
    */
  def outOfMemory(error: OutOfMemoryError, maxBytes: Long): String =
    val said = Option(error.getMessage).getOrElse("")
    if said.isEmpty || Seq("Java heap", "GC overhead", "array size").exists(said.contains) then heapFull(maxBytes)
    else s"error: the host has no memory for this outside the Java heap ($said). Close other programs, or start with a smaller --context; a larger SCALLAMA_HEAP does not help."

  def missingFile(path: String): String = s"no such file: $path"

  /** A file this user may not read or write, and what to check. */
  def notPermitted(path: String): String =
    s"no permission to read or write $path: check the file's permissions, or run as the user who owns it."

  /** What a user is told when a server cannot listen: a taken port by name, a host name with no
    * address, or the operating system's reason for refusing the bind. It always includes the
    * host and port that were asked for.
    */
  def cannotListen(host: String, port: Int, error: Throwable): String = error match
    case _: UnknownHostException =>
      s"there is no address for '$host', so port $port cannot be listened on: check --host (a name this machine resolves, or an address such as 127.0.0.1 or ::1)."
    case e =>
      // The message keeps the operating system's reason as it gave it. A reader tells from that
      // reason whether the port is taken or the address is another machine's, in whatever
      // language the system speaks.
      val said = Option(e.getMessage).map(_.trim).filter(_.nonEmpty)
        .map(why => if why.endsWith(".") then why else s"$why.")
        .getOrElse("the operating system refused it.")
      s"cannot listen on $host port $port: $said Check that the address is this machine's (--host), and that nothing else holds the port (--port)."

  /** The URL of a server at `host` and `port` on `path`. An IPv6 address is put in brackets, as
    * a URL's authority needs. A bare colon there would end the host and begin the port.
    */
  def httpUrl(host: String, port: Int, path: String): String =
    val address = if host.contains(":") && !host.startsWith("[") then s"[$host]" else host
    s"http://$address:$port$path"

  /** A context asked for that the model was not trained for, and what the engine uses instead. */
  def contextLowered(asked: Int, used: Int): Option[String] =
    Option.when(asked > used)(s"--context $asked is more than this model was trained for: the context is lowered to $used positions.")

  /** What is said at load of a model with two sets of rotary factors when the engine chose its context. */
  def shortRange(model: String, used: Int, trained: Int): String =
    s"$model holds $used positions here, the range it answers best in; --context N (up to $trained) holds more and runs the whole conversation on the model's settings for long texts."

  def unknownCommand(command: String): String = s"unknown command '$command' (scallama help all lists the commands)"

  /** The first line of a conversation: the model, where it runs, how far the conversation can go, and how to find the rest. */
  def banner(model: String, backend: String, positions: Int, asked: Boolean, assisted: Boolean = false): String =
    s"$model on $backend, ${context(positions, asked)}.${if assisted then s" ${Messages.assisted.capitalize}." else ""} /help lists the commands; an empty line or Ctrl-D ends."

  /** What the first line says when the engine uses the assistant that comes with a model. */
  val assisted: String = "the model's own drafter drafts ahead (--draft off does without)"

  /** What is said once where a command line has the earlier name of `--draft`. */
  val assistantRenamed: String = "--assistant is now --draft on|off|FILE; the earlier name still works."

  /** What a server with several slots says about a model that comes with a draft model. With one slot
    * the engine takes it by itself. (It also takes a Gemma 4 assistant with several.)
    */
  def assistantIdle(model: String, parallel: Int): String =
    s"$model comes with a draft model, which is not used: with $parallel slots it needs memory for each of them. --draft on drafts for up to $parallel requests together, --parallel 1 for one at a time."

  /** The change in rate of one active request in the two orders tried by bench. */
  def draftHint(argument: Option[String], lookup: Boolean, change: Double): String =
    val draft = argument.getOrElse("this draft")
    val baseline = if lookup then "prompt lookup enabled" else "plain steps"
    s"In bench, one active request with $draft was ${DraftBench.difference(change)} than with $baseline. ${DraftList.Memory}"

  /** What a user is told once at load about a model from Ollama's registry. The local copy was
    * pulled before the registry added the assistant layer. This copy has none, and a pull brings
    * it.
    */
  def assistantMissing(model: String): String =
    s"This copy of $model has no assistant layer, so nothing drafts ahead: the registry has added one to Gemma 4 models since, and scallama pull $model fetches it where this tag has one, without taking the weights again if they are unchanged."

  /** What a user is told once at load about a model whose family the engine runs, but which
    * itself was never tried. It also says what the way its chat format was found means for that
    * model.
    */
  def untested(model: String, family: String, format: ChatFormat, tools: Boolean): String =
    import scallama.tokenizer.ChatFormat.*
    s"$model is of a family this engine runs ($family), but the model itself is not on the list of models that were tried: " +
      "tool calls, reasoning or its chat format may not work as expected (docs/models.md has the list)." + (format match
        case OfFamily => ""
        case ByMarks  => s" Its chat format was recognized by its marker tokens, not by a template of its family: plain conversation${if tools then "" else ", no tool calls"}."
        case Unknown  => " Its chat format is not one this engine knows: it continues a text (--raw) and holds no conversation.")

  /** What is said about a model whose package has a decoder that is neither a Gemma 4 assistant
    * nor an ordinary model of the same vocabulary. It is said at load, where the model runs
    * without the decoder, and as the refusal of `--draft on`, which asked for it.
    */
  def unknownDecoder(model: String, asked: Boolean): String =
    s"$model comes with a decoder of a kind this engine does not know: ${runsWithoutIt(asked)}"

  /** What is said instead when the engine knows the draft model but cannot use it for this model. */
  def unfitDecoder(model: String, asked: Boolean): String =
    s"$model comes with a draft model, which this engine cannot use for it, since a model with a recurrent memory (Qwen3.5, LFM3) cannot go back to a position: " +
      runsWithoutIt(asked)

  private def runsWithoutIt(asked: Boolean): String =
    if asked then "--draft on has nothing to use, and without --draft the model runs alone." else "it runs without it."

  /** What is said about a model that comes with an encoder (for images or sound) or a voice of
    * a kind the engine does not know. It is said once at load, and to a request that needs the
    * part.
    */
  def unknownPart(model: String, what: String, kind: String): String =
    s"$model comes with $what of a kind this engine does not know ($kind): it runs without it."

  /** The refusal of a request that needs such a part. */
  def partNeeded(model: String, cannot: String, what: String, kind: String): String =
    s"$model $cannot: it comes with $what of a kind this engine does not know ($kind)."

  /** What is said at load when the card has no room for a model's image encoder next to the model. */
  def encoderLeftOut(model: String): String =
    s"$model runs without its encoder for images: the card has no room for it beside the model."

  /** The refusal of a picture when the card has no room for the image encoder. */
  def noRoomForEncoder(model: String): String =
    s"$model cannot be given images or video: the card has no room for its image encoder beside the model."

  /** The refusal of a picture when the model's encoder is a file that was not named. */
  def projectorMissing(model: String): String =
    s"$model cannot be given images: its image encoder is a separate file that was not loaded. Name it with --projector FILE."

  /** A line in a conversation that looks like a command but is not one: it is not sent to the model. */
  def unknownSlash(word: String): String = s"'$word' is not a command of the conversation, and was not sent to the model: /help lists the commands."

  def cleared(system: Boolean): String =
    s"The conversation is forgotten${if system then "; the system prompt stays" else ""}. The next message begins a new one."

  /** How full the context is: the positions the conversation takes of those it can reach. */
  def contextUsed(used: Int, context: Int, full: Boolean): String =
    val share = if context > 0 then Math.round(used * 100.0 / context) else 0L
    if used > context then s"The conversation is $used positions long, and $context are held at once: its beginning and its newest part."
    else s"The conversation takes $used of the $context positions it can reach ($share%)." + (if full then s" $stillFull" else "")

  private[scallama] def sharingSaid(choice: PrefixSharing, leftOut: Seq[String]): Seq[String] =
    val layout = choice.requested match
      case Some(false) => "Shared KV pages are off (--prefix-sharing off)."
      case Some(true) if !choice.active =>
        s"${sharingRefusal(choice.unmet)} This engine keeps its ordinary cache and shares no KV pages between slots."
      case Some(true) => "Shared KV pages are on (--prefix-sharing on)."
      case None if choice.active => "The engine chose shared KV pages."
      case None => s"The engine keeps the ordinary cache: ${choice.unmet.mkString(", ")}."
    // With one slot there is nothing to share, and nobody asked for it, so a plain `run` says nothing about it.
    val said = Option.unless(choice.requested.isEmpty && choice.unmet == Seq(PrefixSharing.OneSlot))(layout)
    val copied = Option.when(choice.copies)("Requests that start the same still read it once: a slot copies the beginning from another.")
    said.toSeq ++ copied ++ leftOut.map(what => s"With --prefix-sharing, $what.")

  private[scallama] def sharingSaid(engine: Engine): Seq[String] =
    sharingSaid(engine.sharingChoice, engine.prefixSharingLeavesOut)

  private[scallama] def sharingRefusal(unmet: Seq[String]): String =
    s"--prefix-sharing does not apply with ${unmet.mkString(", ")}."

  /** What a server says at start about the store of parked conversations. It gives the host
    * memory the engine chose for the store, or why the store has none.
    */
  def parkedSaid(parkedIn: Either[String, Long]): String = parkedIn.fold(
    why => s"Conversations are not parked in host memory with $why: one whose slot was taken is read again.",
    bytes => f"Conversations whose slot is taken are parked in up to ${bytes / 1073741824.0}%.1f GiB of host memory and come back from there instead of being read again ($ParkedVariable sets another size in MiB, 0 none).",
  )

  /** The override of the engine's choice of host memory for parked conversations, in MiB. */
  val ParkedVariable = "SCALLAMA_PARKED_MB"

  /** The override of how often a parked page is taken to come back (`Parking.returns`). */
  val ParkedReturnsVariable = "SCALLAMA_PARKED_RETURNS"

  /** The switch for one memory shared by all slots (`SlotPool.chosen`). */
  val SlotPoolVariable = "SCALLAMA_SLOT_POOL"

  /** What a server says at its start where its slots share one memory. */
  def slotPool(slots: Int, bytes: Long): String =
    f"The $slots slots share ${bytes.toDouble / (1L << 30)}%.1f GiB for their caches: one conversation can have what the others leave, and a request waits where the sum does not fit ($SlotPoolVariable=1)."

  /** What `ParkedVariable` asks for, in bytes. A valid value is a whole number of MiB at or
    * above 0. Otherwise the result is a line that says the value is ignored and the engine
    * chooses the host memory itself.
    */
  def parkedBytes(asked: String): Either[String, Long] =
    asked.toLongOption.filter(mib => mib >= 0 && mib <= (Long.MaxValue >> 20)) match
      case Some(mib) => Right(mib << 20)
      case None      =>
        val shown = asked.flatMap(c => if c.isControl then f"\\u${c.toInt}%04x" else c.toString)
        Left(s"$ParkedVariable is a whole number of MiB from 0 to ${Long.MaxValue >> 20}, not '$shown': it is ignored, and the engine chooses the host memory for parked conversations itself.")

  /** The value of `--at-context-end`: whether a sequence continues beyond its context, and,
    * where the option says, whether it keeps what it cannot hold in pages outside the card
    * (`page`) or forgets it (`forget`). `go-on` leaves that choice to the engine.
    */
  def beyondContext(value: String): Either[String, ContextEnd] = value match
    case "go-on"  => Right(ContextEnd(true, None))
    case "page"   => Right(ContextEnd(true, Some(true)))
    case "forget" => Right(ContextEnd(true, Some(false)))
    case "stop"   => Right(ContextEnd(false, None))
    case other    => Left(s"--at-context-end is go-on, page, forget or stop, not '$other'")

  /** What a user is told when a text has grown longer than the positions held at once and still
    * continues. It is said once when the text first outgrows what is held at once, and with every
    * answer that leaves more out.
    *
    * @param now    the positions left out so far, in all
    * @param before how many were left out when it was last said
    */
  def leftOut(now: Int, before: Int, context: Int, held: Int = 0): Option[String] = Option.when(now > before) {
    // If the card's memory ends the text before the context does, the card's memory is what holds it.
    val holds = if held > 0 && held < context then s"the $held positions the card's memory holds" else s"the $context positions that are held"
    if before == 0 then s"The text is longer now than $holds of it at once: it goes on, with its oldest part behind its beginning left out ($now positions so far)."
    else s"$now positions of the oldest part, behind the beginning, are left out by now."
  }

  /** What a message is answered with where the conversation is full. */
  val stillFull: String = "No further message can be taken: /clear begins a new conversation."

  /** An option given to a command that does not read it. */
  def optionNotTaken(command: String, option: String, commands: Seq[String]): String =
    s"$command does not take $option. Use it with ${commands.mkString(", ")}."

  /** What to say of a card that has no room for what was asked, after the sentence that says how much. */
  val otherPrograms: String =
    "Other programs on the card take memory too (nvidia-smi lists them); closing them frees it. A smaller --context or --parallel, or --kv-cache q8, needs less."

  /** What a banner says of the context: how far a conversation can go. */
  def context(positions: Int, asked: Boolean): String =
    if asked then s"context of $positions positions" else s"context of up to $positions positions, taken as the conversation grows"

  /** What a user is told when an answer did not end where the model would have ended it. It
    * names the limit that cut the answer and what lifts that limit. It says nothing when the
    * model ended the answer itself.
    *
    * @param filled  the positions the sequence had when it ended
    * @param context the positions a sequence can reach
    * @param trained the most positions the model takes
    */
  def cut(finish: FinishReason, maxTokens: Int, filled: Int, context: Int, trained: Int): Option[String] = finish match
    case FinishReason.Stop    => None
    case FinishReason.Length  => Some(s"The answer was cut by --max-tokens $maxTokens: raise it, or leave it out, for a longer answer.")
    case FinishReason.Context if filled < context => Some(s"The answer was cut after $filled positions: ${noMemory(context)}")
    case FinishReason.Context =>
      Some(s"The answer was cut because the context of $context positions is full: " + larger(context, trained).fold(
        "that is the most this model takes, so a longer answer needs a shorter prompt.")(more => s"start with a larger one for a longer answer (for example $more)."))

  /** What is said behind a single answer: what cut it, and what of its text was left out. */
  def ended(result: CompletionResult, maxTokens: Int, context: Int, trained: Int): Seq[String] =
    cut(result.finish, maxTokens, result.promptTokens + result.completionTokens, context, trained).toSeq ++ leftOut(result.leftOut, 0, context, result.held)

  /** What a user is told when a conversation has filled the context, or the memory there is
    * for it, so that even an empty message no longer fits. It is said at once, not as a refusal
    * of the next message. The conversation stays open for `/clear`.
    */
  def conversationFull(filled: Int, context: Int, trained: Int): String =
    if filled < context then
      s"The conversation can go no further, after $filled positions: this answer was cut, and no further message can be taken until /clear begins a new conversation. ${noMemory(context).capitalize}"
    else s"The conversation has filled the context of $context positions: this answer was cut, and no further message can be taken until /clear begins a new conversation" +
      larger(context, trained).fold(s" ($context positions are the most this model takes).")(more => s". A longer one needs a new start with a larger context (for example $more).")

  private def noMemory(context: Int): String =
    s"the available memory cannot hold more positions (context limit $context)."

  /** A larger context to name when the model takes one: twice the size, or all the model takes. */
  private def larger(context: Int, trained: Int): Option[String] =
    Option.when(context < trained)(s"--context ${Math.min(context * 2L, trained.toLong)}")
