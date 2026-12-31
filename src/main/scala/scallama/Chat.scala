package scallama

import scallama.tokenizer.{ChatTemplate, Message, ResponseEvent, ResponseReader, Role}
import java.io.{BufferedReader, PrintStream}
import java.lang.foreign.{FunctionDescriptor, Linker}
import java.lang.foreign.ValueLayout.JAVA_INT
import scala.annotation.tailrec

/** Where a conversation reads its lines. */
trait Lines:
  /** The next line, or none at the end of the input. */
  def next(): Option[String]

  /** Whether more input is already there. It is there after a paste, but not after a line that
    * was typed, because nothing follows the key that ended it.
    */
  def waiting: Boolean

object Lines:
  /** Whether the input is a terminal, by `isatty(0)`. A line pasted at a terminal is joined
    * with what waits behind it, whether the answer is written to that terminal or to a pipe.
    */
  private[scallama] def inputIsTerminal(isatty: Int => Option[Boolean]): Boolean =
    isatty(0).getOrElse(false)

  /** What the C library's `isatty` says about a file descriptor. It is nothing when the library
    * or the JVM's native linker is not available.
    */
  private[scallama] def isatty(descriptor: Int): Option[Boolean] =
    try
      val linker = Linker.nativeLinker()
      val handle = linker.downcallHandle(linker.defaultLookup().find("isatty").orElseThrow(), FunctionDescriptor.of(JAVA_INT, JAVA_INT))
      Some((handle.invokeExact(descriptor): Int) == 1)
    catch case _: Exception | _: LinkageError => None

  /** The lines of `reader`.
    *
    * @param terminal whether a person types and pastes there. A file or a pipe has all its
    *                 lines waiting. Each line is an entry of its own, as scripts expect: a
    *                 message, or a command such as `/clear` when the line begins with one.
    */
  def of(reader: BufferedReader, terminal: Boolean): Lines = new Lines:
    def next(): Option[String] = Option(reader.readLine())
    def waiting: Boolean       = terminal && (reader.ready() || arrives())

    // A terminal sends a large paste in pieces, so the rest is given a moment to arrive.
    private def arrives(): Boolean =
      Thread.sleep(Chat.PasteMillis)
      reader.ready()

/** What a conversation needs from an engine, so that the conversation can be held without one.
  *
  * @param context   the positions a conversation can reach
  * @param trained   the most positions the model takes
  * @param maxTokens the most tokens of an answer
  */
trait Partner(val context: Int, val trained: Int, val maxTokens: Int):
  /** The positions `messages` take when the next answer begins, if they fit. */
  def length(messages: Vector[Message]): Option[Int]

  /** The answer to the last of `messages`, with its text handed over as it is written. */
  def answer(messages: Vector[Message])(onText: String => Unit): Either[Rejection, CompletionResult]

  /** The line of figures after an answer. */
  def figures(result: CompletionResult): String

  /** The answer to the last of `messages` as a turn of the conversation: its text as it was
    * written. This is used when the partner cannot tell which part is reasoning.
    */
  def said(messages: Vector[Message], result: CompletionResult): Message = Message(Role.Assistant, result.text)

/** What a user entered in a conversation. */
enum Entry:
  /** A message to the model. */
  case Say(text: String)
  case Help, Clear, Context, Bye

  /** A word with a slash that is not a command. */
  case Unknown(word: String)

/** A conversation in the terminal: messages and answers in turn, with a few commands of its own.
  *
  * @param system what the conversation begins with, and what it begins with again after `/clear`
  * @param out    where the prompt and the answers go
  * @param notes  where everything that is not the model's text goes
  */
final class Chat(partner: Partner, system: Vector[Message], lines: Lines, out: PrintStream, notes: PrintStream):
  def run(): Unit = loop(system, filled = 0, full = false, left = 0)

  /** @param filled the positions the conversation had after its last answer
    * @param full   whether no further message fits
    * @param left   the positions that were left out so it could continue, as last said
    */
  @tailrec private def loop(history: Vector[Message], filled: Int, full: Boolean, left: Int): Unit =
    out.print("\n> ")
    out.flush()
    Chat.read(lines).map(Chat.entry) match
      case None => out.println() // Ctrl-D ends the line that the prompt left open
      case Some(Entry.Bye) => ()
      case Some(Entry.Help) =>
        notes.println(Chat.Commands)
        loop(history, filled, full, left)
      case Some(Entry.Clear) =>
        notes.println(Messages.cleared(system.nonEmpty))
        loop(system, 0, false, 0)
      case Some(Entry.Context) =>
        // A full conversation reports what its last answer left. One that continues reports
        // what its next answer begins with.
        val used = if history.isEmpty then 0 else if full then filled else partner.length(history).getOrElse(filled)
        notes.println(Messages.contextUsed(used, partner.context, full))
        loop(history, filled, full, left)
      case Some(Entry.Unknown(word)) =>
        notes.println(Messages.unknownSlash(word))
        loop(history, filled, full, left)
      case Some(Entry.Say(_)) if full =>
        notes.println(Messages.stillFull)
        loop(history, filled, full, left)
      case Some(Entry.Say(text)) =>
        val messages = history :+ Message(Role.User, Message.plain(text))
        partner.answer(messages)(piece => { out.print(piece); out.flush() }) match
          case Right(result) =>
            out.println()
            notes.println(partner.figures(result))
            val turns = messages :+ partner.said(messages, result)
            val now   = result.promptTokens + result.completionTokens
            // The cut answer is a turn of the conversation. If the shortest next message no
            // longer fits after it, nothing more can be said until `/clear`. That is said here.
            val over = result.finish == FinishReason.Context &&
              (now < partner.context || partner.length(turns :+ Message(Role.User, ".")).forall(_ >= partner.context))
            if over then notes.println(Messages.conversationFull(now, partner.context, partner.trained))
            else Messages.cut(result.finish, partner.maxTokens, now, partner.context, partner.trained).foreach(notes.println)
            Messages.leftOut(result.leftOut, left, partner.context, result.held).foreach(notes.println)
            loop(turns, now, over, result.leftOut)
          case Left(rejection) =>
            // Nothing was said: the conversation stays as it was.
            notes.println(rejection.message)
            loop(history, filled, full, left)

object Chat:
  /** The terminal writes to stdout the answer of a format whose messages are frames (Harmony,
    * Muse Glimmer, Inkling 2) and the answer of LFM3-Audio. The caller can ask for the other
    * channels on the diagnostic stream. The engine keeps its raw result for history, log
    * probabilities and clients that parse their own responses.
    */
  private[scallama] def complete(engine: Engine, request: CompletionRequest, showReasoning: Boolean)(write: String => Unit): Either[Rejection, CompletionResult] =
    request.prompt match
      case chat: Prompt.Chat if engine.template.exists(format => format.frameTokens.nonEmpty || format == ChatTemplate.Lfm3Audio) =>
        val reader = engine.reader(chat)
        val reasoning = new StringBuilder
        def show(piece: ResponseEvent): Unit = piece match
          case ResponseEvent.Content(text) => write(text)
          case ResponseEvent.Reasoning(text) if showReasoning => reasoning ++= text
          case ResponseEvent.Commentary(text) => Console.err.print(text)
          case _ => ()
        engine.complete(request)(reader.sink(show)).map { result =>
          reader.finish(result).foreach(show)
          if reasoning.nonEmpty then Console.err.println(s"[reasoning] $reasoning")
          result
        }
      case _ => engine.complete(request)(chunk => write(chunk.text))

  /** What a model wrote, as a turn: its reasoning apart from its answer, as `reader` tells
    * them apart. Reasoning that a limit cut before it was closed is still reasoning. It is not
    * an answer that an earlier turn of the conversation would show.
    */
  def said(reader: ResponseReader, text: String): Message =
    said(reader, text, None)

  def said(reader: ResponseReader, text: String, stoppedBy: Option[Int]): Message =
    said(reader.feed(text) ++ reader.finish(stoppedBy = stoppedBy))

  /** What the model wrote, with the ending the scheduler recorded. A call stop that was consumed
    * makes the call whole.
    */
  def said(reader: ResponseReader, result: CompletionResult): Message =
    said(reader.replay(result))

  private def said(pieces: Seq[ResponseEvent]): Message =
    val calls = pieces.collect { case ResponseEvent.Calls(found) => found }.flatten
    val reasoning = pieces.collect { case ResponseEvent.Reasoning(part) => part }.mkString
    val commentary = pieces.collect { case ResponseEvent.Commentary(part) => part }.mkString
    val answer = pieces.collect { case ResponseEvent.Content(part) => part }.mkString
    Message(Role.Assistant, answer, calls, Option.when(reasoning.nonEmpty)(reasoning), commentary = Option.when(commentary.nonEmpty)(commentary))

  /** How long the rest of a paste is waited for, in milliseconds: too short to be felt after a line that was typed. */
  val PasteMillis = 30L

  /** What `/help` prints. */
  val Commands: String =
    """/help      this list
      |/clear     forget the conversation and begin a new one (the system prompt stays)
      |/context   how full the context is
      |/bye       end the conversation, as /exit, /quit, an empty line and Ctrl-D do
      |Anything else is a message to the model. Lines that are pasted together are one message.""".stripMargin

  /** What was entered: the next line, together with the lines that were waiting behind it, as
    * lines of a pasted paragraph are. It is None at the end of the input.
    */
  def read(lines: Lines): Option[String] =
    @tailrec def more(read: Vector[String]): Vector[String] =
      if !lines.waiting then read
      else
        lines.next() match
          case Some(line) => more(read :+ line)
          case None       => read
    lines.next().map(first => more(Vector(first)).mkString("\n").trim)

  /** What an entry means. A command is one line whose first word is a slash followed by letters.
    * A path at the start of a message, or a paragraph that begins with a slash, is a message.
    */
  def entry(text: String): Entry =
    val word = text.takeWhile(!_.isWhitespace)
    if text.isEmpty then Entry.Bye
    else if text.contains('\n') || !word.matches("/[A-Za-z]*") then Entry.Say(text)
    else
      word.toLowerCase match
        case "/help"    => Entry.Help
        case "/clear"   => Entry.Clear
        case "/context" => Entry.Context
        // The names other programs use to end a conversation end it here too.
        case "/bye" | "/exit" | "/quit" => Entry.Bye
        case _          => Entry.Unknown(word)
