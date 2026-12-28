package scallama.sampling

import scallama.tokenizer.templates.MuseGlimmer
import java.nio.charset.StandardCharsets.UTF_8

/** A turn of Muse Glimmer: messages to recipients, each of which ends with a control token. It may
  * think and comment, and closes with an answer to the user or with calls. The control tokens alone
  * divide the messages, so their spelling in ordinary characters stays text.
  *
  * @param answer   the schema of an answer to the user, if it is held to one
  * @param required whether the turn has to make a call
  * @param multiple whether another call may follow one
  */
private[sampling] final class MuseToolGrammar(tools: Map[String, CoderToolGrammar], answer: Option[JsonGrammar], required: Boolean, multiple: Boolean):
  import MuseGlimmer.{Eom, Message, Start}

  private val calls: Vector[(String, ByteState)] = tools.iterator.map { (name, tool) =>
    name -> Literal(s"<atem:function_calls>\n<atem:invoke name=\"$name\">\n", 0, Call(CoderToolGrammar.body(tool)))
  }.toVector
  private val reply = answer.fold[ByteState](Reply)(grammar => Answer(grammar.start))

  /** The names a message can be addressed to. Without `commentary` a model that wants to comment before
    * its call is led into a function whose name it did not mean.
    */
  def recipient: ByteState =
    Recipient(Vector("self" -> Aside, "commentary" -> Aside) ++ Option.unless(required)("user" -> reply) ++ calls, 0)

  /** The turn behind the `<|start|>assistant` that ends a prompt. */
  def turn: ByteState = Literal(" to=", 0, recipient)

  /** The rest of a call of the function `name`, whose opening is written. */
  def named(name: String): ByteState = Call(CoderToolGrammar.body(tools(name)))

  private sealed trait Position extends ByteState:
    def canStop: Boolean = false
    // The reader takes a call as complete once the model has ended the turn, so no state ends without a sampled stop.
    def closed: Boolean = false
    def control(tag: String): Option[ByteState] = None
    override def special(bytes: Array[Byte]): Option[OutputState] = control(String(bytes, UTF_8))

  private final case class Literal(text: String, at: Int, next: ByteState) extends Position:
    def byte(b: Int) = Option.when(text(at) == b)(if at + 1 == text.length then next else copy(at = at + 1))

  private final case class Recipient(choices: Vector[(String, ByteState)], at: Int) extends Position:
    def byte(b: Int) =
      val next = choices.filter((name, _) => at < name.length && name(at) == b)
      Option.when(next.nonEmpty)(Recipient(next, at + 1))
    override def control(tag: String) = choices.collectFirst { case (name, body) if tag == Message && name.length == at => body }

  /** Behind a message that does not end the turn. */
  private final case class Between(next: ByteState) extends Position:
    def byte(b: Int) = None
    override def control(tag: String) = Option.when(tag == Start)(Literal("assistant to=", 0, next))

  /** Reasoning or commentary. */
  private case object Aside extends Position:
    def byte(b: Int) = Some(this)
    override def control(tag: String) = Option.when(tag == Eom)(Between(recipient))

  private case object Reply extends Position:
    override def canStop = true
    def byte(b: Int) = Some(this)

  private final case class Answer(json: JsonState) extends Position:
    override def canStop = json.complete
    def byte(b: Int) = json.byte(b).map(Answer(_))

  private final case class Call(body: ByteState) extends Position:
    def byte(b: Int) = body.byte(b).map(next => if next.closed then Called else Call(next))

  private case object Called extends Position:
    override def canStop = true
    def byte(b: Int) = None
    override def control(tag: String) = Option.when(multiple && tag == Eom)(Between(Recipient(calls, 0)))

object MuseToolGrammar:
  private val taken = Set("self", "user", "commentary")

  /** A name that is a recipient of its own calls no function. */
  def validName(name: String): Boolean = ConstrainedSampler.validDottedName(name) && !taken(name)

  def compile(schema: ujson.Value): Either[String, CoderToolGrammar] = CoderToolGrammar.compile(schema, CallTags.Muse)

  /** An ordinary tool beside a strict one. */
  val loose: CoderToolGrammar = CoderToolGrammar.tagged(CallTags.Muse)
