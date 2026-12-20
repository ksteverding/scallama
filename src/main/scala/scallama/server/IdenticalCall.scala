package scallama.server

import scallama.{CompletionRequest, CompletionResult, Prompt}
import scallama.tokenizer.{BoundedJson, ChatTemplate, HistoryJson, Message, ResponseReader, Role, ToolCall, ToolChoice}
import scala.annotation.tailrec

/** Calls the model has already had the result of in this round. A small model left with the
  * tools and the history may call one again with the same arguments instead of answering;
  * a caller uses these to decide whether the answer has to be recovered.
  */
private[server] object IdenticalCall:
  /** Calls made in this round that a tool has answered. The round starts after the last user
    * message, so a call from an earlier turn is not one the model is repeating now. An
    * assistant message counts only when one consecutive result per call follows it.
    */
  def answered(chat: Prompt.Chat): Seq[ToolCall] =
    val current = chat.messages.lastIndexWhere(_.role == Role.User) match
      case -1   => chat.messages
      case last => chat.messages.drop(last + 1)
    current.zipWithIndex.collect {
      case (message, index) if message.role == Role.Assistant && message.toolCalls.nonEmpty &&
          current.drop(index + 1).iterator.takeWhile(_.role == Role.Tool).size == message.toolCalls.size =>
        message.toolCalls
    }.flatten

  /** The calls of the round's last turn that the turn before it made as well, when the two
    * end the history back to back, each followed by its results. An agent calls the same
    * thing again after other steps, or once more while it waits for something; a small model
    * that cannot get away from a call makes it over and over. So a guard has these calls
    * only: an identical answer would be the third in a row.
    */
  def looping(chat: Prompt.Chat): Seq[ToolCall] =
    @tailrec def back(rest: Seq[Message], found: List[Seq[ToolCall]]): List[Seq[ToolCall]] =
      val results = rest.reverseIterator.takeWhile(_.role == Role.Tool).size
      rest.dropRight(results).lastOption match
        case Some(turn) if found.size < 2 && results > 0 && turn.role == Role.Assistant && turn.toolCalls.size == results =>
          back(rest.dropRight(results + 1), turn.toolCalls :: found)
        case _ => found
    back(chat.messages, Nil) match
      case List(before, last) => last.filter(call => isRepeat(Guard(before, chat.tools), call.name, HistoryJson.compact(call.arguments)))
      case _                  => Nil

  /** The answered calls and the tools offered for one request. Small models copy junk keys
    * out of a parameter schema into the arguments, so the comparison needs to know which
    * keys the tool declares.
    */
  final case class Guard(done: Seq[ToolCall], tools: Seq[ujson.Value]):
    /** The declared top-level argument keys, when the offered tool has a properties object. */
    def declared(name: String): Option[Set[String]] =
      tools.flatMap { tool =>
        for
          function    <- ChatTemplate.functionObject(tool)
          offeredName <- function.obj.get("name").flatMap(_.strOpt)
          if offeredName == name
          parameters  <- function.obj.get("parameters").flatMap(_.objOpt)
          properties  <- parameters.get("properties").flatMap(_.objOpt)
        yield properties.keySet.toSet
      }.headOption

    /** Drop the undeclared top-level keys on both sides of a comparison. */
    def clean(value: ujson.Value, keys: Option[Set[String]]): ujson.Value =
      keys match
        case Some(allowed) => value match
          case ujson.Obj(fields) => ujson.Obj.from(fields.filter((key, _) => allowed.contains(key)))
          case other             => other
        case None => value

  // Numbers are parsed as BigDecimal so integers beyond 2^53 stay distinct; 5 and 5.0 compare
  // equal. Precision already lost in a stored plain ujson.Num cannot be recovered; digits
  // carried by HistoryJson.IntegerLiteral are preserved.
  private object ExactNumbers extends ujson.AstTransformer[ujson.Value]:
    private final class Num(val digits: String) extends ujson.Num(BigDecimal(digits).toDouble):
      private val n = BigDecimal(digits)
      override def equals(other: Any): Boolean = other match
        case that: Num => n.compare(that.n) == 0
        case _         => false
      override def hashCode: Int = n.bigDecimal.stripTrailingZeros.toPlainString.hashCode
    export ujson.Value.{visitFalse, visitNull, visitString, visitTrue}
    def visitArray(length: Int, index: Int) = new AstArrVisitor[scala.collection.mutable.ArrayBuffer](ujson.Arr(_))
    def visitJsonableObject(length: Int, index: Int) = new AstObjVisitor[upickle.core.LinkedHashMap[String, ujson.Value]](ujson.Obj(_))
    def visitFloat64StringParts(s: CharSequence, decimal: Int, exponent: Int, index: Int): ujson.Value = Num(s.toString)
    override def visitFloat64(d: Double, index: Int): ujson.Value =
      // Overflow has lost the history token's magnitude. It cannot establish an exact match.
      if d.isFinite then Num(BigDecimal(d).toString) else ujson.Num(Double.NaN)
    override def transform[T](j: ujson.Value, f: upickle.core.Visitor[?, T]): T = j match
      case n: Num            => f.visitFloat64StringParts(n.digits, -1, -1, -1)
      case ujson.Arr(items)  => transformArray(f, items)
      case ujson.Obj(fields) => transformObject(f, fields)
      case other             => ujson.Value.transform(other, f)

  private def exact(value: ujson.Value): ujson.Value = HistoryJson.transform(value, ExactNumbers)

  /** Whether `argumentsJson` is the same JSON value as one already answered under `name`,
    * ignoring top-level keys the offered tool does not declare. Text that is not JSON cannot
    * name a call the model made.
    */
  def isRepeat(guard: Guard, name: String, argumentsJson: String): Boolean =
    BoundedJson.read(argumentsJson, BoundedJson.depth, ExactNumbers).exists { parsed =>
      val keys = guard.declared(name)
      guard.done.exists(call => call.name == name && exact(guard.clean(call.arguments, keys)) == guard.clean(parsed, keys))
    }

  /** A comparison with no tool declarations is of the arguments as they are. */
  def isRepeat(done: Seq[ToolCall], name: String, argumentsJson: String): Boolean =
    isRepeat(Guard(done, Nil), name, argumentsJson)

  /** Whether every call in a non-empty group is one already answered. */
  def onlyRepeats(guard: Guard, calls: Seq[(String, String)]): Boolean =
    calls.nonEmpty && calls.forall((name, arguments) => isRepeat(guard, name, arguments))

  def onlyRepeats(done: Seq[ToolCall], calls: Seq[(String, String)]): Boolean =
    onlyRepeats(Guard(done, Nil), calls)

  /** The name and argument text of the calls in a whole answer's choice. */
  def choiceCalls(choice: ujson.Value): Seq[(String, String)] =
    choice.objOpt.flatMap(_.get("message")).flatMap(_.objOpt.flatMap(_.get("tool_calls"))).toSeq.flatMap(_.arr).flatMap { call =>
      for
        function  <- call.objOpt.flatMap(_.get("function"))
        name      <- function.objOpt.flatMap(_.get("name")).flatMap(_.strOpt)
        arguments <- function.objOpt.flatMap(_.get("arguments")).flatMap(_.strOpt)
      yield name -> arguments
    }

  /** Whether an answer generated without tools still holds a call, read as the request with
    * its tools would read it.
    */
  def writesCall(request: CompletionRequest, answer: CompletionResult, makeReader: Prompt.Chat => ResponseReader): Boolean =
    OpenAiServer.answerChoice(request, answer, makeReader)("finish_reason").str == "tool_calls"

  /** A request that cannot call tools any more: the offer is withdrawn and every constrained
    * grammar that would write a call is cleared. The choice is left as it was.
    */
  def withoutTools(request: CompletionRequest): CompletionRequest =
    val prompt: Prompt = request.prompt match
      case chat: Prompt.Chat => chat.copy(tools = Nil)
      case raw: Prompt.Raw   => raw
    request.copy(
      prompt = prompt,
      autoTools = Map.empty,
      coderTools = Map.empty,
      gemmaTools = Map.empty,
      parallelToolCalls = false,
    )

  /** The answered calls to guard against, when an automatic request still offers tools,
    * whether or not they are constrained. A named or required choice has its own rules for
    * what comes next.
    */
  def guarded(request: CompletionRequest): Option[Guard] = request.prompt match
    case chat: Prompt.Chat if chat.tools.nonEmpty && chat.choice == ToolChoice.Auto && request.strictTool.isEmpty && request.grammar.isEmpty =>
      val done = looping(chat)
      Option.when(done.nonEmpty)(Guard(done, chat.tools))
    case _ => None
