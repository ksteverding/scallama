package scallama.server

import scala.collection.mutable.ArrayBuffer
import scallama.{CompletionResult, FinishReason}
import scallama.properties.Draw
import scallama.tokenizer.{ResponseEvent, ToolCall}

/** Drawn answers (thoughts, asides, text and calls, in pieces cut anywhere) through the writer of each endpoint: the pieces
  * of its stream put together, its whole answer and what was drawn say the same.
  */
class DrawnStreamsSuite extends munit.FunSuite:
  import DrawnStreamsSuite.*
  private val Cases = 400

  for (name, endpoint) <- Seq("Responses" -> responses, "Messages" -> messages, "chat completions" -> chat) do
    test(s"the stream, the whole answer and the model say the same: $name") {
      for number <- 1 to Cases do
        val draw    = Draw(number * 7919L)
        val parts   = Vector.fill(draw.between(1, 6))(drawn(draw))
        val events  = parts.flatMap(pieces(_, draw))
        for (from, read) <- endpoint(events) do assertEquals(read, expected(parts, asides = name != "Messages"), s"case $number, $from, of $events")
    }

private object DrawnStreamsSuite:
  /** What an answer consists of: `said` is a text, or the arguments of the call of a function, or the text that a tool of the client's own takes. */
  private enum Kind:
    case Thought, Aside, Text
    case Function(name: String)
    case Custom(name: String)
  private final case class Part(kind: Kind, said: ujson.Value)

  private val Texts = Seq("Bern", " ", "a \"b\"\n", "{\"input\": 1}", "Zürich 🌧", "}", "\\", "null")
  private val table = Map("shell" -> ResponsesTools.Tool.Custom("shell", None), "weather" -> ResponsesTools.Tool.Function("weather", None))

  private def drawn(draw: Draw): Part =
    def text = Seq.fill(draw.between(1, 3))(draw.pick(Texts)).mkString
    draw.below(6) match
      case 0     => Part(Kind.Thought, text)
      case 1     => Part(Kind.Aside, text)
      case 2     => Part(Kind.Function("weather"), ujson.Obj("city" -> text, "days" -> draw.below(9)))
      case 3     => Part(Kind.Custom("shell"), text)
      case _     => Part(Kind.Text, text)

  /** The events of a part, whole or in pieces. */
  private def pieces(part: Part, draw: Draw): Seq[ResponseEvent] =
    def cut(text: String): Seq[String] =
      val at = (0 +: Seq.fill(draw.below(4))(draw.below(text.length + 1)) :+ text.length).filterNot(i => i > 0 && i < text.length && text(i).isLowSurrogate).distinct.sorted
      at.zip(at.drop(1)).map(text.substring(_, _))
    def call(name: String, arguments: ujson.Obj) =
      if draw.chance(40) then Seq(ResponseEvent.Calls(Seq(ToolCall(name, arguments))))
      else (ResponseEvent.CallStart(name) +: cut(arguments.render()).map(ResponseEvent.Arguments(_))) :+ ResponseEvent.CallEnd(true)
    part.kind match
      case Kind.Thought        => cut(part.said.str).map(ResponseEvent.Reasoning(_))
      case Kind.Aside          => cut(part.said.str).map(ResponseEvent.Commentary(_))
      case Kind.Text           => cut(part.said.str).map(ResponseEvent.Content(_))
      case Kind.Function(name) => call(name, part.said.obj)
      case Kind.Custom(name)   => call(name, ujson.Obj("input" -> part.said))

  /** Neighbours of one kind are one text. */
  private def joined(parts: Seq[Part]): Seq[Part] = parts.foldLeft(Vector.empty[Part]) {
    case (before :+ Part(kind @ (Kind.Thought | Kind.Aside | Kind.Text), a), Part(same, b)) if kind == same => before :+ Part(kind, a.str + b.str)
    case (before, next) => before :+ next
  }
  private def expected(parts: Seq[Part], asides: Boolean): Seq[Part] =
    joined(parts.map(p => if p.kind == Kind.Aside && !asides then Part(Kind.Text, p.said) else p))

  private final class Recorded extends AnswerStream.Events:
    val events = ArrayBuffer.empty[(String, ujson.Value)]
    def apply(data: String): Unit = events += "data" -> ujson.read(data)
    override def event(name: String, data: String): Unit = events += name -> ujson.read(data)
    override def endEvent(name: String, data: String): Unit = event(name, data)

  private val Ended = CompletionResult("", FinishReason.Stop, 10, 4, 2, 0, 0)

  /** The texts of the deltas `named`, by the number of the item that they belong to. */
  private def together(events: Seq[(String, ujson.Value)], number: String)(text: PartialFunction[(String, ujson.Value), String]): Map[Int, String] =
    events.collect { case at if text.isDefinedAt(at) => at._2(number).num.toInt -> text(at) }.groupMap(_._1)(_._2).view.mapValues(_.mkString).toMap

  private type Endpoint = Seq[ResponseEvent] => Seq[(String, Seq[Part])]

  private def responses: Endpoint = pieces =>
    val (stream, writer) = (Recorded(), ResponsesEvents.Writer(ResponsesEvents.Reply("test"), table))
    writer.start(stream)
    pieces.foreach(writer.piece(_, stream))
    writer.finish(Ended, "stop", includeUsage = true, stream)
    CodexStream.check(stream.events.toSeq.map(CodexStream.Event(_, _)))
    def part(item: ujson.Value, text: Option[String]): Part = item("type").str match
      case "reasoning"        => Part(Kind.Thought, text.getOrElse(item("content")(0)("text").str))
      case "function_call"    => Part(Kind.Function(item("name").str), ujson.read(text.getOrElse(item("arguments").str)))
      case "custom_tool_call" => Part(Kind.Custom(item("name").str), text.getOrElse(item("input").str))
      case _                  => Part(if item.obj.get("phase").exists(_.str == "commentary") then Kind.Aside else Kind.Text, text.getOrElse(item("content")(0)("text").str))
    val deltas = together(stream.events.toSeq, "output_index") { case (name, data) if name.endsWith(".delta") => data("delta").str }
    val items  = stream.events.toSeq.collect { case ("response.output_item.done", data) => data("item") }
    Seq("deltas"      -> joined(items.zipWithIndex.map((item, i) => part(item, Some(deltas.getOrElse(i, ""))))),
      "finished items" -> joined(items.map(part(_, None))),
      "whole answer"   -> joined(writer.answer.get.toOption.get("output").arr.toSeq.map(part(_, None))))

  /** Messages have no tools of the client's own: such a call is one of a function that takes a text. */
  private def messages: Endpoint = pieces =>
    val (stream, writer) = (Recorded(), MessagesEvents.Writer(MessagesEvents.Reply("test", Some("summarized"), 10)))
    writer.start(stream)
    pieces.foreach(writer.piece(_, stream))
    writer.finish(Ended, "stop", includeUsage = true, stream)
    def part(block: ujson.Value, text: Option[String]): Part = block("type").str match
      case "thinking" => Part(Kind.Thought, text.getOrElse(block("thinking").str))
      case "tool_use" => called(block("name").str, text.fold(block("input"))(ujson.read(_)))
      case _          => Part(Kind.Text, text.getOrElse(block("text").str))
    val deltas = together(stream.events.toSeq, "index") { case ("content_block_delta", data) if data("delta")("type").str != "signature_delta" =>
      Seq("text", "thinking", "partial_json").flatMap(data("delta").obj.get).head.str }
    val starts = stream.events.toSeq.collect { case ("content_block_start", data) => data("content_block") }
    Seq("deltas"     -> joined(starts.zipWithIndex.map((block, i) => part(block, Some(deltas.getOrElse(i, ""))))),
      "whole answer" -> joined(writer.answer.get.toOption.get("content").arr.toSeq.map(part(_, None))))

  private def called(name: String, arguments: ujson.Value): Part = table(name) match
    case _: ResponsesTools.Tool.Custom => Part(Kind.Custom(name), arguments("input"))
    case _                             => Part(Kind.Function(name), arguments)

  private def chat: Endpoint = pieces =>
    val sink = ChatEvents.DeltaSink()
    val said = ArrayBuffer.empty[Part]
    val open = ArrayBuffer.empty[(String, String)]
    def add(kind: Kind, text: ujson.Value) = said += Part(kind, text)
    pieces.foreach(sink.write(_, (delta, _) => delta.obj.foreach {
      case ("content", text)           => add(Kind.Text, text)
      case ("reasoning_content", text) => add(Kind.Thought, text)
      case ("commentary", text)        => add(Kind.Aside, text)
      case (_, calls) => for call <- calls.arr do
        val (at, text) = (call("index").num.toInt, call("function")("arguments").str)
        for name <- call("function").obj.get("name") do
          assert(at == open.size, "calls are numbered in their order")
          open += name.str -> ""
          said += Part(Kind.Function(at.toString), ujson.Null)
        open(at) = (open(at)._1, open(at)._2 + text)
    }))
    Seq("deltas" -> joined(said.toSeq.map {
      case Part(Kind.Function(at), ujson.Null) => called(open(at.toInt)._1, ujson.read(open(at.toInt)._2))
      case part => part
    }))
