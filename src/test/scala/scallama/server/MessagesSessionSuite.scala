package scallama.server

import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
import java.nio.charset.StandardCharsets.UTF_8
import scala.concurrent.duration.*
import scala.util.Using
import scallama.{CardSuite, Engine, EngineOptions, Fixtures, WorkQueue}
import scallama.model.ModelStore

/** Two turns of an agent over `/v1/messages` on a card, the way Claude Code sends them. */
class MessagesSessionSuite extends CardSuite:
  // A first load on a cold cache compiles kernels and measures routes before the model runs.
  override val cardLimit = 5.minutes

  private final case class Answer(content: Seq[ujson.Value], stop: String, read: Int, cached: Int):
    def prompt: Int = read + cached
    def text: String = content.filter(_("type").str == "text").map(_("text").str).mkString

  private def answer(message: ujson.Value): Answer =
    val usage = message("usage")
    Answer(message("content").arr.toSeq, message("stop_reason").str, usage("input_tokens").num.toInt, usage("cache_read_input_tokens").num.toInt)

  /** The blocks of a stream, put together as a client does. */
  private def collected(events: String): Answer =
    val data = events.linesIterator.filter(_.startsWith("data: ")).map(line => ujson.read(line.drop(6))).toVector
    def of(kind: String) = data.filter(_("type").str == kind)
    val blocks = of("content_block_start").map { start =>
      val deltas = of("content_block_delta").filter(_("index") == start("index")).map(_("delta"))
      def all(field: String) = deltas.flatMap(_.obj.get(field)).map(_.str).mkString
      val block = start("content_block")
      block("type").str match
        case "text"     => block("text") = all("text")
        case "thinking" => Seq("thinking", "signature").foreach(field => block(field) = all(field))
        case _          => block("input") = ujson.read(all("partial_json"))
      block
    }
    val end = of("message_delta").head
    answer(ujson.Obj("content" -> ujson.Arr.from(blocks), "stop_reason" -> end("delta")("stop_reason"), "usage" -> end("usage")))

  for model <- Seq("qwen3:0.6b", "gpt-oss:20b") do
    test(s"$model calls a tool, reads the first turn from the cache in the second and follows a late system message") {
      assume(ModelStore.resolve(model).isRight && Fixtures.hasCuda, s"needs $model and a CUDA device")
      Using.resource(Engine.load(model, EngineOptions(contextSize = 4096))) { engine =>
        val limits = engine.servingLimits
        val routes = OpenAiRoutes(engine, None, HttpIngress(limits), WorkQueue(limits))
        val tool = ujson.Obj("name" -> "read_file", "description" -> "Reads a text file and gives its content.", "input_schema" -> ujson.Obj(
          "type" -> "object", "properties" -> ujson.Obj("path" -> ujson.Obj("type" -> "string")), "required" -> ujson.Arr("path")))
        def ask(stream: Boolean, messages: ujson.Value*): Answer =
          val body = ujson.Obj("model" -> model, "max_tokens" -> 1000, "temperature" -> 0, "stream" -> stream, "tools" -> ujson.Arr(tool),
            "thinking" -> ujson.Obj("type" -> "disabled"), "system" -> "You help with the files of a project. Use the tools to look at them.",
            "messages" -> ujson.Arr.from(messages))
          val out = ByteArrayOutputStream()
          val ex = HttpIngressSuite.Exchange("/v1/messages", ByteArrayInputStream(body.render().getBytes(UTF_8)), out)
          routes.route(ex)
          assertEquals(ex.status, 200, out.toString(UTF_8))
          if stream then collected(out.toString(UTF_8)) else answer(ujson.read(out.toString(UTF_8)))
        def said(role: String, content: ujson.Value) = ujson.Obj("role" -> role, "content" -> content)
        def back(answer: Answer) = said("assistant", ujson.Arr.from(answer.content))

        val question = said("user", "Read the file notes.txt and tell me which city it names.")
        val called = ask(stream = true, question)
        assertEquals(called.stop, "tool_use", called.toString)
        val call = called.content.find(_("type").str == "tool_use").get
        assertEquals((call("name").str, call("input")("path").str.endsWith("notes.txt")), ("read_file", true))
        val result = said("user", ujson.Arr(ujson.Obj("type" -> "tool_result", "tool_use_id" -> call("id"), "content" -> "We meet in Lisbon on Friday.")))
        val told = ask(stream = false, question, back(called), result)
        assert(told.text.contains("Lisbon"), told.toString)
        val late = said("system", "From now on write every answer in capital letters only.")
        val second = ask(stream = true, question, back(called), result, back(told), late, said("user", "On which day do we meet?"))
        println(s"$model: prompts and cached ${Seq(called, told, second).map(a => a.prompt -> a.cached)}; ${second.text}")
        val expected = if model == "qwen3:0.6b" then (180, 220) else (188, 153)
        assertEquals((told.cached, second.cached), expected, Seq(called, told, second).toString)
        assert(second.text.contains("FRIDAY"), second.toString)
      }
    }
