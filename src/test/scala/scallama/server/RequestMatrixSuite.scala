package scallama.server

import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
import java.nio.charset.StandardCharsets.UTF_8
import scala.concurrent.duration.Duration
import scala.util.{Failure, Success, Try, Using}
import scallama.{MadeUpGguf, Device, Engine, EngineOptions, Inkling2Fixtures, WorkQueue}
import scallama.model.Qwen4File

/** Every field of every request in turn with a value it does not expect: missing, null, of another type,
  * empty, or a number at an edge. Whatever comes, the answer is a proper one or a refusal that
  * says what was wrong; it is never a failure of the server, and the next request is answered as
  * before.
  */
class RequestMatrixSuite extends munit.FunSuite:
  override val munitTimeout = Duration(5, "min")

  private def schema = ujson.Obj("type" -> "object", "properties" -> ujson.Obj("city" -> ujson.Obj("type" -> "string")), "required" -> ujson.Arr("city"))
  private def function = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "weather", "description" -> "the weather", "parameters" -> schema))
  private def called = ujson.Obj("id" -> "call_1", "type" -> "function", "function" -> ujson.Obj("name" -> "weather", "arguments" -> """{"city":"rome"}"""))

  /** For each route some valid requests that together have every field it reads. */
  private val valid: Seq[(String, ujson.Obj)] = Seq(
    "/v1/chat/completions" -> ujson.Obj("model" -> "test", "max_tokens" -> 3, "messages" -> ujson.Arr(
        ujson.Obj("role" -> "system", "content" -> "be brief"), ujson.Obj("role" -> "user", "content" -> ujson.Arr(ujson.Obj("type" -> "text", "text" -> "rain"))),
        ujson.Obj("role" -> "assistant", "content" -> "yes", "reasoning_content" -> "so", "tool_calls" -> ujson.Arr(called)),
        ujson.Obj("role" -> "tool", "tool_call_id" -> "call_1", "content" -> "wet"), ujson.Obj("role" -> "user", "content" -> "and now")),
      "tools" -> ujson.Arr(function), "tool_choice" -> "auto", "parallel_tool_calls" -> true),
    "/v1/chat/completions" -> ujson.Obj("model" -> "test", "max_completion_tokens" -> 3, "messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "rain")),
      "temperature" -> 0.5, "top_p" -> 0.9, "top_k" -> 5, "min_p" -> 0.1, "seed" -> 7, "stop" -> ujson.Arr("z"), "logprobs" -> true, "top_logprobs" -> 2,
      "frequency_penalty" -> 0, "presence_penalty" -> 0, "logit_bias" -> ujson.Obj(), "user" -> "me", "cache_salt" -> "mine",
      "lens" -> ujson.Obj("layers" -> ujson.Arr(0), "positions" -> "generated", "top" -> 2, "mask_punctuation" -> true)),
    "/v1/chat/completions" -> ujson.Obj("model" -> "test", "max_tokens" -> 3, "messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "rain")),
      "stream" -> true, "stream_options" -> ujson.Obj("include_usage" -> true), "reasoning_effort" -> "low", "reasoning" -> ujson.Obj("effort" -> "low"),
      "chat_template_kwargs" -> ujson.Obj("enable_thinking" -> false), "think" -> false, "modalities" -> ujson.Arr("text"),
      "response_format" -> ujson.Obj("type" -> "json_schema", "json_schema" -> ujson.Obj("name" -> "place", "strict" -> true, "schema" -> schema))),
    "/v1/completions" -> ujson.Obj("model" -> "test", "prompt" -> "rain", "max_tokens" -> 3, "temperature" -> 0, "stop" -> "z", "suffix" -> ujson.Null, "stream" -> false),
    "/v1/messages" -> ujson.Obj("model" -> "test", "max_tokens" -> 3, "system" -> "be brief", "stop_sequences" -> ujson.Arr("z"), "temperature" -> 0, "top_k" -> 4,
      "top_p" -> 0.9, "stream" -> false, "thinking" -> ujson.Obj("type" -> "disabled"), "tool_choice" -> ujson.Obj("type" -> "auto", "disable_parallel_tool_use" -> false),
      "tools" -> ujson.Arr(ujson.Obj("name" -> "weather", "description" -> "the weather", "input_schema" -> schema)), "messages" -> ujson.Arr(
        ujson.Obj("role" -> "user", "content" -> "rain"),
        ujson.Obj("role" -> "assistant", "content" -> ujson.Arr(ujson.Obj("type" -> "tool_use", "id" -> "t1", "name" -> "weather", "input" -> ujson.Obj("city" -> "rome")))),
        ujson.Obj("role" -> "user", "content" -> ujson.Arr(ujson.Obj("type" -> "tool_result", "tool_use_id" -> "t1", "is_error" -> false, "content" -> "wet"))))),
    "/v1/messages/count_tokens" -> ujson.Obj("model" -> "test", "system" -> ujson.Arr(ujson.Obj("type" -> "text", "text" -> "be brief")),
      "messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "rain"))),
    "/v1/responses" -> ujson.Obj("model" -> "test", "max_output_tokens" -> 3, "instructions" -> "be brief", "temperature" -> 0, "top_p" -> 0.9, "stream" -> false,
      "reasoning" -> ujson.Obj("effort" -> "low"), "tool_choice" -> "auto", "parallel_tool_calls" -> true,
      "tools" -> ujson.Arr(ujson.Obj("type" -> "function", "name" -> "weather", "strict" -> false, "parameters" -> schema)),
      "input" -> ujson.Arr(ujson.Obj("type" -> "message", "role" -> "user", "content" -> ujson.Arr(ujson.Obj("type" -> "input_text", "text" -> "rain"))),
        ujson.Obj("type" -> "function_call", "call_id" -> "c1", "name" -> "weather", "arguments" -> """{"city":"rome"}"""),
        ujson.Obj("type" -> "function_call_output", "call_id" -> "c1", "output" -> "wet"))),
  )

  /** What the protocols document as the value of a field that a client leaves out, or as nothing in it. */
  private val defaults: Map[String, ujson.Obj] =
    def none = ujson.Null
    val shared = ujson.Obj("temperature" -> 1, "top_p" -> 1, "stream" -> false, "metadata" -> ujson.Obj(), "service_tier" -> "auto", "tools" -> ujson.Arr())
    val chat = ujson.Obj("audio" -> none, "frequency_penalty" -> 0, "function_call" -> none, "functions" -> ujson.Arr(), "logit_bias" -> none, "logprobs" -> false,
      "top_logprobs" -> none, "max_tokens" -> none, "modalities" -> ujson.Arr("text"), "n" -> 1, "parallel_tool_calls" -> true, "prediction" -> none,
      "presence_penalty" -> 0, "reasoning_effort" -> none, "response_format" -> ujson.Obj("type" -> "text"), "seed" -> none, "stop" -> none, "store" -> false,
      "stream_options" -> none, "tool_choice" -> "auto", "web_search_options" -> none)
    val responses = ujson.Obj("background" -> false, "conversation" -> none, "include" -> ujson.Arr(), "instructions" -> none, "max_output_tokens" -> none,
      "max_tool_calls" -> none, "mcp_servers" -> ujson.Arr(), "parallel_tool_calls" -> true, "previous_response_id" -> none, "prompt" -> none, "reasoning" -> none,
      "store" -> false, "stream_options" -> none, "text" -> ujson.Obj("format" -> ujson.Obj("type" -> "text")), "tool_choice" -> "auto", "top_logprobs" -> 0, "truncation" -> "disabled")
    val messages = ujson.Obj("container" -> none, "mcp_servers" -> ujson.Arr(), "stop_sequences" -> ujson.Arr(), "system" -> "", "thinking" -> ujson.Obj("type" -> "disabled"),
      "tool_choice" -> ujson.Obj("type" -> "auto"))
    val completions = ujson.Obj("best_of" -> 1, "echo" -> false, "frequency_penalty" -> 0, "logit_bias" -> none, "logprobs" -> none, "max_tokens" -> 16, "n" -> 1,
      "presence_penalty" -> 0, "seed" -> none, "stop" -> none, "stream_options" -> none, "suffix" -> none)
    Map("/v1/chat/completions" -> chat, "/v1/responses" -> responses, "/v1/messages" -> messages, "/v1/completions" -> completions)
      .map((path, own) => path -> ujson.Obj.from(shared.value.toSeq ++ own.value))

  /** The least that a request of a route needs. */
  private val least: Map[String, ujson.Obj] =
    def asked = ujson.Arr(ujson.Obj("role" -> "user", "content" -> "rain"))
    Map("/v1/chat/completions" -> ujson.Obj("model" -> "test", "messages" -> asked), "/v1/responses" -> ujson.Obj("model" -> "test", "input" -> "rain"),
      "/v1/messages" -> ujson.Obj("model" -> "test", "max_tokens" -> 2, "messages" -> asked), "/v1/completions" -> ujson.Obj("model" -> "test", "prompt" -> "rain"))

  /** The numbers that need not be whole. */
  private val Fractions = Set("temperature", "top_p", "min_p", "frequency_penalty", "presence_penalty")

  private val odd: Seq[ujson.Value] = Seq(ujson.Null, true, "", "x", 0, -1, 0.5, 1e308, 2147483648.0, 9007199254740993.0, ujson.Arr(), ujson.Obj(), ujson.Arr(ujson.Null), ujson.Obj("x" -> ujson.Null))

  /** `whole` with each of its places in turn put to each odd value or taken away, and where that was. */
  private def changed(whole: ujson.Value, at: String = ""): Iterator[(String, ujson.Value)] =
    val here = odd.iterator.filter(_ != whole).map(value => (s"$at = $value", value))
    val within = whole match
      case ujson.Obj(fields) => fields.iterator.flatMap { (name, value) =>
          def rest = fields.iterator.filter(_._1 != name).toSeq
          changed(value, s"$at.$name").map((what, other) => (what, ujson.Obj.from(rest :+ (name -> other)))) ++ Iterator((s"$at without $name", ujson.Obj.from(rest)))
        }
      case ujson.Arr(items) => items.indices.iterator.flatMap(i => changed(items(i), s"$at[$i]").map((what, other) => (what, ujson.Arr.from(items.updated(i, other)))))
      case _ => Iterator.empty
    here ++ within

  private def post(routes: OpenAiRoutes, path: String, body: ujson.Value): (Int, String) =
    val out = ByteArrayOutputStream()
    val exchange = new HttpIngressSuite.Exchange(path, ByteArrayInputStream(body.render().getBytes(UTF_8)), out)
    routes.route(exchange)
    (exchange.status, new String(out.toByteArray, UTF_8))

  /** What a caller cannot use: a failure inside, or a refusal in the words of a library. */
  private val Inside = """Exception|Error:|\bscala\.|\bjava\.|\bujson\.|None\.get|key not found|requirement failed|null pointer|assertion""".r

  private def complaint(status: Int, text: String): Option[String] =
    def message = Try(ujson.read(text)("error") match { case ujson.Str(s) => s; case e => e("message").str })
    if status >= 500 || status < 200 then Some(s"status $status: ${text.take(300)}")
    else if status >= 400 then message match
      case Failure(e)    => Some(s"a refusal without a message ($e): ${text.take(300)}")
      case Success(said) => Option.when(said.isBlank || Inside.findFirstIn(said).nonEmpty)(s"a refusal that says '$said'")
    else Option.when(Inside.findFirstIn(text).nonEmpty || text.contains("\"error\""))(s"an answer with a failure in it: ${text.take(400)}")

  /** The small models that serve: one has a template with tools, the other a vocabulary that can write JSON. */
  private enum Served(val open: (String => Unit) => Unit, val writesJson: Boolean):
    case Tools extends Served(run => Qwen4File { file =>
      val (metadata, tensors) = MadeUpGguf.parts(file.path) // its own context is too short for the tools' description
      MadeUpGguf.withFile(metadata.map((key, value) => key -> (if key.endsWith(".context_length") then MadeUpGguf.Meta.Num(1024) else value)), tensors)(
        longer => run(longer.path.toString))
    }, false)
    case Json extends Served(run => run(Inkling2Fixtures.tiny.toString), true)

  private def schemaAsked(body: ujson.Value): Boolean = Seq("response_format", "text").exists(body.obj.contains)

  for served <- Served.values; (path, all) <- valid.zipWithIndex.groupMap(_._1._1)((entry, i) => (i, entry._2)).toSeq.sortBy(_._1) do
    val group = all.filter(body => served.writesJson || !schemaAsked(body(1)))
    test(s"$path answers or refuses by name whatever a field holds, $served") {
      served.open { file =>
        Using.resource(Engine.load(file, EngineOptions(device = Device.Cpu, contextSize = 1024, parallel = 1))) { engine =>
          val routes = OpenAiRoutes(engine, None, HttpIngress(engine.servingLimits), WorkQueue(engine.servingLimits))
          def usual = post(routes, "/v1/completions", ujson.Obj("model" -> "test", "prompt" -> "abc", "max_tokens" -> 8, "temperature" -> 0))
          val before = ujson.read(usual._2)("choices")
          val wrong = for
            (_, body) <- group.iterator
            (what, other) <- Iterator(("nothing changed", body: ujson.Value)) ++ changed(body)
            (status, text) = Try(post(routes, path, other)).fold(e => (-1, e.toString), identity)
            why <- complaint(status, text).orElse(Option.when(what == "nothing changed" && status != 200 && served == Served.Tools)(s"status $status: ${text.take(300)}"))
          yield s"$what: $why"
          // Whoever streams hears of a refusal as everyone else does: a status is no longer to be changed once it is sent.
          def streams = for
            (_, body) <- group.iterator
            (what, other) <- changed(body) if other.objOpt.exists(_.get("messages").orElse(other.obj.get("input")).orElse(other.obj.get("prompt")).isDefined)
            (status, text) = post(routes, path, ujson.Obj.from(other.obj.toSeq.filter((name, _) => name != "stream" && name != "stream_options") :+ ("stream" -> ujson.False))) if status >= 400
            (again, told)  = post(routes, path, ujson.Obj.from(other.obj.toSeq.filter((name, _) => name != "stream" && name != "stream_options") :+ ("stream" -> ujson.True)))
            if again != status
          yield s"$what: status $status, but $again as a stream: ${told.take(200)}"
          val found = (wrong ++ streams).toSeq
          assertEquals(ujson.read(usual._2)("choices"), before, "an ordinary request after all of these")
          assert(found.isEmpty, s"${found.size} answers:\n${found.take(60).mkString("\n")}")
        }
      }
    }

  test("what a protocol documents as its default is accepted, and a whole number stays whole") {
    Served.Tools.open { file =>
      Using.resource(Engine.load(file, EngineOptions(device = Device.Cpu, contextSize = 1024, parallel = 1))) { engine =>
        val routes = OpenAiRoutes(engine, None, HttpIngress(engine.servingLimits), WorkQueue(engine.servingLimits))
        val refused = for
          (path, fields) <- defaults.toSeq
          (name, value) <- fields.value.toSeq
          sent <- Seq(value, ujson.Null) if !(name == "max_tokens" && path == "/v1/messages")
          body = ujson.Obj.from(least(path).value.toSeq.filter(_._1 != name) :+ (name -> sent))
          (status, text) = post(routes, path, body) if status != 200
        yield s"$path, $name = $sent: $status ${text.take(160)}"
        val whole = for
          (path, body) <- valid
          case (name, _: ujson.Num) <- body.value.toSeq if !Fractions(name)
          number <- Seq(0.5, 1.5, 1e308, -1e308)
          (status, _) = post(routes, path, ujson.Obj.from(body.value.toSeq.filter(_._1 != name) :+ (name -> ujson.Num(number)))) if status < 400
        yield s"$path, $name = $number is taken"
        assert(refused.isEmpty && whole.isEmpty, (refused ++ whole).mkString("\n", "\n", ""))
      }
    }
  }
