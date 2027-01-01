package scallama.server

import java.nio.charset.StandardCharsets.UTF_8
import scala.util.Using
import scallama.{Device, Engine, EngineOptions}
import scallama.model.{LensWatchSuite, SlidingWindowFixture}

class DeliveredReplySuite extends munit.FunSuite:
  private val options = EngineOptions(device = Device.Cpu, contextSize = 128, parallel = 1)

  private def choices(engine: Engine, path: String, body: ujson.Obj): Seq[ujson.Value] =
    val (exchange, out) = HttpIngressSuite.post(engine, path, body)
    val raw = out.toString(UTF_8)
    assertEquals(exchange.status, 200, raw)
    if body("stream").bool then
      val lines = raw.linesIterator.filter(_.startsWith("data: ")).map(_.stripPrefix("data: ")).toVector
      assertEquals(lines.last, "[DONE]", raw)
      lines.dropRight(1).map(line => ujson.read(line)("choices")(0))
    else Seq(ujson.read(raw)("choices")(0))

  private def inReply(lens: ujson.Value): Map[String, Boolean] =
    lens("watch")("words").arr.iterator.map { word =>
      word("word").str -> word("in_reply").bool
    }.toMap

  test("a stop inside a sampled piece changes the spelling in the reply and preserves the sampled piece") {
    LensWatchSuite.withWordModel { (path, _, _) =>
      Using.resource(Engine.load(path.toString, options)) { engine =>
        val stops = Seq("ta" -> " be", "beta" -> " ", " beta" -> "", "betax" -> " beta")
        for
          positions <- Seq("generated", "last")
          stream <- Seq(false, true)
          (stop, expected) <- stops
        do
          val parts = choices(engine, "/v1/completions", ujson.Obj(
            "prompt" -> " alpha", "temperature" -> 0, "max_tokens" -> 1, "stop" -> stop, "stream" -> stream,
            "lens" -> ujson.Obj("positions" -> positions, "watch" -> ujson.Arr("beta", "be"))))
          val reply = parts.map(_("text").str).mkString
          assertEquals(reply, expected, clues(positions, stream, stop))
          val lens = parts.last("lens")
          if positions == "last" then assert(parts.init.forall(!_.obj.contains("lens")))
          if positions == "generated" then assertEquals(lens("content")(0)("token").str, " beta")
          assertEquals(lens("watch")("reply").str, reply)
          assertEquals(lens("watch")("sampled").str, " beta")
          assertEquals(inReply(lens), Map("beta" -> (reply == " beta"), "be" -> (reply == " be")), clues(positions, stream, stop))
      }
    }
  }

  test("a word in chat reasoning alone is outside the reply, whole or streamed") {
    // One piece contains both channels. The fixture uses GPT-2's Ċ for the newline in Gemma's marker.
    SlidingWindowFixture.modelFile(42, everywhere = true, assistant = true, trained = 128, constantOutput = true,
        eos = 16, firstToken = "<|channel>thoughtĊbee<channel|>feed") { file =>
      Using.resource(Engine.load(file.path.toString, options)) { engine =>
        for stream <- Seq(false, true) do
          val parts = choices(engine, "/v1/chat/completions", ujson.Obj(
            "messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "hi")),
            "temperature" -> 0, "max_tokens" -> 1, "stream" -> stream,
            "lens" -> ujson.Obj("positions" -> "generated", "watch" -> ujson.Arr("bee", "feed"))))
          val messages = parts.map(part => if stream then part("delta") else part("message"))
          def joined(key: String) = messages.flatMap(_.obj.get(key)).map(_.str).mkString
          assertEquals(joined("reasoning_content"), "bee")
          assertEquals(joined("content"), "feed")
          // Neither event delivered the complete sampled token with its channel markers.
          if stream then assert(parts.init.forall(!_.obj.contains("lens")))
          assertEquals(inReply(parts.last("lens")), Map("bee" -> false, "feed" -> true), clues(stream))
      }
    }
  }
