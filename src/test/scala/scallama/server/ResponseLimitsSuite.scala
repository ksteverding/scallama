package scallama.server

import scallama.{Alternative, Preparation, ResponseMemory, ResponsePart, ServingLimits, TokenLogProb, withValue}
import scallama.decision.DecisionRequest
import scallama.tokenizer.{ResponseEvent, SampledText}

class ResponseLimitsSuite extends munit.FunSuite:
  private val parser = RequestParser("test", false, false, false)

  test("chat accepts twenty alternatives and names that limit in the refusal") {
    def ask(count: Int) = parser.parse(ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "hi")),
      "logprobs" -> true, "top_logprobs" -> count), chat = true)
    assertEquals(ask(20).toOption.get.request.logProbs, Some(20))
    assertEquals(ask(21).left.toOption.get.message, "'top_logprobs' must be an integer between 0 and 20")
  }

  test("both completion limits name the range a positive Int holds") {
    for name <- Seq("max_tokens", "max_completion_tokens") do
      def ask(n: Double) = parser.parse(ujson.Obj("prompt" -> "hi", name -> n), chat = false)
      assertEquals(ask(2147483647d).toOption.get.request.maxTokens, Int.MaxValue)
      assertEquals(ask(2147483648d).left.toOption.get.message, s"'$name' must be a whole number from 1 to 2147483647")
  }

  test("the listener starts at the standalone JSON depth and can lower it") {
    val limits = ServingLimits.resolve(64L << 20, Map.empty)
    assertEquals(Preparation.depth, 64)
    assertEquals(limits.jsonDepth, Preparation.depth)
    Preparation.during(limits.copy(jsonDepth = 4), 0) {
      assertEquals(Preparation.depth, 4)
    }
  }

  test("the preparation pool fits the advertised samples or prompt units") {
    val limits = ServingLimits.resolve(64L << 20, Map("SCALLAMA_SERVE_POST_PERMITS" -> "1",
      "SCALLAMA_SERVE_PREPARATION_BYTES" -> "65536", "SCALLAMA_SERVE_PROMPT_UNITS" -> "8192"))
    assertEquals(limits.pixels, 4096L)
    assertEquals(limits.samples, 4096L)
    Preparation.during(limits, 8) {
      assertEquals(Preparation.soundLimit(Long.MaxValue), 4095L)
      assert(Preparation.reserveSound(4095).isRight)
      assertEquals(Preparation.current.get.available, 8L)
      assert(Preparation.prompt(1L).isRight)
      assertEquals(Preparation.current.get.available, 0L)
    }
  }

  test("handover counts the sampled token and its alternative with their text and bytes") {
    val other = Alternative(2, "é", Array[Byte](2, 3), -1.0)
    val token = TokenLogProb(1, "a", Array[Byte](1), -0.1, Seq(other))
    assertEquals(ResponsePart.Text(SampledText("a"), Seq(token)).bytes, 473L)
  }

  test("both event writers charge 70 bytes for three UTF-16 units in one piece") {
    val writers = Seq(MessagesEvents.Writer(MessagesEvents.Reply("test", None, 0)), ResponsesEvents.Writer(ResponsesEvents.Reply("test"), Map.empty))
    for writer <- writers do
      val memory = ResponseMemory(_ <= 70)
      ResponseMemory.scope.withValue(memory) {
        writer.piece(ResponseEvent.Content("abc"), _ => ())
        intercept[ResponseMemory.Exceeded](memory.charge(1))
      }
  }

  test("call and item IDs carry 24 hex digits after the protocol prefix") {
    def first(writer: AnswerStream.WholeWriter): ujson.Value =
      val sent = scala.collection.mutable.ArrayBuffer.empty[ujson.Value]
      writer.piece(ResponseEvent.CallStart("lookup"), data => sent += ujson.read(data))
      sent.head
    val message = first(MessagesEvents.Writer(MessagesEvents.Reply("test", None, 0)))
    val response = first(ResponsesEvents.Writer(ResponsesEvents.Reply("test"), Map.empty))
    assert(ChatEvents.toolCallJson("lookup", "{}")("id").str.matches("call_[0-9a-f]{24}"))
    assert(message("content_block")("id").str.matches("toolu_[0-9a-f]{24}"))
    assert(response("item")("id").str.matches("fc_[0-9a-f]{24}"))
    assert(response("item")("call_id").str.matches("call_[0-9a-f]{24}"))
  }

  test("the response estimate includes the model name and every key and value of a score legend") {
    assertEquals(ResponseMemory.envelopeBytes(3), 4192L)
    val body = ujson.read("""{"state":null,"questions":{"x":{"type":"score","criteria":[{"a":["bc",1]},"d"]}}}""")
    assertEquals(DecisionMemory.bytes(DecisionRequest.parse(body).toOption.get), 6080L)
  }
