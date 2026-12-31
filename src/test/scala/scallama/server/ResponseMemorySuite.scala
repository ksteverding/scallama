package scallama.server

import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.{CountDownLatch, Executors, TimeUnit}
import scala.util.Using
import scallama.{Device, Engine, EngineOptions, ServingLimits, WorkQueue, withValue}
import scallama.model.SlidingWindowFixture

class ResponseMemorySuite extends munit.FunSuite:
  test("the worker and stream writer both count towards the response limit") {
    val limit = 64L << 10
    val reserving = CountDownLatch(2)
    val claim = scallama.ResponseMemory { bytes =>
      if bytes <= limit then
        // Let both charges read the old count if they can. A serial writer needs only one reservation.
        reserving.countDown()
        reserving.await(500, TimeUnit.MILLISECONDS): Unit
      bytes <= limit
    }
    Using.resource(Executors.newVirtualThreadPerTaskExecutor()) { threads =>
      val charges = Vector.fill(2)(threads.submit((() => claim.charge(limit / 2)): Runnable))
      charges.foreach(_.get(5, TimeUnit.SECONDS))
    }
    intercept[scallama.ResponseMemory.Exceeded](claim.charge(1))
  }

  test("a whole result exceeding its claim stops before rendering and releases the budget") {
    SlidingWindowFixture.modelFile(42, everywhere = true, assistant = true, constantOutput = true, eos = 16, firstToken = "x" * 8192) { file =>
      Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu))) { engine =>
        val limits = engine.servingLimits.copy(responseBytes = 8192)
        val ingress = HttpIngress(limits)
        val routes = OpenAiRoutes(engine, None, ingress, WorkQueue(limits))
        val body = """{"prompt":"b","temperature":0,"max_tokens":6}""".getBytes(UTF_8)
        val out = ByteArrayOutputStream()
        val ex = HttpIngressSuite.Exchange("/v1/completions", ByteArrayInputStream(body), out)
        routes.route(ex)
        assertEquals(ex.status, 413)
        assertEquals(ujson.read(out.toByteArray)("error")("code").str, "response_too_large")
        ingress.memory.during(r => assert(r.reserve(8192)(_ => HttpError.invalid("leaked")).isRight))
      }
    }
  }

  test("a response memory claim that runs out while the Messages writer collects ends as 413") {
    import scallama.{CompletionRequest, CompletionResult, FinishReason, Prompt}
    import scallama.tokenizer.{ChatTemplate, ResponseReader}
    val claim = scallama.ResponseMemory(_ => false)
    val request = CompletionRequest(Prompt.Chat(Nil))
    val reader = (chat: Prompt.Chat) => ResponseReader(ChatTemplate.Qwen3, chat.thinking, chat.tools)
    val result = CompletionResult("hello", FinishReason.Stop, 10, 0, 1, 0, 0)
    val refusal = scallama.ResponseMemory.scope.withValue(claim) {
      AnswerStream.answer(MessagesEvents.Writer(MessagesEvents.Reply("test", None, 0)), request, reader)(_ => Right(result))
    }.left.toOption
    assertEquals(refusal.map(_.status), Some(413))
    assertEquals(refusal.map(_.code), Some("response_too_large"))
  }

  test("a response memory claim that runs out while the Responses writer collects calls ends as 413") {
    import scallama.{CompletionRequest, CompletionResult, FinishReason, Prompt}
    import scallama.tokenizer.{ChatTemplate, ResponseReader}
    val claim = scallama.ResponseMemory(_ => false)
    val name = "get_weather"
    val offered = Seq[ujson.Value](ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name)))
    val request = CompletionRequest(Prompt.Chat(Nil, tools = offered))
    val reader = (chat: Prompt.Chat) => ResponseReader(ChatTemplate.Llama3, chat.thinking, chat.tools)
    val call = """{"parameters": {"city": "Paris"}, "name": "get_weather"}"""
    val result = CompletionResult(call, FinishReason.Stop, 10, 0, 1, 0, 0)
    val refusal = scallama.ResponseMemory.scope.withValue(claim) {
      AnswerStream.answer(ResponsesEvents.Writer(ResponsesEvents.Reply("test"), Map(name -> ResponsesTools.Tool.Function(name, None))),
        request, reader)(_ => Right(result))
    }.left.toOption
    assertEquals(refusal.map(_.status), Some(413))
    assertEquals(refusal.map(_.code), Some("response_too_large"))
  }

  test("aggregate handover storage counts the ring arrays as well as the payload allowance") {
    val heap = 128L << 10
    val overrides = Map("SCALLAMA_SERVE_POST_PERMITS" -> "2", "SCALLAMA_SERVE_HANDOVER_BYTES" -> (heap / 2).toString)
    assert(intercept[IllegalArgumentException](ServingLimits.resolve(heap, overrides)).getMessage.contains("HANDOVER"))
  }

  test("decision reply memory depends on the answers even when state is large") {
    import scallama.decision.DecisionRequest
    val questions = ujson.Obj("answer" -> ujson.Obj("type" -> "noul"))
    def estimate(state: String) =
      DecisionMemory.bytes(DecisionRequest.parse(ujson.Obj("state" -> state, "questions" -> questions)).toOption.get)
    assertEquals(estimate("b" * 65536), estimate("b"))
    // And it is a charge: something for one question, and that again for a second (its name a letter shorter).
    val two = DecisionMemory.bytes(DecisionRequest.parse(ujson.Obj("state" -> "b",
      "questions" -> ujson.Obj("answer" -> ujson.Obj("type" -> "noul"), "other" -> ujson.Obj("type" -> "noul")))).toOption.get)
    assert(estimate("b") > 0)
    assertEquals(two, 2 * estimate("b") - 64)
  }

  test("a handover override must fit the vocoder burst and the loaded vocabulary's largest probability record") {
    val variable = "SCALLAMA_SERVE_HANDOVER_BYTES"
    val heap = 64L << 20
    assert(intercept[IllegalArgumentException](ServingLimits.resolve(heap, Map(variable -> "49151"))).getMessage.contains(variable))
    val largeRecord = 2L << 20
    val limits = ServingLimits.resolve(heap, Map.empty, largeRecord)
    assertEquals(limits.handoverBytes, largeRecord)
    assert(intercept[IllegalArgumentException](ServingLimits.resolve(heap, Map(variable -> (largeRecord - 1).toString), largeRecord)).getMessage.contains(variable))
  }
