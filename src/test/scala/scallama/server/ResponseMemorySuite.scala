package scallama.server

import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
import java.nio.charset.StandardCharsets.UTF_8
import scala.util.Using
import scallama.{Device, Engine, EngineOptions, ServingLimits, WorkQueue}
import scallama.model.SlidingWindowFixture

class ResponseMemorySuite extends munit.FunSuite:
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
        ingress.memory.during(r => assert(r.reserve(8192)(_ => Refusal.invalid("leaked")).isRight))
      }
    }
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
