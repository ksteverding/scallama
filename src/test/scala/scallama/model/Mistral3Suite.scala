package scallama.model

import scallama.{Fixtures, MadeUpGguf}
import scallama.MadeUpGguf.Meta
import scallama.backend.{AttentionTemperature, CpuBackend, RopePairing, Span}
import scala.util.Using

class Mistral3Suite extends munit.FunSuite:
  import Mistral3Fixture.*

  test("a mistral3 file reads YaRN and the attention temperature scale") {
    withModel { file =>
      val config = ModelConfig.fromGguf(file)
      assertEquals(config.architecture, Architecture.Mistral3)
      assertEquals(config.architecture.ropePairing, RopePairing.Adjacent)
      assertEquals((config.dim, config.heads, config.layers, config.vocabSize), (dim, heads, layers, vocab))
      assertEquals((config.attention(0).headDim, config.attention(0).kvHeads), (headDim, kvHeads))
      assertEquals(config.attentionTemperature, Some(AttentionTemperature(temperatureScale, originalContext)))
      assertEqualsDouble(config.yarn.get.concentration, 1.0, 1e-12)
      assertEqualsFloat(config.queryKeyScale, config.attentionScale, 1e-6f)
      assertEqualsFloat(config.attentionScale, 1f / Math.sqrt(headDim.toDouble).toFloat, 1e-6f)
      assert(config.cutsRows && config.allowsSharedKv)
    }
  }

  test("the temperature factor is one inside the original context and grows by the logarithm after it") {
    val temperature = AttentionTemperature(0.1f, 4)
    for position <- 0 until 4 do assertEquals(temperature.at(position), 1f)
    assertEqualsDouble(temperature.at(4), 1.0 + 0.1 * Math.log(2.0), 1e-6)
    assertEqualsDouble(temperature.at(8), 1.0 + 0.1 * Math.log(3.0), 1e-6)
    assertEqualsDouble(temperature.at(12), 1.0 + 0.1 * Math.log(4.0), 1e-6)
    assert(!temperature.changes(Span(0, 4, 0)) && temperature.changes(Span(0, 5, 0)) && temperature.changes(Span(0, 1, 4)))
  }

  test("a temperature scale of zero or a missing key is off, and a missing original context is refused") {
    def config(more: (String, Meta)*): ModelConfig =
      val metadata = Mistral3Fixture.metadata.filterNot(_._1 == "mistral3.attention.temperature_scale")
      MadeUpGguf.withFile(metadata ++ more, Mistral3Fixture.tensors)(ModelConfig.fromGguf)
    assertEquals(config().attentionTemperature, None)
    assertEquals(config("mistral3.attention.temperature_scale" -> Meta.Real(0f)).attentionTemperature, None)
    assertEquals(config("mistral3.attention.temperature_scale" -> Meta.Real(temperatureScale)).attentionTemperature,
      Some(AttentionTemperature(temperatureScale, originalContext)))
    val missingContext = Mistral3Fixture.metadata.filterNot(_._1.startsWith("mistral3.rope.scaling.original_context_length"))
    val error = intercept[Exception] {
      MadeUpGguf.withFile(missingContext, Mistral3Fixture.tensors)(ModelConfig.fromGguf)
    }
    assert(error.getMessage.contains("original_context_length") || error.getMessage.contains("attention.temperature_scale"), error.getMessage)
  }

  test("a mistral3 file with attention.causal=false is refused by a sentence") {
    val metadata = Mistral3Fixture.metadata :+ ("mistral3.attention.causal" -> Meta.Bool(false))
    val error = intercept[IllegalArgumentException] {
      MadeUpGguf.withFile(metadata, Mistral3Fixture.tensors)(ModelConfig.fromGguf)
    }
    assert(error.getMessage.contains("mistral3") && error.getMessage.contains("attention.causal") && error.getMessage.contains("does not run"), error.getMessage)
  }

  test("the query scale is read under rope.scaling_beta too, and conflicting names are refused") {
    def config(more: (String, Meta)*): ModelConfig =
      val metadata = Mistral3Fixture.metadata.filterNot(_._1 == "mistral3.attention.temperature_scale")
      MadeUpGguf.withFile(metadata ++ more, Mistral3Fixture.tensors)(ModelConfig.fromGguf)
    assertEquals(config("mistral3.rope.scaling_beta" -> Meta.Real(temperatureScale)).attentionTemperature,
      Some(AttentionTemperature(temperatureScale, originalContext)))
    assertEquals(config("mistral3.rope.scaling_beta" -> Meta.Real(0f)).attentionTemperature, None)
    val both = Mistral3Fixture.metadata :+ ("mistral3.rope.scaling_beta" -> Meta.Real(temperatureScale))
    assertEquals(MadeUpGguf.withFile(both, Mistral3Fixture.tensors)(ModelConfig.fromGguf).attentionTemperature,
      Some(AttentionTemperature(temperatureScale, originalContext)))
    val conflict = Mistral3Fixture.metadata :+ ("mistral3.rope.scaling_beta" -> Meta.Real(temperatureScale * 2))
    val error = intercept[IllegalArgumentException] {
      MadeUpGguf.withFile(conflict, Mistral3Fixture.tensors)(ModelConfig.fromGguf)
    }
    assert(error.getMessage.contains("rope.scaling_beta") && error.getMessage.contains("attention.temperature_scale"), error.getMessage)
  }

  test("a llama file with the same vocabulary stays a llama model without the query scale") {
    val metadata = MadeUpGguf.decoderMetadata("llama", dim = dim, layers = layers,
      "llama.attention.head_count" -> Meta.Num(heads),
      "llama.attention.head_count_kv" -> Meta.Num(kvHeads),
      "llama.attention.key_length" -> Meta.Num(headDim),
      "llama.rope.freq_base" -> Meta.Real(base),
      "llama.attention.temperature_scale" -> Meta.Real(temperatureScale),
      "llama.context_length" -> Meta.Num(16),
      "llama.attention.layer_norm_rms_epsilon" -> Meta.Real(eps),
    )
    MadeUpGguf.withFile(metadata, Mistral3Fixture.tensors) { file =>
      val config = ModelConfig.fromGguf(file)
      assertEquals(config.architecture, Architecture.Llama)
      assertEquals(config.attentionTemperature, None)
      assertEquals(config.yarn, None)
    }
  }

  test("the processor computes the made-up mistral3 model like the slow reference, past the original context") {
    val tokens = Seq(1, 3, 0, 5, 2, 7, 4, 6, 1)
    val betaSpelled = Mistral3Fixture.metadata.map {
      case ("mistral3.attention.temperature_scale", value) => "mistral3.rope.scaling_beta" -> value
      case other => other
    }
    for metadata <- Seq(Mistral3Fixture.metadata, betaSpelled) do
      MadeUpGguf.withFile(metadata, Mistral3Fixture.tensors) { file =>
        Using.resource(CpuBackend()) { cpu =>
          val model = Transformer(cpu, file, maxBatch = 16)
          Using.resource(model.newSession(tokens.length + 4)) { session =>
            val actual = session.evalEach(tokens.toArray)
            val expected = referenceLogits(tokens)
            assertEquals(actual.length, expected.length)
            for (got, want) <- actual.zip(expected) do
              val error = Fixtures.relativeError(got, want.map(_.toFloat))
              assert(error < 1e-4, f"relative error $error")
          }
        }
      }
  }

  test("a sequence that goes on past what is held of it scales by its true positions") {
    val error = Using.resource(CpuBackend())(goingOnError)
    assert(error < 1e-4, f"relative error $error")
  }

  test("a pass of two mistral3 requests scales each query by its own position") {
    val first = Seq(1, 3, 0, 5, 2, 7, 4, 6, 1)
    val second = Seq(4, 2, 6, 0)
    withModel { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 16)
        Using.resources(model.newSession(32), model.newSession(32)) { (a, b) =>
          a.eval(Input.tokens(first.take(5).toArray))
          b.eval(Input.tokens(second.take(1).toArray))
          val got = model.evalTogether(Seq(
            a -> Input.tokens(first.drop(5).toArray),
            b -> Input.tokens(second.drop(1).toArray),
          ))
          assert(Fixtures.relativeError(got(0), referenceLogits(first).last.map(_.toFloat)) < 1e-4)
          assert(Fixtures.relativeError(got(1), referenceLogits(second).last.map(_.toFloat)) < 1e-4)
        }
      }
    }
  }
