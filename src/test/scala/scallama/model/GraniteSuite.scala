package scallama.model

import scala.util.Using
import scallama.{CardSuite, Fixtures, MadeUpGguf}
import scallama.MadeUpGguf.Meta
import scallama.backend.{Backend, CpuBackend}
import scallama.cuda.CudaBackend

class GraniteSuite extends CardSuite:
  // One token. Attention copies the first coordinate to the second,
  // then the gated product uses both to write the third. The other
  // seven embeddings include the remaining coordinate vectors.
  private val tensors = MadeUpGguf.denseDecoder(4).map { t =>
    def at(i: Int): Boolean = t.name match
      case "token_embd.weight"        => i < 16 && i % 5 == 0
      case "blk.0.attn_v.weight"      => i == 0
      case "blk.0.attn_output.weight" => i == 4
      case "blk.0.ffn_gate.weight"    => i == 0
      case "blk.0.ffn_up.weight"      => i == 1
      case "blk.0.ffn_down.weight"    => i == 16
      case _                           => t.name.endsWith("norm.weight")
    t.copy(f32 = Seq.tabulate(t.dims.product)(i => if at(i) then 1f else 0f))
  }

  private def metadata(arch: String, scale: Float) =
    MadeUpGguf.decoderMetadata(arch, 4, 1, s"$arch.residual_scale" -> Meta.Real(scale),
      s"$arch.embedding_scale" -> Meta.Real(3f), s"$arch.logit_scale" -> Meta.Real(8f),
      s"$arch.attention.layer_norm_rms_epsilon" -> Meta.Real(1e-5f))

  private def check(backend: Backend): Unit =
    val x = 3.0
    def norm(squares: Double): Double = 1.0 / Math.sqrt(squares / 4 + 1e-5)
    val y = 0.22 * x * norm(x * x)
    val r = norm(x * x + y * y)
    val z = 0.22 * x * r / (1 + Math.exp(-x * r)) * y * r
    val factor = norm(x * x + y * y + z * z) / 8
    val expected = Seq(x, y, z).map(_ * factor).padTo(8, 0.0)
    MadeUpGguf.withFile(metadata("granite", 0.22f), tensors) { file =>
      val model = Transformer(backend, file, maxBatch = 4)
      // Identical values give the same attention result at every row.
      Using.resource(model.newSession(4)) { session =>
        for count <- Seq(1, 3) do
          val logits = session.eval(Array.fill(count)(Input.token(0)))
          assertEquals(logits.length, 8)
          logits.indices.foreach(i => assertEqualsDouble(logits(i), expected(i), 1e-6, clues(i, count)))
      }
    }

  test("Granite scales only the new contribution at both residual additions on CPU") {
    Using.resource(CpuBackend())(check)
  }

  test("Granite scales only the new contribution at both residual additions on CUDA") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(exact = true))(check)
  }

  test("an unsupported or invalid residual scale still fails at load") {
    for (arch, scale) <- Seq("llama" -> 0.22f, "granite" -> Float.NaN, "granite" -> -1f, "granite" -> Float.PositiveInfinity) do
      MadeUpGguf.withFile(metadata(arch, scale), tensors) { file =>
        intercept[IllegalArgumentException](ModelConfig.fromGguf(file))
      }
  }
