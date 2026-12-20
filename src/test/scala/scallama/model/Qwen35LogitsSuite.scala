package scallama.model

import scala.concurrent.duration.*
import scala.util.Using
import scallama.Fixtures
import scallama.backend.{Backend, CpuBackend}
import scallama.cuda.CudaBackend
import scallama.gguf.GgufFile
import scallama.sampling.Sampler

/** The same prediction after a whole pass and after resuming a sequence.
  * The reference uses a single FP64 update per token, see docs/model-validation.md.
  */
class Qwen35LogitsSuite extends munit.FunSuite:
  override val munitTimeout = 5.minutes

  private val ids = Array(
    21003, 220, 18, 25, 1654, 13159, 4560, 22561, 4560, 8028, 22561, 8028, 6561, 54517, 3712, 13759, 22561,
    4560, 14367, 2981, 22561, 13245, 6321, 54517, 13245, 1654, 12050, 8028, 6321, 14367, 13159, 13245, 6321, 3136,
    13245, 13159, 13159, 3136, 4560, 22561, 3136, 2981, 2981, 4560, 32469, 12050, 13245, 1654, 3136, 4560, 6321,
    4560, 12050, 13759, 13159, 13159, 8028, 2981, 32469, 13759, 1654, 13245, 6321, 4560, 13759, 2981, 32469, 13759,
  )
  private val expected = Seq(1654 -> -1.1950933, 13159 -> -1.9328229, 13245 -> -2.4189999)

  private def check(backend: => Backend, tolerance: Double): Unit =
    val path = ModelStore.resolve("qwen3.5:0.8b").toOption
    val digest = "sha256-889ea3b9143cdc32146c7d530ce5f3d452ec18069086f6f4167ce9ae72a9691f"
    assume(path.exists(_.getFileName.toString == digest), "requires the recorded Qwen3.5 0.8B GGUF")
    Using.resource(GgufFile.open(path.get)) { file =>
      Using.resource(backend) { device =>
        val model = Transformer(device, file, maxBatch = ids.length)
        // The CUDA chunk is 64 rows. Exercise a partial tail, carrying
        // state out of a complete chunk, and only short passes.
        for split <- Seq(0, 64, 37) do Using.resource(model.newSession(ids.length)) { session =>
          if split > 0 then session.eval(Input.tokens(ids.take(split))): Unit
          val logits = session.eval(Input.tokens(ids.drop(split)))
          val actual = Sampler.topLogProbs(logits, expected.size)
          assertEquals(actual.map(_._1), expected.map(_._1), clues(split, actual))
          for ((_, p), (_, q)) <- actual.zip(expected) do assertEqualsDouble(p, q, tolerance, clues(split, actual))
        }
      }
    }

  test("Qwen3.5 with sequential updates on the CPU agrees with FP64") {
    check(CpuBackend(), 0.0002)
  }

  test("Qwen3.5 with sequential updates on CUDA agrees with FP64") {
    assume(Fixtures.hasCuda, "requires CUDA")
    check(CudaBackend(exact = true), 0.0002)
  }

  test("Qwen3.5 with fast CUDA products keeps the three leading tokens in order") {
    assume(Fixtures.hasCuda, "requires CUDA")
    check(CudaBackend(), 0.15)
  }
