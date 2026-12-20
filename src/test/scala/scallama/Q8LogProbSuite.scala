package scallama

import scallama.Fixtures.ok
import scallama.backend.KvCacheType
import scallama.cuda.CudaBackend
import scallama.gguf.GgufFile
import scallama.model.ModelStore
import scallama.tokenizer.{Message, Role}
import scala.concurrent.duration.*
import scala.util.Using

class Q8LogProbSuite extends munit.FunSuite:
  override val munitTimeout = 5.minutes

  test("Q8 keys preserve the first-token distribution on prompts sensitive to key outliers") {
    val model = "qwen3:0.6b"
    val file = ModelStore.resolve(model)
    assume(file.isRight && Fixtures.hasCuda, "needs qwen3:0.6b and CUDA")
    val countries = Seq("Japan", "India", "France", "Spain", "Canada", "Italy", "Germany", "Brazil")
    def scores(format: KvCacheType): Seq[Array[Double]] =
      // Keep the product and attention routes fixed so calibration cannot move the reference.
      val options = EngineOptions(device = Device.Cuda, contextSize = 512, kvCacheType = format, prefixSharing = Some(false))
      def backend() = CudaBackend(kvCacheType = format, productsBy = Some("rows"), attentionBy = Some("rows"), rowWarps = Some(2), rowTiles = Some(9))
      Using.resource(new Engine(model, GgufFile.open(file.ok), _ => None, None, options, Some(() => backend()))) { engine =>
        countries.map { country =>
          val prompt = Prompt.Chat(Seq(Message(Role.User, s"What is the capital of $country? Answer with one word.")))
          val p = new Array[Double](engine.config.vocabSize)
          val scores = engine.nextTokenLogProbs(prompt, p.length).ok
          assertEquals(scores.size, p.length)
          scores.foreach((id, lp) => p(id) = lp)
          p
        }
      }
    val pairs = scores(KvCacheType.Native).zip(scores(KvCacheType.Q8))
    val (native, q8) = pairs.head
    val winner = native.indices.maxBy(native(_))
    assert(math.abs(native(winner) - q8(winner)) < 0.22, clues(native(winner), q8(winner)))
    val kl = pairs.map((p, q) => p.indices.iterator.map(i => math.exp(p(i)) * (p(i) - q(i))).sum)
    assert(kl.sum / kl.size < 0.05, clues(countries.zip(kl)))
  }
