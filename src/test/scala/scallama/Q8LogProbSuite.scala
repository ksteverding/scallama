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
    val countries = Seq("Japan", "India", "France", "Spain", "Canada", "Italy", "Germany", "Brazil", "Egypt", "Norway",
      "Peru", "Kenya", "Poland", "Greece", "Turkey", "Mexico", "China", "Portugal", "Sweden", "Austria")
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
    // One prompt says little: products with 8-bit inputs turn a last-bit difference into another rounding of
    // every later layer. On an RTX A4000 one unit in the last place of the heads' scale moved the difference of
    // the likeliest token's log probability for Japan from 0.04 to 0.23. An RTX PRO 4000 (Blackwell) computes that
    // scale one unit apart from older cards for a tenth of the heads, and has 0.27. The mean over these prompts
    // holds still: 0.012 to 0.024 on an RTX A4000, an RTX 4080 and an RTX PRO 4000 with one warp to a row, two, or
    // the measured routes. Without the transform of keys and queries it is 0.21 to 0.25.
    val kl = pairs.map((p, q) => p.indices.iterator.map(i => math.exp(p(i)) * (p(i) - q(i))).sum)
    assert(kl.sum / kl.size < 0.05, clues(countries.zip(kl)))
  }
