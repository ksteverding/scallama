package scallama.cuda

import scallama.{CardSuite, Device, Engine, EngineOptions, Fixtures, PredictionDifference, Prompt}
import java.nio.file.{Files, Path}
import scala.concurrent.duration.*
import scala.io.Source
import scala.util.Using

/** A tuned Qwen4 whose file leaves the n-gram table out, with the table named beside it
  * (`--ngram-table`). The files are looked for in the cache under the names their publisher
  * gave them. `qwen4/tune-reference.json` holds the first-token scores a reference
  * implementation gave on the processor for the tuned file with the publisher's Q8_0 table
  * (docs/model-validation.md).
  */
class Qwen4TuneSuite extends CardSuite:
  override val cardLimit = 20.minutes

  private val cache = Path.of(sys.env.getOrElse("XDG_CACHE_HOME", s"${sys.props("user.home")}/.cache"), "scallama", "models")
  private val tune  = cache.resolve("Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF-Q4_K_M.gguf")
  private val table = cache.resolve("Qwen4-35B-A3B-PLE-Q8_0.gguf")
  private lazy val reference =
    ujson.read(Using.resource(Source.fromResource("qwen4/tune-reference.json"))(_.mkString)).obj.toSeq.map { (name, row) =>
      (name, row("text").str, row("top").arr.toSeq.map(pair => pair(0).num.toInt -> pair(1).num))
    }

  // The reference's own two runs of a Q4_K_M Qwen4, on the card and on the processor, differ
  // by up to 0.5 in a first-token score, since a router at a near tie takes another expert.
  private val ReferenceSpread = 0.5

  private def scores(table: String, exact: Boolean): Seq[Array[Float]] =
    Using.resource(Engine.load(tune.toString, EngineOptions(device = Device.Cuda, contextSize = 1024, exact = exact, ngramTable = Some(table)))) { engine =>
      val n = engine.config.vocabSize
      reference.map { (_, text, _) =>
        val values = Array.fill(n)(Float.NaN)
        for (id, logProb) <- engine.nextTokenLogProbs(Prompt.Raw(text), n).fold(e => throw AssertionError(e.toString), identity) do values(id) = logProb.toFloat
        values
      }
    }

  test("a tuned Qwen4 without its n-gram table says which option names one") {
    assume(Files.isRegularFile(tune), "requires the tuned Qwen4 file")
    val error = intercept[Exception](Engine.load(tune.toString, EngineOptions(device = Device.Cpu, contextSize = 256)).close())
    assert(error.getMessage.contains("--ngram-table"), clues(error.getMessage))
  }

  for (label, source) <- Seq[(String, () => String)]("the table its publisher names" -> (() => table.toString), "the table of the model it was tuned from" -> (() => Fixtures.Qwen4)) do
    test(s"a tuned Qwen4 with $label predicts as the reference does, and fast as exact") {
      assume(Fixtures.hasCuda && Files.isRegularFile(tune) && Files.isRegularFile(table) && Fixtures.qwen4Model.isDefined, "requires CUDA, the tuned Qwen4, its table and the original model")
      val (exact, fast) = (scores(source(), exact = true), scores(source(), exact = false))
      for (((name, _, top), precise), quick) <- reference.zip(exact).zip(fast) do
        for (id, score) <- top.take(2) do assertEqualsDouble(precise(id).toDouble, score, ReferenceSpread, clues(name, id))
        assert(top.take(2).map(_._1).contains(precise.indices.maxBy(precise(_))), clues(name, top))
        val difference = PredictionDifference(precise, quick)
        assert(difference.acceptedWithExperts, clues(name, difference))
    }
