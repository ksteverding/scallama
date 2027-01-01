package scallama.cuda

import java.nio.file.{Files, Path}
import scala.concurrent.duration.*
import scala.util.Using
import scallama.{CardSuite, Fixtures, PredictionDifference}
import scallama.backend.{Backend, CpuBackend, ExpertLoad, KvCacheType, StartProgress}
import scallama.gguf.GgufFile
import scallama.model.{Input, ModelConfig, ModelStore, Transformer}
import scallama.sampling.Sampler

/** The processor and both device paths read the recorded IDs even after a near tie. */
class GptOssLogitsSuite extends CardSuite:
  override val cardLimit = 90.minutes

  test("four fixed prompts and every generated prefix agree with the processor") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val name = sys.env.getOrElse("SCALLAMA_TEST_GPT_OSS", "gpt-oss:20b")
    val path = ModelStore.resolve(name).toOption
    assume(path.isDefined, s"$name is not installed")
    val fixture = ujson.read(Files.readString(Path.of("tools/measure/fixtures/gpt-oss-20b-cpu.json")))
    val cases = fixture("cases").arr.toVector
    val recorded = path.get.getFileName.toString == "sha256-" + fixture("gguf_sha256").str
    if !recorded then println(s"$name has no matching weight digest in its filename, skipping the FP64 YaRN comparison")
    Using.resource(GgufFile.open(path.get)) { file =>
      def run(b: Backend, reference: Boolean) =
        val model = Transformer(b, file, maxBatch = 128)
        model.calibrate(1, 256)
        val placement = b.prefetchAtLoad(0L)
        for wanted <- sys.env.get("SCALLAMA_TEST_EXPERT_PLACEMENT") if b.name != "cpu" do
          val used = placement.collect {
            case ExpertLoad.Fill(_) => "resident"
            case ExpertLoad.Hybrid(_) => "partial"
          }
          assertEquals(used, Some(wanted), clues(placement))
        if reference && recorded then checkYarn(model, b.name)
        for probe <- cases yield
          def ids(key: String) = probe(key).arr.map(_.num.toInt).toArray
          val session = model.newSession(256)
          val sampled = ids("scallama_ids")
          val next = if probe("scallama_stop") == ujson.Null then sampled.dropRight(1) else sampled
          try
            val first = session.eval(Input.tokens(ids("prompt_ids"))).clone()
            first +: next.toVector.map(id => session.eval(Array(Input.token(id))).clone())
          finally session.release()
      val expected = Using.resource(CpuBackend.forModel(ModelConfig.fromGguf(file).architecture, file.tensors.values, KvCacheType.Native, StartProgress.Silent))(run(_, reference = true))
      val failures = for exact <- Seq(true, false) yield
        val actual = Using.resource(CudaBackend(exact = exact))(run(_, reference = exact))
        for
          ((ref, got), i) <- expected.zip(actual).zipWithIndex
          label = s"$name ${cases(i)("case").str} exact=$exact"
          diffs = ref.zip(got).map((a, b) => PredictionDifference(a, b))
          _ = println(PredictionDifference.report(label, diffs))
          (diff, step) <- diffs.zipWithIndex
          ok = if exact then
            Sampler.topLogProbs(ref(step), 5).zip(Sampler.topLogProbs(got(step), 5)).forall {
              case ((id, p), (other, q)) => id == other && math.abs(p - q) <= 0.02
            } && diff.accepted
          else diff.acceptedWithExperts
          if !ok
        yield s"$label token ${step + 1}: $diff"
      assert(failures.flatten.isEmpty, failures.flatten.mkString("\n"))
    }
  }

  /** Both backends share YaRN. Rounding the endpoints moves the top log probability from -0.289 to -0.051.
    * The reference uses independent FP64 attention and expert products (docs/model-validation.md).
    */
  private def checkYarn(model: Transformer, backend: String): Unit =
    val cycle = Array(118150, 59602, 21689, 12884, 23273, 290, 48724, 2910, 20608, 111163,
      15095, 6018, 34855, 33426, 19458, 13655, 3704, 8253, 13727, 10263)
    val ids = Array(12038, 220, 34688, 4129, 25) ++ Array.tabulate(106)(i => cycle(i % cycle.length))
    val session = model.newSession(256)
    try
      val actual = Sampler.topLogProbs(session.eval(Input.tokens(ids)), 3)
      val expected = Seq(48724 -> -0.288515, 279 -> -2.933411, 39077 -> -3.723770)
      println(s"$backend YaRN log probabilities against FP64: $actual")
      assertEquals(actual.map(_._1), expected.map(_._1))
      for ((_, p), (_, q)) <- actual.zip(expected) do assertEqualsDouble(p, q, 0.02)
    finally session.release()
