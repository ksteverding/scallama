package scallama.cuda

import java.nio.file.{Files, Path}
import scala.concurrent.duration.*
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scallama.{Bench, CardSuite, Fixtures, PredictionDifference}
import scallama.backend.{Backend, CpuBackend, ExpertLoad, KvCacheType, StartProgress}
import scallama.gguf.GgufFile
import scallama.model.{DenseRequest, Input, ModelConfig, Transformer}
import scallama.pull.Digest
import scallama.sampling.Sampler
import scallama.tokenizer.{Lfm2MoeFiles, Tokenizer}

/** LFM2.5 on real weights. Each extra prefix comes from tools/reference/logits.py --fixture. */
class Lfm2MoeLogitsSuite extends CardSuite:
  override val cardLimit = 90.minutes

  private final case class Prefix(ids: Array[Int], top: Seq[(Int, Double)])

  // Recorded FP64 prefixes of the publisher's 8B Q4_K_M file. Both lengths include BOS (6 and 66).
  private val publisher = "4923ec14f06b968b74d663e5949867d2d9c3bf13a20b8be1a9f9af39989b2bb0"
  private val recorded = Seq(
    Prefix(Array(124894, 597, 5205, 302, 3980, 355), Seq(278 -> -1.247389461, 4741 -> -1.352610998, 513 -> -2.747445599)),
    Prefix(Array(124894, 597, 52593, 302, 278, 2230, 4386, 452, 4158, 296, 229, 11470, 26, 20, 902, 40061, 487, 278, 5549, 3801, 310, 4412, 8469, 20,
      26139, 309, 19752, 4170, 22, 1389, 1703, 6283, 1278, 851, 32041, 34218, 665, 3021, 22, 5150, 278, 7507, 6592, 851, 3081, 20, 278, 1382,
      3071, 2449, 22933, 374, 278, 2110, 12045, 20, 309, 278, 40061, 6213, 310, 278, 860, 2489, 296, 278),
      Seq(5754 -> -0.878095335, 8667 -> -1.433380410, 5549 -> -1.903068148)),
  )

  private def path(size: String): Path =
    val available = Lfm2MoeFiles.resolve(size)
    assume(available.isDefined, s"requires target/lfm2.5-$size.gguf")
    available.get

  private def prefixes(size: String, model: Path): Seq[Prefix] =
    val glob = s"lfm2.5-$size-fp64*.json"
    val files = Using.resource(Files.newDirectoryStream(Path.of("target"), glob))(_.iterator().asScala.toList.sortBy(_.toString))
    lazy val digest = Digest.of(model).text.stripPrefix("sha256:")
    val local = files.map { file =>
      val data = ujson.read(Files.readString(file))
      assertEquals(data("gguf_sha256").str, digest, clues(file))
      val ids = data("ids").arr.map(_.num.toInt).toArray
      val top = data("top").arr.map(pair => pair(0).num.toInt -> pair(1).num).toSeq
      assert(ids.nonEmpty && top.length == 3, clues(file))
      Prefix(ids, top)
    }
    val known = if size == "8b" && digest == publisher then recorded else Nil
    val cases = known ++ local
    assert(cases.nonEmpty, s"requires FP64 prefixes in target/$glob for this GGUF")
    cases

  private def check(file: GgufFile, backend: Backend, cases: Seq[Prefix], context: Int): Unit =
    val model = Transformer(backend, file, maxBatch = 64, positions = context)
    Using.resource(model.newSession(context)) { session =>
      backend.prefetch(0L)
      backend.servingReady()
      for Prefix(ids, expected) <- cases do
        assertEquals(session.truncate(0), 0)
        val actual = Sampler.topLogProbs(session.eval(Input.tokens(ids)), expected.size)
        val gap = actual.head._2 - actual(1)._2
        println(s"${file.path.getFileName} ${backend.name} after ${ids.length} IDs, top $actual, gap $gap")
        assertEquals(actual.map(_._1), expected.map(_._1), clues(expected, actual))
        for ((_, p), (_, q)) <- actual.zip(expected) do assertEqualsDouble(p, q, 0.0002, clues(expected, actual))
    }

  for size <- Seq("8b", "24b") do
    val name = s"lfm2.5:$size"
    lazy val cases = prefixes(size, path(size))
    for (label, cuda) <- Seq("the mapped processor" -> false, "exact CUDA" -> true) do
      test(s"$name agrees with the FP64 pass on $label"):
        assume(!cuda || Fixtures.hasCuda, "requires CUDA")
        val context = cases.map(_.ids.length).max.max(256)
        Using.resource(GgufFile.open(path(size))) { file =>
          val config = ModelConfig.fromGguf(file)
          if cuda then
            val request = DenseRequest(file, config, 64, context, 1)
            Using.resource(CudaBackend(exact = true, dense = Some(request)))(check(file, _, cases, context))
          else
            Using.resource(CpuBackend.forModel(config.architecture, file.tensors.values, KvCacheType.Native, StartProgress.Silent)) { cpu =>
              assert(cpu.weight(file.tensor("blk.0.ffn_gate.weight")).stored.isDefined)
              check(file, cpu, cases, context)
            }
        }

    test(s"$name with a partial expert pool serves a prompt and three more tokens at both precisions"):
      assume(Fixtures.hasCuda, "requires CUDA")
      Using.resource(GgufFile.open(path(size))) { file =>
        val tokenizer = Tokenizer.fromGguf(file)
        val ids = tokenizer.bos.toArray ++ tokenizer.encode("The old harbour was quiet at dawn. Above the rooftops, the stars faded one by one.")
        val parts = ids.dropRight(3) +: ids.takeRight(3).toSeq.map(id => Array(id))
        val request = DenseRequest(file, ModelConfig.fromGguf(file), 64, 256, 1)
        val bytes = file.tensors.valuesIterator.filter(_.name.endsWith("_exps.weight")).map(_.data.byteSize()).sum
        def run(exact: Boolean) =
          Using.resource(CudaBackend(exact = exact, dense = Some(request), expertCacheBytes = Some(bytes / 8), expertFiles = Seq(file))) { gpu =>
            assertEquals(gpu.setup.kernels.wideExperts, !exact)
            val model = Transformer(gpu, file, maxBatch = 64, positions = 256)
            val sets = gpu.setup.expertStore.fresh
            model.calibrate(1, 256)
            Using.resource(model.newSession(256)) { session =>
              val placement = gpu.prefetchAtLoad(0L)
              assert(placement.exists { case ExpertLoad.Hybrid(line) => exact || line.contains("Float32"); case _ => false }, clues(placement))
              gpu.servingReady()
              if !exact && !gpu.setup.driver.integrated then assert(gpu.setup.expertStore.pinning.get().isDefined)
              val logits = parts.map(part => session.eval(Input.tokens(part)).clone())
              val use = gpu.expertCache.get
              val pinned = sets.count(_.isPinned)
              println(s"$name exact=$exact $placement $use pinned layers=$pinned")
              assert(use.cachedBytes > 0 && use.cachedBytes < use.totalBytes && use.cachedBytes <= bytes / 8, clues(use))
              if exact then assert(use.cpuUses == 0 && use.streamedUses > 0 && use.uploadedBytes > 0, clues(use))
              else assert(use.residentUses > 0 && use.cpuUses + use.streamedUses > 0, clues(use))
              logits
            }
          }
        val differences = run(true).zip(run(false)).map((a, b) => PredictionDifference(a, b))
        assert(differences.forall(_.acceptedWithExperts), clues(differences))
      }

    test(s"fast $name agrees with exact CUDA within the expert bound on benchmark and release prompts"):
      assume(Fixtures.hasCuda, "requires CUDA")
      val texts = for n <- Seq(16, 64, 256); seed <- 1 to 8 yield s"$n words, $seed" -> Bench.request(n, seed, 1).prompt
      val prompts = texts ++ PredictionDifference.promptsFor(name)
      val diffs = PredictionDifference.cuda(path(size).toString, prompts.map(_._2))
      val report = PredictionDifference.report(name, diffs)
      println(report)
      assert(diffs.forall(_.acceptedWithExperts), clues(report, prompts.map(_._1).zip(diffs)))
