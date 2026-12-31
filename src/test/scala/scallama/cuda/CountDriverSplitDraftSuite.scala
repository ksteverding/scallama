package scallama.cuda

import java.nio.file.Path
import scala.concurrent.duration.*
import scala.util.Using
import scallama.{LoadParts, PredictionFixture, Top, argMax}
import scallama.backend.KvCacheType
import scallama.gguf.GgufFile
import scallama.model.{DenseRequest, DeviceNeeds, DraftModel, Input, ModelConfig, PredictionLayer, SlidingWindowFixture, Sources, Transformer}

/** The recording driver supplies fixed logits. The CPU tests check the values of the
  * restored states. Here we can see which kernels ran and when the device was asked for space.
  */
class CountDriverSplitDraftSuite extends munit.FunSuite:
  override val munitTimeout = 4.minutes

  private def record(root: Path, mode: String, vocabulary: Int): List[String] =
    val steps = CountDriverSplitDraftProbe.steps(mode)
    val env = Map("JDK_JAVA_OPTIONS" -> "--add-modules=jdk.incubator.vector",
      "RECORDING_TOP_ROWS" -> "6", "RECORDING_VOCAB" -> vocabulary.toString, "SCALLAMA_TEST_DENSE_ADMISSION" -> "1")
    val trace = CountDriver.walk(root, "scallama.cuda.CountDriverSplitDraftProbe", steps, Seq(mode), extraEnv = env)
    assertEquals(trace.filter(_.startsWith("alloc ")), Nil, mode)
    steps.foreach(label => CountDriver.report(s"$mode $label", CountDriver.calls(trace, label)))
    trace

  test("split prediction keeps plain steps unchanged and checks and rewinds without device allocations") {
    CountDriver.withDriver("count-driver-split-draft") { root =>
      val plain = record(root, "plain", 64)
      val drafted = record(root, "drafted", 64)
      def launches(trace: List[String], label: String) = CountDriver.calls(trace, label).filter(_.startsWith("launch "))
      for label <- List("prompt", "decode", "resume", "rewind", "marks") do
        val expected = launches(plain, label)
        assert(expected.exists(_.startsWith("launch delta_rule_")), label)
        assertEquals(launches(drafted, label), expected, label)
      assertEquals(CountDriver.calls(drafted, "propose").count(_.startsWith("download ")), PredictionLayer.Most)
      val check = launches(drafted, "verify")
      // One of the three layers on the card runs the delta rule, for all three rows together.
      assertEquals(check.count(_.startsWith("launch delta_window_check ")), 1)
      assertEquals(check.count(_.startsWith("launch delta_check_")), 1)
      assertEquals(CountDriver.calls(drafted, "reject").count(_.startsWith("copy ")), 2)
    }
  }

  test("a split target and a separate draft can check two requests and continue without device allocations") {
    CountDriver.withDriver("count-driver-split-shared") { root =>
      val trace = record(root, "shared", SlidingWindowFixture.vocab)
      val read = s"download ${4 * SlidingWindowFixture.vocab}"
      // Only the vocabulary product uses three blocks across the fixture's 17 outputs.
      // Each draft step projects both lanes together. The verifier projects all six rows once.
      val projections = Seq("read pair" -> List(2), "draft pair" -> List(2, 2), "verify pair" -> List(6), "draft again" -> List(2, 2))
      for (label, widths) <- projections do
        val calls = CountDriver.calls(trace, label)
        assertEquals(calls.filter(_.startsWith("launch matmul_f32 3x")), widths.map(n => s"launch matmul_f32 3x${n}x1"), label)
        assertEquals(calls.count(_ == read), widths.sum, label)
    }
  }

object CountDriverSplitDraftProbe:
  private val Batch = 8
  private val Context = 64

  def steps(mode: String): List[String] = mode match
    case "shared" => List("read pair", "draft pair", "verify pair", "draft again")
    case _ =>
      val advance = if mode == "drafted" then List("propose", "verify", "reject") else List("advance")
      List("prompt", "decode") ++ advance ++ List("resume", "rewind", "marks")

  private def step[A](label: String)(work: => A): A =
    println(label)
    val result = work
    println("end")
    result

  private def winner(row: Array[Float] | Top): Int = row match
    case logits: Array[Float] => argMax(logits)
    case _: Top => throw AssertionError("expected full logits")

  private def check(model: Transformer)(layer: PredictionLayer[model.type], session: model.Session, next: Int): Unit =
    val at = session.position
    val proposals = step("propose") {
      layer.follow(session, 1, Some(next))
      val ids = Array.newBuilder[Int]
      layer.draftBatch(Seq(layer.Start(session, 0, next)), PredictionLayer.Most, None) { (_, row) =>
        val id = winner(row)
        ids += id
        Some(id)
      }
      ids.result()
    }
    require(proposals.length == PredictionLayer.Most)
    step("verify") {
      val inputs = Input.tokens(next +: proposals)
      val rows = model.evalTogetherEach(Seq(session -> inputs), Sources.none, Seq(inputs.length), None, () => ())
      require(rows.head.length == inputs.length)
    }
    // Reject both proposals, restoring the state immediately after the mandatory token.
    step("reject")(require(session.truncate(at + 1) == at + 1))

  private def split(request: DenseRequest)(run: (CudaBackend, Transformer) => Unit): Unit =
    val need = DeviceNeeds(request.file, None, request.config, Batch, Context, _ * 4L)
    val forced = DenseRequest.Overrides(forced = Some(3), batches = Some(DenseRequest.Route.CPU))
    Using.resource(CudaBackend(exact = true, kvCacheType = KvCacheType.Native, footprint = Some(need), dense = Some(request.copy(overrides = forced)))) { gpu =>
      val model = Transformer(gpu, request.file, maxBatch = Batch, positions = Context)
      require(model.placement.exists(split => split.count == 3 && split.stage.isEmpty))
      model.calibrate(request.slots, Context)
      run(gpu, model)
    }

  private def slots(model: Transformer, count: Int): Vector[model.Session] =
    LoadParts.slots(model, Context, count, sharing = false) {
      model.newSession(Context, paged = false, first = Context, cuts = false, pages = false)
    }.toVector

  private def run(file: GgufFile, drafted: Boolean): Unit =
    val request = DenseRequest(file, ModelConfig.fromGguf(file), Batch, Context, slots = 1,
      predictionMode = if drafted then DenseRequest.Prediction.Layer else DenseRequest.Prediction.Off)
    split(request) { (gpu, model) =>
      val layer = Option.when(drafted)(PredictionLayer[model.type](model, Context))
      layer.foreach(_.rehearse(Context))
      Using.resource(slots(model, 1).head) { session =>
        gpu.servingReady()
        def decode(token: Int): Int = argMax(session.eval(Array(Input.token(token))))
        val first = step("prompt") {
          val id = argMax(session.eval(Input.tokens(Array.tabulate(Batch)(_ + 1))))
          session.mark()
          id
        }
        val next = step("decode")(decode(first))
        layer match
          case Some(on) => check(model)(on, session, next)
          case None => step("advance")(decode(next)): Unit
        step("resume")(require(decode(9) == 3))
        step("rewind") {
          require(session.truncate(Batch) == Batch)
          require(decode(first) == next)
        }
        step("marks") {
          // Overflow the mark list and drop several marks at once, then fill it again.
          for _ <- 1 to 2 do
            for i <- 1 to Transformer.MaxMarks + 1 do
              require(decode(i) == 3)
              session.mark()
            require(session.truncate(Batch) == Batch)
        }
      }
    }

  private def shared(file: GgufFile, partner: GgufFile): Unit =
    val request = DenseRequest(file, ModelConfig.fromGguf(file), Batch, Context, slots = 2, draft = Some(partner),
      drafting = DenseRequest.Drafting(limit = 2), predictionMode = DenseRequest.Prediction.Draft)
    split(request) { (gpu, model) =>
      val draft = DraftModel[model.type](model, Transformer(gpu, partner, maxBatch = Batch, positions = Context),
        slots = 2, proposals = 2, sure = 0.0)
      draft.rehearse(Context)
      val pair = slots(model, 2)
      Using.resources(pair.head, pair.last) { (_, _) =>
        gpu.servingReady()
        val next = step("read pair") {
          val parts = pair.zipWithIndex.map((s, i) => s -> Input.tokens(Array(i, i + 1)))
          model.evalTogether(parts).map(row => argMax(row))
        }
        def propose(kept: Seq[Int]): Seq[Array[Input]] =
          val starts = pair.indices.map { i =>
            draft.follow(pair(i), kept(i), Some(next(i)))
            require(draft.follows(pair(i)))
            draft.Start(pair(i), i, next(i))
          }
          val ids = pair.map(_ => Array.newBuilder[Int])
          draft.draftBatch(starts, 2, None) { (i, row) =>
            val token = winner(row)
            ids(i) += token
            Some(token)
          }
          pair.indices.map { i =>
            val proposals = ids(i).result()
            require(proposals.length == 2)
            Input.tokens(next(i) +: proposals)
          }
        val inputs = step("draft pair")(propose(Seq(2, 2)))
        val kept = Seq(1, 2)
        step("verify pair") {
          val rows = model.evalTogetherEach(pair.zip(inputs), Sources.none, Seq(3, 3), None, () => ())
          require(rows.map(_.length) == Seq(3, 3))
          // The first lane rejects both proposals, the second accepts one.
          for i <- pair.indices do require(pair(i).truncate(2 + kept(i)) == 2 + kept(i))
        }
        step("draft again")(propose(kept)): Unit
      }
    }

  def main(args: Array[String]): Unit =
    CountDriver.verifyLoaded()
    if args.contains("shared") then
      SlidingWindowFixture.modelFile(1, everywhere = true, family = "llama") { file =>
        SlidingWindowFixture.modelFile(2, everywhere = true, family = "llama")(shared(file, _))
      }
    else PredictionFixture.file(6, full = 2)(run(_, args.contains("drafted")))
    println("finished")
