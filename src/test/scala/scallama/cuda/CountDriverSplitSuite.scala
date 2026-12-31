package scallama.cuda

import scala.concurrent.duration.*
import scala.util.Using
import scallama.argMax
import scallama.backend.{CpuBackend, KvCacheType}
import scallama.gguf.GgufFile
import scallama.model.{Input, LayerBudget, LayerSplit, SlidingWindowFixture, Transformer}

/** The driver's work for a model whose first two layers run on the processor. */
class CountDriverSplitSuite extends munit.FunSuite:
  override val munitTimeout = 4.minutes

  // Fourteen launches for each of the three dense layers on the card, then the last row,
  // its norm and projection.
  private def launches(rows: Int): List[String] =
    val norm = s"rms_norm ${rows}x1x1"
    val product = s"matmul_f32 2x${rows}x1"
    val kv = s"matmul_f32 1x${rows}x1"
    val layer = List(norm, product, kv, kv, s"prepare_qkv_f32 ${4 * rows}x1x1", s"attention 2x${rows}x1",
      product, "add 1x1x1", norm, product, product, "gated 1x1x1", product, "add 1x1x1")
    (List.fill(CountDriverSplitProbe.CardLayers)(layer).flatten ++ List("copy_floats 1x1x1", "rms_norm 1x1x1", "matmul_f32 3x1x1")).map("launch " + _)

  test("a split uploads the residual once and launches only the last three layers and the head without replay") {
    CountDriver.withDriver("count-split") { root =>
      val trace = CountDriver.walk(root, "scallama.cuda.CountDriverSplitProbe", CountDriverSplitProbe.steps, Seq("split"))
      // The first attention call also uploads the rotary frequencies.
      val prompt = launches(4).patch(4, List("alloc 32", "upload 32"), 0).patch(7, List("alloc 256"), 0)
      assertEquals(CountDriver.calls(trace, "prompt"), ("upload 256" :: prompt) :+ "download 68")
      val direct = ("upload 64" :: launches(1)) :+ "download 68"
      assertEquals(CountDriver.calls(trace, "decode 1"), direct.patch(6, List("alloc 1024"), 0) ++ List("wait context", "free"))
      for label <- CountDriverSplitProbe.steps.drop(2) do assertEquals(CountDriver.calls(trace, label), direct, label)
    }
  }

  test("a split copies only the rewritten page and uploads only changed address tables") {
    CountDriver.withDriver("count-split-pages") { root =>
      val trace = CountDriver.walk(root, "scallama.cuda.CountDriverSplitProbe", CountDriverSplitProbe.pageSteps, Seq("pages"))
      def calls(label: String) = CountDriver.calls(trace, label)
      assertEquals(calls("prefill").count(_ == "upload 16"), 1)
      assertEquals(calls("borrow"), Nil)
      // Three layers, K and V, 64 positions of eight floats. Only the writer detaches.
      assertEquals(trace.dropWhile(_ != "borrow").filter(_.startsWith("copy")), List("copy 12288"))
      val rewrite = calls("rewrite")
      assert(rewrite.takeWhile(!_.startsWith("launch ")).contains("copy 12288"))
      assert(rewrite.takeWhile(!_.startsWith("launch gather_kv_pages ")).contains("upload 16"))
      assert(!trace.exists(line => line == "graph" || line == "replay"))
      def check(label: String, rows: Int, slots: Int, tables: List[Int]): Unit =
        val pass = calls(label)
        val uploads = (rows * 64 :: tables).map(n => s"upload $n")
        assertEquals(pass.filter(_.startsWith("upload")).sorted, uploads.sorted, label)
        assertEquals(pass.filter(_.startsWith("download")), List.fill(slots)("download 68"), label)
        assertEquals(pass.count(_.startsWith("launch gather_kv_pages ")), 2 * slots * CountDriverSplitProbe.CardLayers, label)
        assertEquals(pass.count(_.startsWith("launch attention ")), slots * CountDriverSplitProbe.CardLayers, label)
      check("rewrite", 1, 1, List(16))
      check("extend", 4, 2, List(24, 24))
      for label <- SharedLayerPass.steps do check(label, 2, 2, Nil)
    }
  }

object CountDriverSplitProbe:
  private val Cut = 2
  val CardLayers = 3

  val steps: List[String] = "prompt" :: (1 to 7).map(i => s"decode $i").toList
  val pageSteps: List[String] = List("prefill", "borrow", "rewrite", "extend") ++ SharedLayerPass.steps

  def main(args: Array[String]): Unit =
    CountDriver.verifyLoaded()
    if args.contains("pages") then
      SharedLayerPass.run(CudaBackend(exact = true), Cut, mark = println(_)) { (got, _) =>
        require(argMax(got) == 3)
      }
      println("finished")
    else SlidingWindowFixture.modelFile(3, everywhere = true, family = "llama") { file =>
      decode(file)
      checkBudget(file)
    }

  private def decode(file: GgufFile): Unit =
    import SlidingWindowFixture.{batch, context, tokens}
    Using.Manager { use =>
      // Exact mode fixes the product and attention routes without timing trials.
      val gpu = use(CudaBackend(exact = true))
      val model = LayerSplit(file, use(CpuBackend()), gpu, Cut, batch = batch, context = context)
      model.calibrate(1, context)
      val session = use(model.newSession(context))
      steps.foldLeft(Input.tokens(tokens(4, 1))) { (inputs, label) =>
        println(label)
        val logits = model.evalTogether(Seq(session -> inputs)).head
        val token = argMax(logits.length)(logits(_))
        require(token == 3)
        println("end")
        Array(Input.token(token))
      }: Unit
      println("finished")
    }.get

  /** Check the estimate against the allocations made before the first pass. */
  private def checkBudget(file: GgufFile): Unit =
    import SlidingWindowFixture.{batch, context, dim}
    val budget = DeviceBudget()
    budget.withBackend(CudaBackend(exact = true)) { gpu =>
      val request = LayerBudget(file, batch, context, slots = 2, sharing = false)
      val card = CudaLayerBudget.Card(0, LayerBudget.Room(gpu.setup.driver.memory.free, 0), gpu.arena.granule, gpu.setup.kernels.matmul.contains)
      val estimate = CudaLayerBudget(request, KvCacheType.Native, exact = true).device(card).bytes(Cut until Cut + CardLayers)
      val before = budget.used
      Using.Manager { use =>
        val model = LayerSplit(file, use(CpuBackend()), gpu, Cut, batch = batch, context = context)
        val loaded = budget.used
        use(model.newSession(context))
        use(model.newSession(context))
        val cache = budget.used - loaded
        require(cache == 2L * model.cacheBytes(context), s"unexpected cache size $cache")
        // PassOutput reserves verification rows in the estimate and acquires them on first use.
        val verified = 4L * Transformer.MaxLogitRows * dim
        val total = budget.used - before + verified
        require(estimate == total, s"estimated $estimate bytes for the suffix, counted $total")
      }.get
    }
