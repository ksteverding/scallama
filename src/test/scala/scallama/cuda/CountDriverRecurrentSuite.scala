package scallama.cuda

import java.nio.file.{Files, Path}
import scala.concurrent.duration.*
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scallama.argMax
import scallama.backend.EarlyLaunches
import scallama.gguf.GgufFile
import scallama.model.{Fork, Input, RecurrentModelFile, Transformer}

/** Driver call counts for recurrent models (gated delta rule and short convolution from
  * `RecurrentModelFile` / `TinyRecurrentFiles`): prompts, decode steps, saving a mark at the
  * end of a message, rewinding to a mark, reusing a spare mark, and forking a second
  * conversation from a mark. Steps of a model that keeps only the last inputs of its
  * convolutions are recorded and given to the card ahead. Those of one with matrices are not.
  */
class CountDriverRecurrentSuite extends munit.FunSuite:
  override val munitTimeout = 4.minutes

  private def ffn(rows: Int): List[String] =
    List(s"rms_norm ${rows}x1x1", s"matmul_f32 4x${rows}x1", s"matmul_f32 4x${rows}x1", "gated 1x1x1", s"matmul_f32 4x${rows}x1", "add 1x1x1")

  private def attnLayer(rows: Int): List[String] =
    List(
      s"rms_norm ${rows}x1x1", s"matmul_f32 4x${rows}x1", s"matmul_f32 4x${rows}x1", s"matmul_f32 4x${rows}x1",
      s"prepare_qkv_f32 ${3 * rows}x1x1", s"attention 1x${rows}x1", s"matmul_f32 4x${rows}x1", "add 1x1x1",
    ) ++ ffn(rows)

  private def deltaKernels(rows: Int): List[String] =
    val window = Option.when(rows > 1)("delta_window 1x1x1").toList
    val mixer = List(
      s"rms_norm ${rows}x1x1", s"matmul_f32 12x${rows}x1", s"matmul_f32 4x${rows}x1",
      s"matmul_f32 1x${rows}x1", s"matmul_f32 1x${rows}x1", s"delta_mix 3x${rows}x1",
    ) ++ window ++ List("delta_rule_p4 2x1x1", s"delta_finish 1x${rows}x1", s"matmul_f32 4x${rows}x1", s"residual 1x${rows}x1") ++ ffn(rows)
    mixer ++ attnLayer(rows) ++ mixer ++ List("copy_floats 1x1x1", "rms_norm 1x1x1", "matmul_f32 4x1x1")

  private def convKernels(rows: Int): List[String] =
    val window = Option.when(rows > 1)("short_window 1x1x1").toList
    val mixer = List(
      s"rms_norm ${rows}x1x1", s"matmul_f32 12x${rows}x1", s"short_conv 1x${rows}x1",
    ) ++ window ++ List(s"matmul_f32 4x${rows}x1", s"residual 1x${rows}x1") ++ ffn(rows)
    mixer ++ attnLayer(rows) ++ mixer ++ List("copy_floats 1x1x1", "rms_norm 1x1x1", "matmul_f32 4x1x1")

  private def insertBefore(calls: List[String], target: String, extra: List[String]): List[String] =
    val at = calls.indexOf(target)
    assert(at >= 0, s"$target not found")
    calls.patch(at, extra, 0)

  test("count the driver's work for delta-rule and short-convolution models across mark, rewind and fork") {
    CountDriver.withDriver("count-driver-recurrent") { root =>
      val env = Map("RECORDING_VOCAB" -> "32")
      val steps = CountDriverRecurrentProbe.steps
      val trace = CountDriver.walk(root, "scallama.cuda.CountDriverRecurrentProbe", steps, Seq("plain"), extraEnv = env)
      Files.write(Path.of("target/count-driver-recurrent.trace"), trace.asJava): Unit
      steps.foreach(label => CountDriver.report(label, CountDriver.calls(trace, label)))

      val dPromptLaunches = deltaKernels(4).map("launch " + _)
      val dPromptBody =
        val step1 = insertBefore(dPromptLaunches, "launch delta_mix 3x4x1", List("alloc 1536", "alloc 32", "upload 32"))
        val step2 = insertBefore(step1, "launch prepare_qkv_f32 12x1x1", List("alloc 128", "upload 128"))
        insertBefore(step2, "launch attention 1x4x1", List("alloc 128"))
      assertEquals(CountDriver.calls(trace, "delta prompt"), ("upload 512" :: dPromptBody) :+ "download 128")

      val dDirect = ("upload 128" :: deltaKernels(1).map("launch " + _)) :+ "download 128"
      val dCold =
        val withTable = insertBefore(dDirect, "launch delta_mix 3x1x1", List("upload 32"))
        insertBefore(withTable, "launch attention 1x1x1", List("alloc 512")) ++ List("wait context", "free")
      assertEquals(CountDriver.calls(trace, "delta decode 1"), dCold)
      assertEquals(CountDriver.calls(trace, "delta decode 2"), dDirect)

      // Fresh mark allocates state, clears it, then immediately overwrites it with copy.
      val dFreshMark = List("alloc 8192", "alloc 1536", "zero 8192", "zero 1536", "copy 8192", "copy 1536")
      val dCopyState = List("copy 8192", "copy 1536")
      assertEquals(CountDriver.calls(trace, "delta mark"), dFreshMark)
      val dBranch = ("upload 256" :: insertBefore(deltaKernels(2).map("launch " + _), "launch delta_mix 3x2x1", List("upload 32"))) :+ "download 128"
      assertEquals(CountDriver.calls(trace, "delta branch"), dBranch)
      assertEquals(CountDriver.calls(trace, "delta mark 2"), dFreshMark)
      assertEquals(CountDriver.calls(trace, "delta rewind"), Nil)
      assertEquals(CountDriver.calls(trace, "delta resumed"), dCopyState ++ insertBefore(dDirect, "launch delta_mix 3x1x1", List("upload 32")))
      assertEquals(CountDriver.calls(trace, "delta mark reuse"), dCopyState)
      assertEquals(CountDriver.calls(trace, "delta fork"), List("copy 768", "copy 768"))
      assertEquals(CountDriver.calls(trace, "delta forked"), dCopyState ++ dBranch)

      val cPromptLaunches = convKernels(4).map("launch " + _)
      val cPromptBody =
        val step1 = insertBefore(cPromptLaunches, "launch short_conv 1x4x1", List("alloc 32", "upload 32"))
        val step2 = insertBefore(step1, "launch prepare_qkv_f32 12x1x1", List("alloc 128", "upload 128"))
        insertBefore(step2, "launch attention 1x4x1", List("alloc 128"))
      assertEquals(CountDriver.calls(trace, "conv prompt"), ("upload 512" :: cPromptBody) :+ "download 128")

      val cDirect = ("upload 128" :: convKernels(1).map("launch " + _)) :+ "download 128"
      val cCold =
        // The table of the rows and the room for the copy of the memory come before the pass.
        List("upload 32", "alloc 512") ++ insertBefore(cDirect, "launch attention 1x1x1", List("alloc 512")) ++ List("wait context", "free")
      assertEquals(CountDriver.calls(trace, "conv decode 1"), cCold)
      assertEquals(CountDriver.calls(trace, "conv decode 2"), cDirect)
      assertEquals(CountDriver.calls(trace, "conv decode 3"), cDirect)
      assertEquals(CountDriver.calls(trace, "conv decode 4"), cDirect ++ List("graph") ++ convKernels(1).map("node " + _) :+ "instantiate")
      assertEquals(CountDriver.calls(trace, "conv decode 5"), List("upload 128", "copy-async 512", "replay") ++
        convKernels(1).map("replayed " + _) ++ List("update prepare_qkv_f32 3x1x1", "update attention 1x1x1", "download 128"))
      assertEquals(CountDriver.calls(trace, "conv mark"), List("alloc 4", "alloc 512", "zero 512", "copy 512"))
      val cBranch = ("upload 256" :: insertBefore(convKernels(2).map("launch " + _), "launch short_conv 1x2x1", List("upload 32"))) :+ "download 128"
      assertEquals(CountDriver.calls(trace, "conv branch"), cBranch)
      assertEquals(CountDriver.calls(trace, "conv rewind"), Nil)
      assertEquals(CountDriver.calls(trace, "conv resumed"), "copy 512" :: "upload 32" :: cDirect)

      assertEquals(CountDriver.walk(root, "scallama.cuda.CountDriverRecurrentProbe", steps, Seq("plain"), extraEnv = env), trace)
      val control = CountDriver.walk(root, "scallama.cuda.CountDriverRecurrentProbe", steps, Seq("extra"), extraEnv = env)
      for label <- steps.init do
        assertEquals(CountDriver.calls(control, label), CountDriver.calls(trace, label), label)
      val changed = CountDriver.calls(control, "conv resumed")
      CountDriver.report("conv resumed with extra calls", changed)
      assertEquals(changed, ("copy 512" :: "upload 32" :: CountDriver.ControlCalls) ++ cDirect)
    }
  }

  test("of 40 steps for 1, 2 and 4 conversations, those after the fourth are replayed, but none where the memory has matrices") {
    CountDriver.withDriver("count-driver-recurrent-long") { root =>
      val trace = CountDriver.walk(root, "scallama.cuda.CountDriverRecurrentLongProbe", CountDriverRecurrentLongProbe.steps,
        extraEnv = Map("RECORDING_VOCAB" -> "32"))
      for conversations <- CountDriverRecurrentLongProbe.Conversations do
        def calls(kind: String) = CountDriver.calls(trace, s"$kind-$conversations")
        val (conv, delta) = (calls("conv"), calls("delta"))
        assertEquals(conv.count(_ == "replay"), CountDriverRecurrentLongProbe.Replayed, clues(conversations))
        assert(!conv.exists(_.startsWith("launch ")), clues(conversations))
        assert(!delta.exists(call => call == "replay" || call == "graph" || call.startsWith("copy-async ")), clues(conversations))
    }
  }

object CountDriverRecurrentProbe:
  val steps: List[String] = List(
    "delta prompt", "delta decode 1", "delta decode 2", "delta mark", "delta branch",
    "delta mark 2", "delta rewind", "delta resumed", "delta mark reuse", "delta fork", "delta forked",
    "conv prompt", "conv decode 1", "conv decode 2", "conv decode 3", "conv decode 4", "conv decode 5",
    "conv mark", "conv branch", "conv rewind", "conv resumed",
  )

  private def evalStep(model: Transformer, session: model.Session, inputs: Array[Input], label: String, meanwhile: () => Unit = () => ()): Int =
    println(label)
    val logits = model.evalTogether(Seq(session -> inputs), meanwhile = meanwhile).head
    val token = argMax(logits.length)(logits(_))
    require(token == 3)
    println("end")
    token

  private def marked(label: String)(body: => Unit): Unit =
    println(label)
    body
    println("end")

  private def runDelta(file: GgufFile): Unit =
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val model = Transformer(gpu, file, maxBatch = 8)
      model.calibrate(2, 64)
      Using.resources(model.newSession(64), model.newSession(64)) { (session, other) =>
        val prompt = Input.tokens(Array(1, 2, 4, 5))
        val t1 = evalStep(model, session, prompt, "delta prompt")
        val t2 = evalStep(model, session, Array(Input.token(t1)), "delta decode 1")
        val t3 = evalStep(model, session, Array(Input.token(t2)), "delta decode 2")
        marked("delta mark")(session.mark())
        evalStep(model, session, Input.tokens(Array(t3, 6)), "delta branch"): Unit
        marked("delta mark 2")(session.mark())
        marked("delta rewind")(require(session.truncate(6) == 6))
        evalStep(model, session, Array(Input.token(7)), "delta resumed"): Unit
        marked("delta mark reuse")(session.mark())
        val sharedPrefix = prompt ++ Input.tokens(Array(t1, t2))
        val forkedPrompt = sharedPrefix ++ Input.tokens(Array(8, 9))
        marked("delta fork")(require(Fork(model)(session, other, forkedPrompt, 6) == 6))
        evalStep(model, other, Input.tokens(Array(8, 9)), "delta forked"): Unit
      }
    }

  private def runConv(file: GgufFile, extra: Boolean): Unit =
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val model = Transformer(gpu, file, maxBatch = 8)
      model.calibrate(1, 64)
      Using.resource(model.newSession(64)) { session =>
        val scratch = Option.when(extra)(gpu.alloc(1))
        val prompt = Input.tokens(Array(1, 2, 4, 5))
        val first = evalStep(model, session, prompt, "conv prompt")
        val last = (1 to 5).foldLeft(first)((token, i) => evalStep(model, session, Array(Input.token(token)), s"conv decode $i"))
        marked("conv mark")(session.mark())
        val markedAt = session.position
        evalStep(model, session, Input.tokens(Array(last, 6)), "conv branch"): Unit
        marked("conv rewind")(require(session.truncate(markedAt) == markedAt))
        evalStep(model, session, Array(Input.token(7)), "conv resumed",
          meanwhile = () => scratch.foreach(CountDriver.injectControl(gpu, _))): Unit
        require(gpu.foreseenPasses == Some(EarlyLaunches(1L, 0L)), s"unexpected counts: ${gpu.foreseenPasses}")
      }
    }

  def main(args: Array[String]): Unit =
    CountDriver.verifyLoaded()
    val extra = args.contains("extra")
    RecurrentModelFile.file(delta = true, context = 64)(runDelta)
    RecurrentModelFile.file(delta = false, context = 64)(runConv(_, extra))
    println("finished")

object CountDriverRecurrentLongProbe:
  val Conversations = Seq(1, 2, 4)
  private val Steps = 40
  /** The first step makes room for attention, and the next three record the pass. */
  private val Recording = 4
  val Replayed: Int = Steps - Recording
  val steps: List[String] = for kind <- List("delta", "conv"); n <- Conversations.toList yield s"$kind-$n"

  private def run(file: GgufFile, kind: String, conversations: Int): Unit =
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val model = Transformer(gpu, file, maxBatch = 16)
      model.calibrate(conversations, 64)
      val sessions = Vector.fill(conversations)(model.newSession(64))
      def step(inputs: Array[Input]): Unit =
        for logits <- model.evalTogether(sessions.map(_ -> inputs)) do require(argMax(logits.length)(logits(_)) == 3)
      try
        step(Input.tokens(Array(1, 2, 4, 5)))
        for _ <- 1 to Recording do step(Array(Input.token(3)))
        println(s"$kind-$conversations")
        for _ <- 1 to Replayed do step(Array(Input.token(3)))
        println("end")
        require(gpu.foreseenPasses.exists(_.repeated == 0L), s"$kind-$conversations: ${gpu.foreseenPasses}")
      finally sessions.foreach(_.close())
    }

  def main(args: Array[String]): Unit =
    CountDriver.verifyLoaded()
    for (kind, delta) <- Seq("delta" -> true, "conv" -> false) do
      RecurrentModelFile.file(delta = delta, context = 64)(file => Conversations.foreach(run(file, kind, _)))
    println("finished")
