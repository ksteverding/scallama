package scallama.cuda

import java.nio.file.{Files, Path}
import scala.concurrent.duration.*
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scallama.argMax
import scallama.gguf.GgufFile
import scallama.model.{Input, SlidingWindowFixture, Transformer}

/** One synchronous evaluation per output token, for one and several dense conversations.
  * Keep the ordered trace so a changed count can be followed to the individual call.
  */
class CountDriverSuite extends munit.FunSuite:
  override val munitTimeout = 4.minutes

  // Five dense layers of twelve shared launches plus two per sequence, then one copy per
  // sequence, the final normalization and the output projection.
  private def kernels(spans: Int*): List[String] =
    val rows = spans.sum
    val norm = s"rms_norm ${rows}x1x1"
    val product = s"matmul_f32 2x${rows}x1"
    val kv = s"matmul_f32 1x${rows}x1"
    val attend = spans.toList.flatMap(n => List(s"prepare_qkv_f32 ${4 * n}x1x1", s"attention 2x${n}x1"))
    val layer = List(norm, product, kv, kv) ++ attend ++
      List(product, "add 1x1x1", norm, product, product, "gated 1x1x1", product, "add 1x1x1")
    // The sequences' last rows are copied at once where they lie side by side.
    val ends = spans.scanLeft(-1)(_ + _).tail
    val copies = List.fill(if ends.last - ends.head == spans.size - 1 then 1 else spans.size)("copy_floats 1x1x1")
    List.fill(5)(layer).flatten ++ copies ++ List(s"rms_norm ${spans.size}x1x1", s"matmul_f32 3x${spans.size}x1")

  private def launches(spans: Int*): List[String] = kernels(spans*).map("launch " + _)

  private def updates(sequences: Int): List[String] =
    List.fill(5 * sequences)(List("update prepare_qkv_f32 4x1x1", "update attention 2x1x1")).flatten

  private def decodeTrace(sequences: Int): (List[String], List[String], List[String], List[String]) =
    val spans = Seq.fill(sequences)(1)
    val upload = s"upload ${sequences * 64}"
    val downloads = List.fill(sequences)("download 68")
    val direct = (upload :: launches(spans*)) ++ downloads
    // First single-row pass widens exact attention scratch from the prompt size to 64 positions.
    val cold = direct.patch(6, List("alloc 1024"), 0) ++ List("wait context", "free")
    val capture = direct ++ List("graph") ++ kernels(spans*).map("node " + _) :+ "instantiate"
    val replay = List(upload, "replay") ++ kernels(spans*).map("replayed " + _) ++ updates(sequences) ++ downloads
    (cold, direct, capture, replay)

  test("count the driver's work for a dense prompt and each decode step") {
    CountDriver.withDriver("count-driver") { root =>
      val steps = CountDriverProbe.singleSteps(extra = false)
      val trace = CountDriver.walk(root, "scallama.cuda.CountDriverProbe", steps, Seq("plain"))
      Files.write(Path.of("target/count-driver.trace"), trace.asJava): Unit
      steps.foreach(label => CountDriver.report(label, CountDriver.calls(trace, label)))

      val prompt = launches(4).patch(4, List("alloc 32", "upload 32"), 0).patch(7, List("alloc 256"), 0)
      assertEquals(CountDriver.calls(trace, "prompt"), ("upload 256" :: prompt) :+ "download 68")
      val (cold, direct, capture, replay) = decodeTrace(1)
      assertEquals(CountDriver.calls(trace, "decode 1"), cold)
      assertEquals(CountDriver.calls(trace, "decode 2"), direct)
      assertEquals(CountDriver.calls(trace, "decode 3"), direct)
      assertEquals(CountDriver.calls(trace, "decode 4"), capture)
      for i <- 5 to 7 do assertEquals(CountDriver.calls(trace, s"decode $i"), replay)

      assertEquals(CountDriver.walk(root, "scallama.cuda.CountDriverProbe", steps, Seq("plain")), trace)
      val controlSteps = CountDriverProbe.singleSteps(extra = true)
      val control = CountDriver.walk(root, "scallama.cuda.CountDriverProbe", controlSteps, Seq("extra"))
      assertEquals(control.takeWhile(_ != "decode 2"), trace.takeWhile(_ != "decode 2"))
      val changed = CountDriver.calls(control, "decode 2")
      CountDriver.report("decode 2 with extra calls", changed)
      assertEquals(changed, CountDriver.ControlCalls ++ direct)
    }
  }

  test("count the driver's work for two and four dense conversations and a mixed pass") {
    CountDriver.withDriver("count-driver-several") { root =>
      val steps = CountDriverProbe.severalSteps(extra = false)
      val trace = CountDriver.walk(root, "scallama.cuda.CountDriverProbe", steps, Seq("several"))
      Files.write(Path.of("target/count-driver-several.trace"), trace.asJava): Unit
      steps.foreach(label => CountDriver.report(label, CountDriver.calls(trace, label)))

      def checkGroup(prefix: String, sequences: Int): Unit =
        val promptSpans = Seq.fill(sequences)(2)
        val promptBody = launches(promptSpans*).patch(4, List("alloc 32", "upload 32"), 0).patch(7, List("alloc 64"), 0)
        val promptExpected = (s"upload ${sequences * 128}" :: promptBody) ++ List.fill(sequences)("download 68")
        assertEquals(CountDriver.calls(trace, s"$prefix prompt"), promptExpected)
        val (cold, direct, capture, replay) = decodeTrace(sequences)
        assertEquals(CountDriver.calls(trace, s"$prefix decode 1"), cold)
        assertEquals(CountDriver.calls(trace, s"$prefix decode 2"), direct)
        assertEquals(CountDriver.calls(trace, s"$prefix decode 3"), direct)
        assertEquals(CountDriver.calls(trace, s"$prefix decode 4"), capture)
        for i <- 5 to 6 do assertEquals(CountDriver.calls(trace, s"$prefix decode $i"), replay)

      checkGroup("two", 2)
      checkGroup("four", 4)

      val (_, _, _, singleReplay) = decodeTrace(1)
      assertEquals(CountDriver.calls(trace, "mixed warm"), singleReplay)
      val mixedExpected = ("upload 320" :: launches(4, 1)) ++ List("download 68", "download 68")
      assertEquals(CountDriver.calls(trace, "mixed"), mixedExpected)
      val (_, twoDirect, _, _) = decodeTrace(2)
      assertEquals(CountDriver.calls(trace, "mixed both"), twoDirect)

      assertEquals(CountDriver.walk(root, "scallama.cuda.CountDriverProbe", steps, Seq("several")), trace)
      val controlSteps = CountDriverProbe.severalSteps(extra = true)
      val control = CountDriver.walk(root, "scallama.cuda.CountDriverProbe", controlSteps, Seq("several-extra"))
      for label <- controlSteps.init do
        assertEquals(CountDriver.calls(control, label), CountDriver.calls(trace, label), label)
      val changed = CountDriver.calls(control, "mixed")
      CountDriver.report("mixed with extra calls", changed)
      assertEquals(changed, CountDriver.ControlCalls ++ mixedExpected)
    }
  }

object CountDriverProbe:
  def singleSteps(extra: Boolean): List[String] =
    "prompt" :: (1 to (if extra then 2 else 7)).map(i => s"decode $i").toList

  def severalSteps(extra: Boolean): List[String] =
    def group(name: String) = s"$name prompt" :: (1 to 6).map(i => s"$name decode $i").toList
    group("two") ++ group("four") ++ List("mixed warm", "mixed") ++ Option.unless(extra)("mixed both")

  def main(args: Array[String]): Unit =
    CountDriver.verifyLoaded()
    SlidingWindowFixture.modelFile(3, everywhere = true, family = "llama") { file =>
      args.headOption match
        case Some("several")       => runSeveral(file, extra = false)
        case Some("several-extra") => runSeveral(file, extra = true)
        case other                 => runSingle(file, extra = other.contains("extra"))
    }

  private def runSingle(file: GgufFile, extra: Boolean): Unit =
    // Exact mode fixes the product and attention routes without timing trials.
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val model = Transformer(gpu, file, SlidingWindowFixture.batch)
      model.calibrate(1, SlidingWindowFixture.context)
      Using.resource(model.newSession(SlidingWindowFixture.context)) { session =>
        val prompt = Input.tokens(SlidingWindowFixture.tokens(4, 1))
        // Run the control inside the second decode pass. Stop there, since the extra
        // calls can change which later passes the driver predicts.
        val scratch = Option.when(extra)(gpu.alloc(1))
        def meanwhile(label: String): Unit = if label == "decode 2" then scratch.foreach(CountDriver.injectControl(gpu, _))
        singleSteps(extra).foldLeft(prompt) { (inputs, label) =>
          println(label)
          val logits = model.evalTogether(Seq(session -> inputs), meanwhile = () => meanwhile(label)).head
          val token = argMax(logits.length)(logits(_))
          require(token == 3)
          println("end")
          Array(Input.token(token))
        }: Unit
        println("finished")
      }
    }

  private def runSeveral(file: GgufFile, extra: Boolean): Unit =
    def evalAll(model: Transformer, parts: Seq[(model.Session, Array[Input])], label: String, meanwhile: () => Unit = () => ()): IndexedSeq[Int] =
      println(label)
      val rows = model.evalTogether(parts, meanwhile = meanwhile)
      val tokens = rows.map { logits =>
        val token = argMax(logits.length)(logits(_))
        require(token == 3)
        token
      }
      println("end")
      tokens

    def runGroup(prefix: String, sequences: Int): Unit =
      Using.resource(CudaBackend(exact = true)) { gpu =>
        val model = Transformer(gpu, file, maxBatch = 8)
        model.calibrate(sequences, SlidingWindowFixture.context)
        val sessions = Vector.fill(sequences)(model.newSession(SlidingWindowFixture.context))
        try
          val initial = sessions.zipWithIndex.map((s, i) => s -> Input.tokens(SlidingWindowFixture.tokens(2, 1 + i)))
          val first = evalAll(model, initial, s"$prefix prompt")
          (1 to 6).foldLeft(first) { (tokens, step) =>
            evalAll(model, sessions.zip(tokens).map((s, t) => s -> Array(Input.token(t))), s"$prefix decode $step")
          }: Unit
        finally sessions.foreach(_.close())
      }

    runGroup("two", 2)
    runGroup("four", 4)

    Using.resource(CudaBackend(exact = true)) { gpu =>
      val model = Transformer(gpu, file, maxBatch = 8)
      model.calibrate(2, SlidingWindowFixture.context)
      Using.resources(model.newSession(SlidingWindowFixture.context), model.newSession(SlidingWindowFixture.context)) { (writer, reader) =>
        val scratch = Option.when(extra)(gpu.alloc(1))
        // Warm one conversation until its single-request graph replays, then bring in a
        // prompt from a second conversation alongside its next decode step.
        def step(inputs: Array[Input]): Int =
          val logits = model.evalTogether(Seq(writer -> inputs)).head
          val token = argMax(logits.length)(logits(_))
          require(token == 3)
          token
        val warmed = (1 to 4).foldLeft(step(Input.tokens(SlidingWindowFixture.tokens(4, 1))))((t, _) => step(Array(Input.token(t))))
        val afterWarm = evalAll(model, Seq(writer -> Array(Input.token(warmed))), "mixed warm").head
        val mixedTokens = evalAll(
          model,
          Seq(reader -> Input.tokens(SlidingWindowFixture.tokens(4, 2)), writer -> Array(Input.token(afterWarm))),
          "mixed",
          meanwhile = () => scratch.foreach(CountDriver.injectControl(gpu, _)),
        )
        if !extra then
          evalAll(model, Seq(reader -> Array(Input.token(mixedTokens(0))), writer -> Array(Input.token(mixedTokens(1)))), "mixed both"): Unit
      }
    }
    println("finished")
