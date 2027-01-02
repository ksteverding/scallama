package scallama.model

import scallama.assertWaited
import scallama.{Args, CardSuite, CompletionRequest, Device, Engine, EngineOptions, Fixtures, LensCommand, MadeUpGguf, Prompt, Rejection}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.{Backend, CpuBackend}
import scallama.cuda.CudaBackend
import scallama.gguf.TensorInfo
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import java.io.ByteArrayOutputStream
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}
import scala.concurrent.duration.Duration
import scala.util.Using

/** Experimental Jacobian-lens steering: spec parsing, transpose direction algebra, zero overhead
  * and bit-identity without `--steer` on a counting backend, CLI rejection rules and experimental
  * output notices, prefix/chunk/batch parity and cache isolation, and the same numbers on a card.
  * What steering does to the answers of a real model is measured by `SteeringExperiment4B`.
  */
class LensSteeringSuite extends CardSuite:
  override val cardLimit = Duration(10, "min")

  /** CPU backend that counts every tensor operation invoked during a pass. */
  private final class CountingCpuBackend extends CpuBackend:
    var allocs   = 0
    var weights  = 0
    var writes   = 0
    var reads    = 0
    var copies   = 0
    var adds     = 0
    var matmuls  = 0
    var rmsNorms = 0
    var scales   = 0
    var softCaps = 0

    def resetCounts(): Unit =
      allocs = 0; weights = 0; writes = 0; reads = 0; copies = 0
      adds = 0; matmuls = 0; rmsNorms = 0; scales = 0; softCaps = 0

    def snapshot(): Map[String, Int] = Map(
      "alloc" -> allocs, "weight" -> weights, "write" -> writes, "read" -> reads,
      "copy" -> copies, "add" -> adds, "matmul" -> matmuls, "rmsNorm" -> rmsNorms,
      "scale" -> scales, "softCap" -> softCaps,
    )

    override def alloc(elems: Int): Buf = { allocs += 1; super.alloc(elems) }
    override def weight(t: TensorInfo): Weight = { weights += 1; super.weight(t) }
    override def write(dst: Buf, src: Array[Float], elems: Int): Unit = { writes += 1; super.write(dst, src, elems) }
    override def read(src: Buf, offset: Int, dst: Array[Float]): Unit = { reads += 1; super.read(src, offset, dst) }
    override def copy(src: Buf, srcOffset: Int, dst: Buf, dstOffset: Int, elems: Int): Unit = { copies += 1; super.copy(src, srcOffset, dst, dstOffset, elems) }
    override def add(x: Buf, y: Buf, elems: Int): Unit = { adds += 1; super.add(x, y, elems) }
    override def matmul(x: Buf, n: Int)(products: (Weight, Buf)*): Unit = { matmuls += 1; super.matmul(x, n)(products*) }
    override def rmsNorm(x: Buf, gain: Weight, n: Int, dim: Int, eps: Float, out: Buf, first: Int): Unit = { rmsNorms += 1; super.rmsNorm(x, gain, n, dim, eps, out, first) }
    override def scale(x: Buf, factor: Float, elems: Int): Unit = { scales += 1; super.scale(x, factor, elems) }
    override def softCap(x: Buf, cap: Float, elems: Int): Unit = { softCaps += 1; super.softCap(x, cap, elems) }

  private def withTempDir[A](use: Path => A): A =
    val dir = Files.createTempDirectory("scallama-steer")
    try use(dir)
    finally Using.resource(Files.walk(dir))(_.sorted(java.util.Comparator.reverseOrder()).forEach(Files.delete(_)))

  private def writeLens(path: Path, target: Long, width: Long, madeFor: Option[String] = None)(matrices: Tensor*): Path =
    val metadata = Seq("general.architecture" -> Meta.Str("jlens"), "jlens.target_layer" -> Meta.Unsigned(target), "jlens.embedding_length" -> Meta.Unsigned(width))
    Files.write(path, MadeUpGguf.bytes(metadata ++ madeFor.map(model => "jlens.source_model" -> Meta.Str(model)), matrices))

  private def identityF16(dim: Int): Array[Float] =
    Array.tabulate(dim * dim)(i => if i / dim == i % dim then 1f else 0f)

  private def mainRefusal(arguments: String*): String =
    val child = Fixtures.testJvm("scallama.Main", arguments*).start()
    try
      val written = java.util.concurrent.CompletableFuture.supplyAsync(() => child.getInputStream.readAllBytes())
      assertWaited(child.waitFor(20, java.util.concurrent.TimeUnit.SECONDS), arguments.mkString(" "))
      val output = new String(written.get(20, java.util.concurrent.TimeUnit.SECONDS), StandardCharsets.UTF_8)
      assertEquals(child.exitValue(), 2, output)
      val lines = output.linesIterator.toList
      assertEquals(lines.length, 1, output)
      lines.head
    finally if child.isAlive then child.destroyForcibly().waitFor(): Unit

  private def bits(xs: Array[Float]): Seq[Int] = xs.toSeq.map(java.lang.Float.floatToRawIntBits)

  test("LensSteerSpec.parse handles single-word strengthen, weaken, exchange and rejects malformed specs") {
    assertEquals(LensSteerSpec.parse("Japan@10-15=0").map(_.strength), Right(0f))
    assertEquals(LensSteerSpec.parse(" Japan@18-25=0.02"), Right(LensSteerSpec(None, " Japan", LensLayers(18, 25), 0.02f)))
    assertEquals(LensSteerSpec.parse(" France@12=-0.05"), Right(LensSteerSpec(None, " France", LensLayers(12, 12), -0.05f)))
    assertEquals(LensSteerSpec.parse(" Egypt-> Greece@18-25=0.02"), Right(LensSteerSpec(Some(" Egypt"), " Greece", LensLayers(18, 25), 0.02f)))
    assertEquals(LensSteerSpec.parse("a->b@every:4=0.1"), Right(LensSteerSpec(Some("a"), "b", LensLayers.Every(4), 0.1f)))

    for bad <- Seq("", "Japan", "Japan@10-15", "@10-15=0.04", "Japan@10-15=NaN",
        "Japan@10-15=Infinity", "Japan@15-10=0.04", "->Japan@10-15=0.04", "France->@10-15=0.04", "France->France@10-15=0.04")
    do assert(LensSteerSpec.parse(bad).isLeft, s"should reject '$bad'")
  }

  test("zero steering is off and the same JSON comes back byte for byte") {
    LensWatchSuite.withWordModel { (modelPath, lensPath, _) =>
      Using.resource(Engine.load(modelPath.toString, EngineOptions(device = Device.Cpu, contextSize = 64))) { engine =>
        val args = List("--prompt", " alpha", "--raw", "--lens", lensPath.toString, "--json", "--watch", "beta")
        def run(extra: String*) =
          val output = new ByteArrayOutputStream()
          Console.withOut(output)(LensCommand.run(engine, Args.parseFor("lens", args ++ extra)))
          output.toString(StandardCharsets.UTF_8)
        val plain = run()
        assertEquals(run("--steer", " beta@0=0"), plain)
        val pushed = ujson.read(run("--steer", " beta@0=0.2"))
        val control = pushed("steering")
        assertEquals(control("without")("joined").str, " alpha beta")
        assertEquals(control("with")("joined").str, " alpha" + pushed("output")("top")(0)("text").str)
      }
    }
  }

  test("transposeMultiply satisfies dot(J^T u, h) == dot(u, J h) on F16 and F32") {
    withTempDir { dir =>
      val dim = 8
      val mat = Array.tabulate(dim * dim)(i => ((i * 19 % 23) - 11) * 0.125f)
      val path = writeLens(dir.resolve("j.gguf"), target = 2, width = dim)(
        MadeUpGguf.half("jlens.blk.0.weight", Seq(dim, dim), mat),
        Tensor("jlens.blk.1.weight", Seq(dim, dim), f32 = mat.toIndexedSeq),
      )
      val u = Array.tabulate(dim)(i => (i + 1) * 0.25f)
      val h = Array.tabulate(dim)(i => (i - 3) * -0.4f)
      Using.resource(JacobianLens.open(path).toOption.get) { lens =>
        for layer <- Seq(0, 1) do
          val tensor = lens.matrix(layer).get
          val v = LensSteering.transposeMultiply(tensor, u, dim)
          val lhs = scallama.dot(v, 0, h, 0, dim)
          val jh = JacobianLens.multiplyHost(tensor, IndexedSeq(h), IndexedSeq(0), dim)
          val rhs = scallama.dot(u, 0, jh, 0, dim)
          assert(Math.abs(lhs - rhs) < 1e-5, s"layer $layer: lhs=$lhs rhs=$rhs")
      }
    }
  }

  test("CLI rejects --steer without --lens, rejects malformed --steer, and refuses --steer on serve, generate and --from") {
    assertEquals(mainRefusal("lens", "--model", "absent", "--prompt", "p", "--steer", " Japan@18-25=0.02"),
      LensSteering.RequiresLens)
    assertEquals(mainRefusal("serve", "--model", "absent", "--steer", " Japan@18-25=0.02"),
      "serve does not take --steer. Use it with lens.")
    assertEquals(mainRefusal("generate", "--model", "absent", "--prompt", "p", "--steer", " Japan@18-25=0.02"),
      "generate does not take --steer. Use it with lens.")
    assertEquals(mainRefusal("lens", "--from", "r.json", "--html", "out.html", "--steer", " Japan@18-25=0.02"),
      "--steer does not apply with --from, which draws a saved reading and loads no model.")
    withTempDir { dir =>
      val dummy = writeLens(dir.resolve("lens.gguf"), target = 1, width = 4)(
        MadeUpGguf.half("jlens.blk.0.weight", Seq(4, 4), identityF16(4)))
      val bad = mainRefusal("lens", "--model", "absent", "--prompt", "p", "--lens", dummy.toString, "--steer", "bad-spec")
      assert(bad.startsWith("--steer:"), bad)
    }
  }

  test("without --steer, output is bit-identical and makes zero extra backend calls on a counting backend") {
    SlidingWindowFixture.modelFile(31, everywhere = true, family = "qwen3") { gguf =>
      val config = ModelConfig.fromGguf(gguf)
      val dim = config.dim
      val last = config.layers - 1
      val prompt = Input.tokens(Array(1, 3, 0, 5, 2))
      val taps = IndexedSeq(LensTap(last - 2, prompt.length - 1), LensTap(last, prompt.length - 1))

      withTempDir { dir =>
        val lensPath = writeLens(dir.resolve("eye.gguf"), target = last, width = dim)(
          MadeUpGguf.half(s"jlens.blk.${last - 2}.weight", Seq(dim, dim), identityF16(dim)),
          MadeUpGguf.half(s"jlens.blk.${last - 1}.weight", Seq(dim, dim), identityF16(dim)),
        )
        Using.resources(CountingCpuBackend(), JacobianLens.open(lensPath).toOption.get) { (counting, lens) =>
          val model = Transformer(counting, gguf)
          // 1. Plain eval baseline counts & bit-exact logits.
          counting.resetCounts()
          val evalOut = model.newSession(64).eval(prompt).clone()
          val evalCounts = counting.snapshot()

          // 2. Logit lens without steering: last layer equals eval bit-for-bit, zero extra add calls.
          counting.resetCounts()
          val (lensOut, lensCells) = model.lensPass(model.newSession(64), prompt, taps, matrices = None, steering = None)((_, _, logits) => logits.clone())
          val logitLensCounts = counting.snapshot()
          assertEquals(bits(lensOut), bits(evalOut), "logit lens output must match eval bit-for-bit")
          assertEquals(bits(lensCells.last), bits(evalOut), "last layer lens cell must match eval bit-for-bit")
          assertEquals(logitLensCounts("add"), evalCounts("add"), "logit lens without steering must make no extra add calls")

          // 3. Omitting steering default matches explicit None bit-for-bit and in backend call counts.
          counting.resetCounts()
          val (lensOut2, lensCells2) = model.lensPass(model.newSession(64), prompt, taps)((_, _, logits) => logits.clone())
          assertEquals(counting.snapshot(), logitLensCounts, "omitting steering must match explicit None counts")
          assertEquals(bits(lensOut2), bits(lensOut))
          assertEquals(bits(lensCells2.head), bits(lensCells.head))

          // 4. Jacobian lens without steering makes zero steering add/read/write calls and matches eval bit-for-bit.
          counting.resetCounts()
          val (jOut, jCells) = model.lensPass(model.newSession(64), prompt, taps, matrices = Some(lens), steering = None)((_, _, logits) => logits.clone())
          val jCounts = counting.snapshot()
          assertEquals(bits(jOut), bits(evalOut), "unsteered Jacobian lens output must match eval bit-for-bit")
          assertEquals(bits(jCells.last), bits(evalOut))
          assertEquals(jCounts("add"), evalCounts("add"), "unsteered Jacobian lens must make no extra add calls")

          // 5. Enabling steering on 1 layer (last - 2) adds exactly 1 read, 1 write, 1 add (1 chunk) and changes output.
          val steer = LensSteering(None, target = 4, IndexedSeq(last - 2), 0.15f)
          val prepared = LensSteering.prepare(gguf, lens, steer, dim)
          counting.resetCounts()
          val (sOut, _) = model.lensPass(model.newSession(64), prompt, taps, matrices = Some(lens), steering = Some(prepared))((_, _, logits) => logits.clone())
          val sCounts = counting.snapshot()
          assertEquals(sCounts("add") - jCounts("add"), 1, "one steered layer must add exactly 1 add call")
          assertEquals(sCounts("read") - jCounts("read"), 1, "one steered layer must add exactly 1 read call")
          assertEquals(sCounts("write") - jCounts("write"), 1, "one steered layer must add exactly 1 write call")
          assertNotEquals(bits(sOut), bits(evalOut), "steering must change output logits")
        }
      }
    }
  }

  test("steered Lens.read steers all prompt rows for --positions last, matches multi-batch and multi-pass, and does not contaminate cached sessions") {
    SlidingWindowFixture.modelFile(31, everywhere = true, assistant = true, vocabulary = 26, trained = 64) { gguf =>
      val config = ModelConfig.fromGguf(gguf)
      val dim = config.dim
      val last = config.layers - 1
      val prompt = Input.tokens(Array(1, 3, 0, 5, 2, 4))
      val promptText = Tokenizer.fromGguf(gguf).decode(prompt.toSeq.flatMap(_.fold(Option(_))((_, _) => None)))
      val steerSpec = LensSteerSpec(None, Tokenizer.fromGguf(gguf).decode(Seq(4)), LensLayers(1, last - 1), 0.15f)

      withTempDir { dir =>
        val mats = (0 until last).map(l => MadeUpGguf.half(s"jlens.blk.$l.weight", Seq(dim, dim), identityF16(dim)))
        val lensPath = writeLens(dir.resolve("eye.gguf"), target = last, width = dim, madeFor = Some("tiny/test"))(mats*)
        Using.resource(JacobianLens.open(lensPath).toOption.get) { lens =>
          val steer = LensSteering(None, target = 4, (1 until last).toIndexedSeq, 0.15f)
          def sig(r: LensReading) = (
            r.output.map(t => (t.id, java.lang.Float.floatToRawIntBits(t.logit))),
            r.cells.map(c => (c.layer, c.position, c.top.map(t => (t.id, java.lang.Float.floatToRawIntBits(t.logit))))),
          )
          // --positions last vs --positions all (at last position), single-batch vs maxBatch=2, single-pass vs held=1L.
          def readSteered(maxBatch: Int, positions: LensPositions, held: Long): LensReading =
            Using.resource(CpuBackend()) { cpu =>
              val model = Transformer(cpu, gguf, maxBatch)
              val taps = Lens.taps(config, LensAsk(Some(LensLayers(last - 1, last)), positions, top = 5, matrices = Some(lens)), prompt.length).toOption.get
              Lens.read(model)(model.newSession(64), LensPlan(prompt, taps, 5, matrices = Some(lens), steering = Some(steer)), held = held)
            }
          val singleLast = readSteered(Transformer.DefaultBatch, LensPositions.Last, 1L << 30)
          val singleAll  = readSteered(Transformer.DefaultBatch, LensPositions.All, 1L << 30)
          val smallBatch = readSteered(2, LensPositions.Last, 1L << 30)
          val multiPass  = readSteered(Transformer.DefaultBatch, LensPositions.Last, 1L)
          assertEquals(sig(smallBatch), sig(singleLast), "multi-batch steered pass must match single-batch bit-for-bit")
          assertEquals(sig(multiPass), sig(singleLast), "multi-chunk steered pass must match single-chunk bit-for-bit")
          assertEquals(singleLast.output.map(t => (t.id, java.lang.Float.floatToRawIntBits(t.logit))),
            singleAll.output.map(t => (t.id, java.lang.Float.floatToRawIntBits(t.logit))),
            "--positions last with steering must steer earlier prompt tokens identically to --positions all")

          // Engine cache isolation, beside-completion refusal, and experimental output notices in table, JSON and HTML.
          Using.resource(Engine.load(gguf.path.toString, EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 1, prefixSharing = Some(false)))) { engine =>
            val raw = Prompt.Raw(promptText)
            val plainBefore = engine.lens(raw, LensAsk(Some(LensLayers(last, last)), LensPositions.Last, top = 5)).fold(r => fail(r.message), identity)
            val logProbsBefore = engine.nextTokenLogProbs(raw, 5).fold(r => fail(r.message), identity)

            val steered = engine.lens(raw, LensAsk(Some(LensLayers(last, last)), LensPositions.Last, top = 5, matrices = Some(lens), steer = Some(steerSpec)))
              .fold(r => fail(r.message), identity)
            assertNotEquals(steered.output.map(t => java.lang.Float.floatToRawIntBits(t.logit)),
              plainBefore.output.map(t => java.lang.Float.floatToRawIntBits(t.logit)))

            // Subsequent unsteered reads on the exact same prompt must be bit-identical to before steering.
            val plainAfter = engine.lens(raw, LensAsk(Some(LensLayers(last, last)), LensPositions.Last, top = 5)).fold(r => fail(r.message), identity)
            val logProbsAfter = engine.nextTokenLogProbs(raw, 5).fold(r => fail(r.message), identity)
            assertEquals(plainAfter.output.map(t => (t.id, java.lang.Float.floatToRawIntBits(t.logit))),
              plainBefore.output.map(t => (t.id, java.lang.Float.floatToRawIntBits(t.logit))))
            assertEquals(logProbsAfter, logProbsBefore)

            // Steering beside a completion (server/complete lens) is refused.
            val beside = engine.complete(CompletionRequest(raw, SamplingParams.Greedy, maxTokens = 2,
              lens = Some(LensAsk(matrices = Some(lens), steer = Some(steerSpec)))))()
            assert(beside.left.exists {
              case Rejection.Unsupported(msg) => msg.contains("experimental")
              case _                          => false
            }, beside)

            // CLI output notices: table (stdout), JSON (valid JSON + stderr notice), HTML (page label + stderr notice).
            val specArg = s"${steerSpec.target}@1-${last - 1}=0.15"
            def runCli(extra: List[String]): (String, String) =
              val outBuf = new ByteArrayOutputStream()
              val errBuf = new ByteArrayOutputStream()
              Console.withOut(outBuf)(Console.withErr(errBuf) {
                LensCommand.run(engine, Args.parseFor("lens",
                  List("--prompt", promptText, "--raw", "--layers", last.toString, "--top", "3",
                    "--lens", lensPath.toString, "--steer", specArg) ++ extra))
              })
              (outBuf.toString(StandardCharsets.UTF_8), errBuf.toString(StandardCharsets.UTF_8))

            val (tableOut, tableErr) = runCli(Nil)
            assert(tableOut.contains(LensSteering.ExperimentalNotice), tableOut)
            assert(tableOut.contains("15%") && tableOut.contains("Without the push") && tableOut.contains("With the push"), tableOut)
            assert(tableErr.contains("steered (experimental)"), tableErr)

            val (jsonOut, jsonErr) = runCli(List("--json"))
            val parsed = ujson.read(jsonOut)
            assert(parsed("lens").str.contains("steered (experimental)"), parsed("lens"))
            assert(jsonErr.contains(LensSteering.ExperimentalNotice), jsonErr)

            val htmlFile = dir.resolve("steered.html")
            val (_, htmlErr) = runCli(List("--html", htmlFile.toString))
            assert(Files.readString(htmlFile).contains("steered (experimental)"))
            assert(htmlErr.contains(LensSteering.ExperimentalNotice), htmlErr)
          }
        }
      }
    }
  }

  test("a steered pass has the processor's numbers on a card, in one batch and in batches of two rows") {
    assume(Fixtures.hasCuda, "no CUDA device")
    SlidingWindowFixture.modelFile(31, everywhere = true, assistant = true, vocabulary = 26, trained = 64) { gguf =>
      val config = ModelConfig.fromGguf(gguf)
      val last   = config.layers - 1
      val prompt = Input.tokens(Array(1, 3, 0, 5, 2, 4))
      withTempDir { dir =>
        val eye  = (0 until last).map(l => MadeUpGguf.half(s"jlens.blk.$l.weight", Seq(config.dim, config.dim), identityF16(config.dim)))
        val path = writeLens(dir.resolve("eye.gguf"), target = last, width = config.dim)(eye*)
        Using.resource(JacobianLens.open(path).fold(why => fail(why.toString), identity)) { lens =>
          def logits(backend: Backend, batch: Int, steering: Option[LensSteering]): Seq[Float] = Using.resource(backend) { device =>
            val model = Transformer(device, gguf, batch)
            val plan  = LensPlan(prompt, IndexedSeq(LensTap(last, prompt.length - 1)), config.vocabSize, matrices = Some(lens), steering = steering)
            Lens.read(model)(model.newSession(64), plan).output.sortBy(_.id).map(_.logit)
          }
          def apart(a: Seq[Float], b: Seq[Float]) = a.zip(b).map((x, y) => math.abs(x - y)).max
          val steer   = Some(LensSteering(None, target = 4, 1 until last, 0.15f))
          val steered = logits(CpuBackend(), prompt.length, steer)
          assertEquals(steered.length, config.vocabSize)
          val moved = apart(steered, logits(CpuBackend(), prompt.length, None))
          for exact <- Seq(true, false); batch <- Seq(prompt.length, 2) do
            val off = apart(logits(CudaBackend(exact = exact), batch, steer), steered)
            assert(off < moved / 20, clues(exact, batch, off, moved))
        }
      }
    }
  }
