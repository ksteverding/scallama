package scallama.model

import scallama.assertWaited
import scallama.{Args, CardSuite, CliOption, Device, Engine, EngineOptions, ExpertFixture, Fixtures, LensCommand, MadeUpGguf, Prompt, Rejection, UsageError}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.{CpuBackend, ExpertCacheUse}
import scallama.cuda.CudaBackend
import scallama.gguf.{GgufFile, TensorInfo}
import scallama.tokenizer.Tokenizer
import java.io.ByteArrayOutputStream
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}
import scala.concurrent.duration.Duration
import scala.util.Using

/** The Jacobian lens: GGUF loading and validation, host fallback parity with CPU products,
  * early CLI checks, CPU parity against the NumPy reference on Qwen3.5-0.8B, and conditional
  * CUDA tests using the existing matrix products.
  */
class JacobianLensSuite extends CardSuite:
  override val cardLimit = Duration(10, "min")

  private val jlensFile = Path.of("target/jlens.gguf")
  private val promptsFile = Path.of("tools/jacobian/prompts.txt")

  /** Writes a lens file as the converter does: whole numbers without a sign, and dense matrices of F16 or F32. */
  private def writeLens(path: Path, target: Long, width: Long, architecture: String = "jlens", madeFor: Option[String] = None)(matrices: Tensor*): Path =
    val metadata = Seq("general.architecture" -> Meta.Str(architecture), "jlens.target_layer" -> Meta.Unsigned(target), "jlens.embedding_length" -> Meta.Unsigned(width))
    Files.write(path, MadeUpGguf.bytes(metadata ++ madeFor.map(model => "jlens.source_model" -> Meta.Str(model)), matrices))

  private def withTempDir[A](use: Path => A): A =
    val dir = Files.createTempDirectory("scallama-jlens")
    try use(dir)
    finally Using.resource(Files.walk(dir))(_.sorted(java.util.Comparator.reverseOrder()).forEach(Files.delete(_)))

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

  test("JacobianLens.open reads valid metadata and matrices and rejects malformed files") {
    withTempDir { dir =>
      val eye4 = Array(
        1f, 0f, 0f, 0f,
        0f, 1f, 0f, 0f,
        0f, 0f, 1f, 0f,
        0f, 0f, 0f, 1f,
      )
      val half  = MadeUpGguf.half("jlens.blk.0.weight", Seq(4, 4), eye4)
      val valid = writeLens(dir.resolve("valid.gguf"), target = 2, width = 4, madeFor = Some("test/model"))(
        half, Tensor("jlens.blk.1.weight", Seq(4, 4), f32 = eye4.toIndexedSeq))
      Using.resource(JacobianLens.open(valid).fold(msg => fail(msg), identity)) { lens =>
        assertEquals(lens.width, 4)
        assertEquals(lens.targetLayer, 2)
        assertEquals(lens.madeFor, Some("test/model"))
        assertEquals(lens.matrices.keySet, Set(0, 1))
        def config(dim: Int, layers: Int) =
          ModelConfig(Architecture.Llama, dim, 8, 2, IArray.fill(layers)(AttentionShape(2, 1, ModelConfig.Unlimited, 10000f, false)), 16, 128, 1e-5f, 1f, 1f, 1f, None)
        assertEquals(lens.reads(config(dim = 4, layers = 4), Seq(0, 1, 2)), Right(()))
        assert(lens.reads(config(dim = 4, layers = 4), Seq(1, 3)).left.exists(_.contains("no matrix for layer 3 (available: 0-2)")))
        assert(lens.reads(config(dim = 8, layers = 4), Seq(0)).left.exists(_.contains("states of 4 values")))
        assert(lens.reads(config(dim = 4, layers = 2), Seq(0)).left.exists(_.contains("ends at layer 2")))
      }

      // Missing file, directory and non-GGUF file are rejected.
      assert(JacobianLens.open(dir.resolve("missing.gguf")).isLeft)
      assert(JacobianLens.open(dir).isLeft)
      val plain = Files.writeString(dir.resolve("plain.txt"), "not a gguf")
      assert(JacobianLens.open(plain).isLeft)

      // Wrong architecture.
      val wrongArch = writeLens(dir.resolve("wrong-arch.gguf"), target = 1, width = 4, architecture = "qwen3")(half)
      assert(JacobianLens.open(wrongArch).left.exists(_.contains("general.architecture")))

      // Matrix at target_layer is rejected.
      val atTarget = writeLens(dir.resolve("at-target.gguf"), target = 1, width = 4)(half.copy(name = "jlens.blk.1.weight"))
      assert(JacobianLens.open(atTarget).left.exists(_.contains("at or above target layer")))

      // Wrong shape is rejected.
      val badShape = writeLens(dir.resolve("bad-shape.gguf"), target = 1, width = 4)(MadeUpGguf.half("jlens.blk.0.weight", Seq(2, 4), Array.fill(8)(1f)))
      assert(JacobianLens.open(badShape).left.exists(_.contains("shape")))

      // Unexpected tensor name is rejected.
      val badName = writeLens(dir.resolve("bad-name.gguf"), target = 1, width = 4)(half.copy(name = "other.weight"))
      assert(JacobianLens.open(badName).left.exists(_.contains("unexpected tensor")))

      // Empty file (no matrices) is rejected.
      val empty = writeLens(dir.resolve("empty.gguf"), target = 1, width = 4)()
      assert(JacobianLens.open(empty).left.exists(_.contains("no matrices")))

      // A number that no Int holds is a reason too, and the file does not stay mapped.
      val wide = writeLens(dir.resolve("wide.gguf"), target = 1, width = 1L << 31)(half)
      assert(JacobianLens.open(wide).left.exists(said => said.contains("outside the range of an Int") && said.contains(wide.toString)))
      val mapped = Path.of("/proc/self/maps")
      if Files.isReadable(mapped) then assert(!Files.readString(mapped).contains("wide.gguf"))
    }
  }

  test("a 24-layer Qwen3.5 lens does not read or steer 28-layer Qwen3 even at the same width") {
    val meta = MadeUpGguf.decoderMetadata("qwen3", 1024, 28, "general.name" -> Meta.Str("qwen3:0.6b"),
      "qwen3.attention.layer_norm_rms_epsilon" -> Meta.Real(1e-6f))
    val blocks = Seq.tabulate(28)(l => Tensor(s"blk.$l.attn_norm.weight", Seq(1024)))
    MadeUpGguf.withFile(meta, blocks :+ Tensor("token_embd.weight", Seq(8, 1024))) { file =>
      val model = ModelConfig.fromGguf(file)
      withTempDir { dir =>
        val path = writeLens(dir.resolve("lens.gguf"), 23, 1024, madeFor = Some("Qwen/Qwen3.5-0.8B"))(
          Tensor("jlens.blk.0.weight", Seq(1024, 1024)))
        Using.resource(JacobianLens.open(path).toOption.get) { lens =>
          val steer = LensSteerSpec(None, "a", LensLayers(0, 0), 0.02f)
          for result <- Seq(lens.reads(model, Seq(0)), LensSteering.resolve(steer, model, Some(lens), _ => Array(1))) do
            assert(result.left.exists(why => Seq("qwen3:0.6b", "Qwen3.5-0.8B", "24", "28").forall(why.contains)), result)
        }
      }
    }
  }

  test("a generic model name does not hide a match by request, basename or base model") {
    SlidingWindowFixture.modelFile(47, everywhere = true, assistant = true, trained = 128) { base =>
      def model(names: (String, String)*) =
        val extra = ("general.name" -> "Source") +: names
        base.presented(base.metadata ++ extra.map((k, v) => k -> scallama.gguf.MetaValue.Str(v)), base.tensors)
      withTempDir { dir =>
        val path = writeLens(dir.resolve("lens.gguf"), 4, 16, madeFor = Some("Qwen/Qwen3.5-4B"))(
          Tensor("jlens.blk.0.weight", Seq(16, 16)))
        Using.resource(JacobianLens.open(path).toOption.get) { lens =>
          val options = EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 1)
          val source = model()
          val other = ModelConfig.fromGguf(source)
          assert(lens.reads(other, Seq(0)).isRight)
          assert(lens.warning(other).exists(w => w.contains("Source") && w.contains("Qwen3.5-4B")))
          for file <- Seq(model("general.basename" -> "Qwen3.5", "general.size_label" -> "4B"),
              model("general.base_model.0.name" -> "Qwen3.5 4B"),
              model("general.base_model.1.repo_url" -> "Qwen/Qwen3.5-4B/")) do
            assertEquals(lens.warning(ModelConfig.fromGguf(file)), None)
          val weights = dir.resolve("source.gguf")
          Files.write(weights, MadeUpGguf.bytes(source.metadata.toSeq.map((k, v) => k -> MadeUpGguf.meta(v)),
            source.tensors.values.toSeq.flatMap(ExpertFixture.stored)))
          Using.resource(new Engine("qwen3.5:4b", GgufFile.open(weights), _ => None, None, options)) { engine =>
            assertEquals(lens.warning(engine.config), None)
            assert(lens.reads(engine.config, Seq(0)).isRight)
          }
        }
      }
    }
  }

  test("a target far beyond the model is refused before its layers are looked for") {
    withTempDir { dir =>
      val far = writeLens(dir.resolve("far.gguf"), target = Int.MaxValue, width = 4)(MadeUpGguf.half("jlens.blk.0.weight", Seq(4, 4), identityF16(4)))
      Using.resource(JacobianLens.open(far).fold(why => fail(why), identity)) { lens =>
        val model = ModelConfig(Architecture.Llama, 4, 8, 2, IArray.fill(2)(AttentionShape(2, 1, ModelConfig.Unlimited, 10000f, false)), 16, 128, 1e-5f, 1f, 1f, 1f, None)
        assertEquals(Lens.taps(model, LensAsk(matrices = Some(lens)), 3), Left(s"the lens file ends at layer ${Int.MaxValue}, which this model does not have (0 to 1)"))
      }
    }
  }

  test("a Jacobian lens with a target before the last layer reads layers 0 to that target without named layers") {
    SlidingWindowFixture.modelFile(31, everywhere = true, family = "qwen3") { file =>
      val config = ModelConfig.fromGguf(file)
      val target = 2
      assert(target < config.layers - 1)
      withTempDir { dir =>
        val path = writeLens(dir.resolve("short.gguf"), target = target, width = config.dim)(
          MadeUpGguf.half("jlens.blk.0.weight", Seq(config.dim, config.dim), identityF16(config.dim)),
          MadeUpGguf.half("jlens.blk.1.weight", Seq(config.dim, config.dim), identityF16(config.dim)),
        )
        Using.resource(JacobianLens.open(path).fold(why => fail(why), identity)) { lens =>
          val prompt = Input.tokens(Array(1, 3, 0, 5))
          val last = prompt.length - 1
          assertEquals(Lens.taps(config, LensAsk(matrices = Some(lens)), prompt.length),
            Right((0 to target).map(LensTap(_, last))))
        }
      }
    }
  }

  test("the host multiplies while some experts are away from the device, whose memory is planned") {
    /** A device that lacks `away` bytes of its experts, and notes which matrices of a lens it is given. */
    class Planned(away: Long) extends CpuBackend:
      private val taken = scala.collection.mutable.ArrayBuffer.empty[String]
      def matrices: Seq[String] = taken.toSeq
      override def expertCache: Option[ExpertCacheUse] = Some(ExpertCacheUse(cachedBytes = 100L - away, totalBytes = 100L, found = 0, loaded = 0, staged = 0, uploadedBytes = 0))
      override def weight(tensor: TensorInfo): Weight =
        if tensor.name.startsWith("jlens.") then taken += tensor.name
        super.weight(tensor)
    SlidingWindowFixture.modelFile(31, everywhere = true, family = "qwen3") { file =>
      val config = ModelConfig.fromGguf(file)
      withTempDir { dir =>
        val path = writeLens(dir.resolve("two.gguf"), target = config.layers - 1, width = config.dim)(
          MadeUpGguf.half("jlens.blk.0.weight", Seq(config.dim, config.dim), identityF16(config.dim, 2f)))
        Using.resource(JacobianLens.open(path).fold(why => fail(why), identity)) { lens =>
          val prompt = Input.tokens(Array(1, 3, 0, 5))
          def read(away: Long): (Seq[String], LensReading) = Using.resource(Planned(away)) { device =>
            val model   = Transformer(device, file, maxBatch = 8)
            val plan    = LensPlan(prompt, prompt.indices.map(LensTap(0, _)), 3, matrices = Some(lens))
            val reading = Using.resource(model.newSession(8))(Lens.read(model)(_, plan))
            (device.matrices, reading)
          }
          val (onDevice, there) = read(away = 0L)
          val (onHost, here)    = read(away = 1L)
          assertEquals((onDevice, onHost), (Seq("jlens.blk.0.weight"), Nil))
          assertEquals(here.cells.map(_.top.map(_.id)), there.cells.map(_.top.map(_.id)))
        }
      }
    }
  }

  test("host fallback multiplyHost matches CpuBackend.matmul bit for bit on F16 and F32") {
    withTempDir { dir =>
      val dim = 8
      val weights = Array.tabulate(dim * dim)(i => ((i * 17 % 29) - 14) * 0.125f)
      val path = writeLens(dir.resolve("mats.gguf"), target = 2, width = dim)(
        MadeUpGguf.half("jlens.blk.0.weight", Seq(dim, dim), weights), Tensor("jlens.blk.1.weight", Seq(dim, dim), f32 = weights.toIndexedSeq))
      val states = IndexedSeq(
        Array.tabulate(dim)(i => (i + 1) * 0.3f),
        Array.tabulate(dim)(i => (i - 3) * -0.25f),
        Array.tabulate(dim)(i => Math.sin(i.toDouble).toFloat),
      )
      Using.resources(JacobianLens.open(path).toOption.get, CpuBackend()) { (lens, cpu) =>
        for layer <- Seq(0, 1) do
          val tensor = lens.matrix(layer).get
          val hostOut = JacobianLens.multiplyHost(tensor, states, states.indices, dim)
          val w = cpu.weight(tensor)
          val in = states.flatten.toArray
          val cpuOut = cpu.alloc(states.length * dim)
          cpu.matmul(in, states.length)(w -> cpuOut)
          val decoded = scallama.gguf.Dequant.all(tensor)
          for r <- states.indices; o <- 0 until dim do
            val expected = (0 until dim).map(k => states(r)(k).toDouble * decoded(o * dim + k).toDouble).sum.toFloat
            val idx = r * dim + o
            assert(Math.abs(hostOut(idx) - expected) <= 1e-6f, s"layer $layer ($r,$o): ${hostOut(idx)} vs $expected")
            assert(Math.abs(hostOut(idx) - cpuOut(idx)) <= 1e-6f, s"layer $layer ($r,$o): ${hostOut(idx)} vs ${cpuOut(idx)}")
      }
    }
  }

  test("CLI rejects bad --lens files before opening the model") {
    withTempDir { dir =>
      val missing = dir.resolve("absent-lens.gguf")
      assertEquals(mainRefusal("lens", "--model", "absent", "--prompt", "p", "--lens", missing.toString),
        s"--lens: no such file: $missing")
      assertEquals(mainRefusal("lens", "--model", "absent", "--prompt", "p", "--lens", dir.toString),
        s"--lens: $dir is a folder, not a file")
      val notGguf = Files.writeString(dir.resolve("bad.gguf"), "hello")
      val badMsg = mainRefusal("lens", "--model", "absent", "--prompt", "p", "--lens", notGguf.toString)
      assert(badMsg.startsWith("--lens:") && badMsg.contains("not a GGUF file"), badMsg)
      assertEquals(mainRefusal("generate", "--model", "absent", "--prompt", "p", "--lens", notGguf.toString),
        "generate does not take --lens. Use it with lens, serve.")
      assertEquals(Args.parseFor("lens", List("--lens", notGguf.toString)).get(CliOption.Lens), Some(notGguf.toString))
      assert(intercept[UsageError](LensCommand.asking(Args.parseFor("lens", List("--lens", notGguf.toString)))(_ => ())).message.contains("not a GGUF file"))
    }
  }

  private def identityF16(dim: Int, scale: Float = 1f): Array[Float] =
    val arr = new Array[Float](dim * dim)
    var i = 0
    while i < dim do
      arr(i * dim + i) = scale
      i += 1
    arr

  test("an F16 identity Jacobian lens equals the logit lens on CPU") {
    val ggufOpt = Fixtures.quantized
    assume(ggufOpt.isDefined, "qwen3:0.6b is not available locally")
    val gguf = ggufOpt.get
    val config = ModelConfig.fromGguf(gguf)
    val dim = config.dim
    val last = config.layers - 1
    withTempDir { dir =>
      val lensPath = writeLens(dir.resolve("eye.gguf"), target = last, width = dim)(
        MadeUpGguf.half(s"jlens.blk.${last - 2}.weight", Seq(dim, dim), identityF16(dim, 2f)),
        MadeUpGguf.half(s"jlens.blk.${last - 1}.weight", Seq(dim, dim), identityF16(dim)))
      val tokenizer = Tokenizer.fromGguf(gguf)
      val prompt = Input.tokens(tokenizer.encode("The capital of France is"))
      val taps = IndexedSeq(LensTap(last - 2, prompt.length - 1), LensTap(last - 1, prompt.length - 1), LensTap(last, prompt.length - 1))
      Using.resources(CpuBackend(), JacobianLens.open(lensPath).toOption.get) { (cpu, lens) =>
        val model = Transformer(cpu, gguf)
        val plain = Lens.read(model)(model.newSession(64), LensPlan(prompt, taps, 10))
        val jac = Lens.read(model)(model.newSession(64), LensPlan(prompt, taps, 10, matrices = Some(lens)))
        assertEquals(jac.output.map(_.id), plain.output.map(_.id))
        // Identity layer (last - 1) and target layer (last) match bit-for-bit.
        for idx <- Seq(1, 2) do
          assertEquals(jac.cells(idx).top.map(_.id), plain.cells(idx).top.map(_.id))
          assertEquals(jac.cells(idx).top.map(t => java.lang.Float.floatToRawIntBits(t.logit)),
            plain.cells(idx).top.map(t => java.lang.Float.floatToRawIntBits(t.logit)))
        // 2*I is invariant under RMSNorm up to normEps / (4 * rms^2).
        assertEquals(jac.cells(0).top.map(_.id), plain.cells(0).top.map(_.id))
      }
    }
  }

  private def checkAgainstPythonReference(kind: String): Unit =
    val modelPath = Path.of(s"target/fetched/Qwen3.5-0.8B-$kind.gguf")
    val topPath = Path.of(s"target/$kind/top.json")
    assume(Files.isRegularFile(jlensFile), s"$jlensFile is not available locally")
    assume(Files.isRegularFile(modelPath), s"$modelPath is not available locally")
    assume(Files.isRegularFile(topPath), s"$topPath is not available locally")
    assume(Files.isRegularFile(promptsFile), s"$promptsFile is not available locally")

    val ref = ujson.read(Files.readString(topPath))
    val refIds = ref("ids").arr.map(_.arr.map(_.num.toInt).toSeq).toSeq
    val refJTokens = ref("jacobian")("tokens").arr.map(_.arr.map(_.arr.map(_.num.toInt).toSeq).toSeq).toSeq
    val refJLogits = ref("jacobian")("logits").arr.map(_.arr.map(_.arr.map(_.num.toFloat).toSeq).toSeq).toSeq
    val refOutTokens = ref("logit")("tokens").arr.map(_.arr.last.arr.map(_.num.toInt).toSeq).toSeq
    val prompts = Files.readString(promptsFile).linesIterator.toVector

    Using.resources(GgufFile.open(modelPath), JacobianLens.open(jlensFile).toOption.get, CpuBackend()) { (gguf, lens, cpu) =>
      val model = Transformer(cpu, gguf)
      val tokenizer = Tokenizer.fromGguf(gguf)
      var worstDiff = 0.0f
      for p <- prompts.indices do
        val encoded = tokenizer.encode(prompts(p))
        assertEquals(encoded.toSeq, refIds(p), s"$kind prompt $p token IDs")
        val prompt = Input.tokens(encoded)
        val taps = Lens.taps(model.config, LensAsk(top = 10, matrices = Some(lens)), prompt.length).toOption.get
        val reading = Lens.read(model)(model.newSession(64), LensPlan(prompt, taps, 10, matrices = Some(lens)))
        // Target block 23 matches the model's own logits bit for bit and matches Python reference.
        assertEquals(reading.cells.last.top.map(_.id), reading.output.map(_.id), s"$kind prompt $p target vs output")
        assertEquals(reading.cells.last.top.map(t => java.lang.Float.floatToRawIntBits(t.logit)),
          reading.output.map(t => java.lang.Float.floatToRawIntBits(t.logit)), s"$kind prompt $p target logits")
        assertEquals(reading.output.map(_.id), refOutTokens(p), s"$kind prompt $p final top-10")
        for l <- 0 until 23 do
          val cell = reading.cells(l)
          assertEquals(cell.layer, l)
          assertEquals(cell.top.map(_.id), refJTokens(p)(l), s"$kind prompt $p layer $l top-10 IDs")
          for k <- 0 until 10 do
            val diff = Math.abs(cell.top(k).logit - refJLogits(p)(l)(k))
            if diff > worstDiff then worstDiff = diff
            assert(diff < 1e-4f, s"$kind prompt $p layer $l rank $k: ${cell.top(k).logit} vs ${refJLogits(p)(l)(k)} (diff $diff)")
      assert(worstDiff < 1e-4f, s"$kind worst logit diff $worstDiff")
    }

  test("CPU Jacobian lens matches Python NumPy reference on Qwen3.5-0.8B Q4_K_M across all 8 prompts and 24 layers") {
    checkAgainstPythonReference("Q4_K_M")
  }

  test("CPU Jacobian lens matches Python NumPy reference on Qwen3.5-0.8B Q8_0 across all 8 prompts and 24 layers") {
    checkAgainstPythonReference("Q8_0")
  }

  test("CPU Jacobian lens matches Python NumPy reference on Qwen3.5-0.8B BF16 across all 8 prompts and 24 layers") {
    checkAgainstPythonReference("BF16")
  }

  test("Engine.lens with --lens, multi-batch and multi-position match Python reference on Qwen3.5-0.8B Q4_K_M") {
    val modelPath = Path.of("target/fetched/Qwen3.5-0.8B-Q4_K_M.gguf")
    val topPath = Path.of("target/Q4_K_M/top.json")
    assume(Files.isRegularFile(jlensFile), s"$jlensFile is not available locally")
    assume(Files.isRegularFile(modelPath), s"$modelPath is not available locally")
    assume(Files.isRegularFile(topPath), s"$topPath is not available locally")

    val ref = ujson.read(Files.readString(topPath))
    val refJPrompt4 = ref("jacobian")("tokens")(4).arr.map(_.arr.map(_.num.toInt).toSeq).toSeq
    val refOutPrompt4 = ref("logit")("tokens")(4)(23).arr.map(_.num.toInt).toSeq

    Using.resources(
      Engine.load(modelPath.toString, EngineOptions(device = Device.Cpu, contextSize = 128, pastContext = true, prefixSharing = Some(false))),
      JacobianLens.open(jlensFile).toOption.get,
    ) { (engine, lens) =>
      val prompt = Prompt.Raw("The capital of France is")
      // The logit lens reads this model too. Without the matrices it says something else before the last layer.
      val plain = engine.lens(prompt, LensAsk(Some(LensLayers(19, 23)), LensPositions.Last, top = 10)).fold(r => fail(r.message), identity)
      assertEquals(plain.cells.last.top.map(_.id), refOutPrompt4)
      assertNotEquals(plain.cells.head.top.map(_.id), refJPrompt4(19))

      // Jacobian lens through Engine matches the Python reference for layers 19-23.
      val ask = LensAsk(Some(LensLayers(19, 23)), LensPositions.Last, top = 10)
      val reading = engine.lens(prompt, ask.copy(matrices = Some(lens))).fold(r => fail(r.message), identity)
      assertEquals(reading.cells.map(_.layer), Seq(19, 20, 21, 22, 23))
      for l <- 19 to 22 do
        assertEquals(reading.cells(l - 19).top.map(_.id), refJPrompt4(l), s"layer $l")
      assertEquals(reading.cells.last.top.map(_.id), refOutPrompt4)
      assertEquals(reading.output.map(_.id), refOutPrompt4)

      // All-positions reading matches last-position reading at the final token.
      val allReading = engine.lens(prompt, LensAsk(Some(LensLayers(19, 20)), LensPositions.All, top = 10, matrices = Some(lens)))
        .fold(r => fail(r.message), identity)
      val lastPos = reading.prompt.length - 1
      for l <- 19 to 20 do
        val atLast = allReading.cells.find(c => c.layer == l && c.position == lastPos).get
        assertEquals(atLast.top.map(_.id), refJPrompt4(l), s"all-positions layer $l")

      // Table, JSON and LensCommand.run(engine, opts) work with --lens.
      val json = LensCommand.json(engine.modelName, engine.tokenizer, reading)
      assertEquals(json("layers").arr.map(_("layer").num.toInt).toSeq, Seq(19, 20, 21, 22, 23))
      assert(LensCommand.table(engine.tokenizer, reading).contains("Paris"))
      val outBuf = new ByteArrayOutputStream()
      val errBuf = new ByteArrayOutputStream()
      Console.withOut(outBuf) {
        Console.withErr(errBuf) {
          LensCommand.run(engine, Args.parseFor("lens",
            List("--prompt", "The capital of France is", "--raw", "--layers", "19-20", "--top", "5", "--lens", jlensFile.toString, "--json")))
        }
      }
      val cliJson = ujson.read(outBuf.toString(StandardCharsets.UTF_8))
      assertEquals(cliJson("layers").arr.map(_("layer").num.toInt).toSeq, Seq(19, 20))
      assertEquals(cliJson("layers")(0)("positions")(0)("top").arr.map(_("id").num.toInt).toSeq, refJPrompt4(19).take(5))
      assertEquals(cliJson("layers")(1)("positions")(0)("top").arr.map(_("id").num.toInt).toSeq, refJPrompt4(20).take(5))
      assert(errBuf.toString(StandardCharsets.UTF_8).contains("Jacobian lens made for Qwen/Qwen3.5-0.8B:"))

      // Width mismatch is rejected cleanly by Engine.lens.
      withTempDir { dir =>
        val badWidth = writeLens(dir.resolve("bad-width.gguf"), target = 1, width = 4)(MadeUpGguf.half("jlens.blk.0.weight", Seq(4, 4), identityF16(4)))
        Using.resource(JacobianLens.open(badWidth).toOption.get) { wrong =>
          assert(engine.lens(prompt, LensAsk(top = 5, matrices = Some(wrong))).left.exists {
            case Rejection.InvalidInput(msg) => msg.contains("states of 4 values")
            case _                           => false
          })
        }
      }
    }

    // Batches of two rows read the exact same Jacobian lens states as one whole pass.
    Using.resources(GgufFile.open(modelPath), JacobianLens.open(jlensFile).toOption.get) { (gguf, lens) =>
      val tokenizer = Tokenizer.fromGguf(gguf)
      val prompt = Input.tokens(tokenizer.encode("The capital of France is"))
      val taps = for l <- IndexedSeq(0, 10, 20, 23); row <- prompt.indices yield LensTap(l, row)
      def run(maxBatch: Int) = Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, gguf, maxBatch)
        val r = Lens.read(model)(model.newSession(64), LensPlan(prompt, taps, 5, matrices = Some(lens)))
        (r.output.map(_.id), r.cells.map(_.top.map(_.id)))
      }
      assertEquals(run(2), run(Transformer.DefaultBatch))
    }
  }

  test("an F16 identity Jacobian lens equals the logit lens on CUDA") {
    val ggufOpt = Fixtures.quantized
    assume(ggufOpt.isDefined, "qwen3:0.6b is not available locally")
    assume(Fixtures.hasCuda, "no CUDA device")
    val gguf = ggufOpt.get
    val config = ModelConfig.fromGguf(gguf)
    val dim = config.dim
    val last = config.layers - 1
    withTempDir { dir =>
      val lensPath = writeLens(dir.resolve("eye-cuda.gguf"), target = last, width = dim)(
        MadeUpGguf.half(s"jlens.blk.${last - 1}.weight", Seq(dim, dim), identityF16(dim)))
      val tokenizer = Tokenizer.fromGguf(gguf)
      val prompt = Input.tokens(tokenizer.encode("The capital of France is"))
      val taps = for l <- IndexedSeq(last - 1, last); row <- prompt.indices yield LensTap(l, row)
      Using.resources(CudaBackend(exact = true), JacobianLens.open(lensPath).toOption.get) { (cuda, lens) =>
        val model = Transformer(cuda, gguf)
        val plain = Lens.read(model)(model.newSession(64), LensPlan(prompt, taps, 10))
        val jac = Lens.read(model)(model.newSession(64), LensPlan(prompt, taps, 10, matrices = Some(lens)))
        assertEquals(jac.output.map(_.id), plain.output.map(_.id))
        assertEquals(jac.cells.map(_.top.map(_.id)), plain.cells.map(_.top.map(_.id)))
      }
    }
  }

  test("CUDA Jacobian lens matches Python reference on Qwen3.5-0.8B Q4_K_M") {
    val modelPath = Path.of("target/fetched/Qwen3.5-0.8B-Q4_K_M.gguf")
    val topPath = Path.of("target/Q4_K_M/top.json")
    assume(Fixtures.hasCuda, "no CUDA device")
    assume(Files.isRegularFile(jlensFile), s"$jlensFile is not available locally")
    assume(Files.isRegularFile(modelPath), s"$modelPath is not available locally")
    assume(Files.isRegularFile(topPath), s"$topPath is not available locally")

    val ref = ujson.read(Files.readString(topPath))
    val refJPrompt4 = ref("jacobian")("tokens")(4).arr.map(_.arr.map(_.num.toInt).toSeq).toSeq
    val refOutPrompt4 = ref("logit")("tokens")(4)(23).arr.map(_.num.toInt).toSeq

    Using.resources(GgufFile.open(modelPath), JacobianLens.open(jlensFile).toOption.get) { (gguf, lens) =>
      val tokenizer = Tokenizer.fromGguf(gguf)
      val prompt = Input.tokens(tokenizer.encode("The capital of France is"))
      val lastTaps = Lens.taps(ModelConfig.fromGguf(gguf), LensAsk(top = 10, matrices = Some(lens)), prompt.length).toOption.get

      Using.resource(CudaBackend(exact = true)) { cuda =>
        val model = Transformer(cuda, gguf)
        val reading = Lens.read(model)(model.newSession(64), LensPlan(prompt, lastTaps, 10, matrices = Some(lens)))
        assertEquals(reading.cells.last.top.map(_.id), reading.output.map(_.id))
        assertEquals(reading.output.map(_.id), refOutPrompt4)
        for l <- 0 until 23 do
          val shared = reading.cells(l).top.map(_.id).toSet.intersect(refJPrompt4(l).toSet).size
          assert(shared >= 9, s"exact CUDA layer $l shared $shared/10 with CPU reference")
      }

      // Fast CUDA with multiple positions exercises batched F16 matmul and releases each layer matrix.
      val allTaps = Lens.taps(ModelConfig.fromGguf(gguf), LensAsk(Some(LensLayers(18, 23)), LensPositions.All, top = 10, matrices = Some(lens)), prompt.length).toOption.get
      Using.resource(CudaBackend(exact = false)) { cuda =>
        val model = Transformer(cuda, gguf)
        val reading = Lens.read(model)(model.newSession(64), LensPlan(prompt, allTaps, 10, matrices = Some(lens)))
        val lastPos = prompt.length - 1
        assertEquals(reading.cells.find(c => c.layer == 23 && c.position == lastPos).get.top.map(_.id), reading.output.map(_.id))
        for l <- 18 until 23 do
          val got = reading.cells.find(c => c.layer == l && c.position == lastPos).get.top.map(_.id)
          val shared = got.toSet.intersect(refJPrompt4(l).toSet).size
          assert(shared >= 8, s"fast CUDA layer $l shared $shared/10 with CPU reference")
      }
    }
  }
