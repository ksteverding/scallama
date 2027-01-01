package scallama.model

import scallama.{CardSuite, Device, Engine, EngineOptions, Fixtures, LensCommand, Prompt, Rejection}
import scallama.backend.{Backend, CpuBackend}
import scallama.cuda.CudaBackend
import scallama.gguf.GgufFile
import scallama.tokenizer.Tokenizer
import scala.concurrent.duration.Duration
import scala.util.Using

/** The logit lens: that the lens of the last layer is the model's own distribution, bit for
  * bit, on every family it reads that is here; that the answer to a plain question rises in the
  * late layers; which families it refuses; and the shape of what it puts out.
  */
class LensSuite extends CardSuite:
  override val cardLimit = Duration(10, "min")

  private val text = "The capital of France is"

  private def file(name: String): Option[GgufFile] = ModelStore.resolve(name).toOption.map(GgufFile.open)

  private def tokens(gguf: GgufFile): Array[Int] =
    val tokenizer = Tokenizer.fromGguf(gguf)
    tokenizer.bos.toArray ++ tokenizer.encode(text)

  private def bits(values: Array[Float]): Seq[Int] = values.toSeq.map(java.lang.Float.floatToRawIntBits)

  /** The model's own logits after the prompt, and the lens's of its last layer at the last
    * position and of the same layer at every position, each from a session of its own.
    */
  private def compare(backend: Backend, gguf: GgufFile, name: String): Unit =
    val model  = Transformer(backend, gguf)
    val prompt = Input.tokens(tokens(gguf))
    val last   = model.config.layers - 1
    val own    = model.newSession(256).eval(prompt).clone()
    val (out, read) = model.lensPass(model.newSession(256), prompt, IndexedSeq(LensTap(last, prompt.length - 1)))((_, _, logits) => logits.clone())
    val lensed      = read.head
    assertEquals(bits(out), bits(own), s"$name: the logits of the lens pass are not the model's")
    assertEquals(bits(lensed), bits(own), s"$name: the lens of the last layer is not the model's own distribution")
    // Asking for other positions must leave every bit of the last row alone.
    val all = model.lensPass(model.newSession(256), prompt, prompt.indices.map(LensTap(last, _)))((_, _, logits) => logits.clone())(1)
    assertEquals(bits(all.last), bits(own), s"$name: the last layer read with every position")

  private def onCpu(name: String): Unit =
    val gguf = file(name)
    assume(gguf.isDefined, s"$name is not available locally")
    Using.resource(gguf.get)(compare(CpuBackend(), _, name))

  private def onCuda(name: String, exact: Boolean): Unit =
    val gguf = file(name)
    assume(gguf.isDefined, s"$name is not available locally")
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resources(gguf.get, CudaBackend(exact = exact))((gguf, cuda) => compare(cuda, gguf, name))

  // Larger models from several families: Qwen3, Llama (Llama 3 and Mistral), Gemma 3, Granite,
  // Qwen2, Qwen3-VL (in text) and Gemma 4 without per-layer inputs.
  // On the CPU every weight is held as floats, within the 6 GB of the tests: llama3.2:1b does not always fit.
  private val Cpu  = Seq("qwen3:0.6b", "gemma3:1b")
  private val Cuda = Seq("qwen3:0.6b", "llama3.2:1b", "gemma3:1b", "granite4.2:3b", "deepseek-r1:1.5b", "qwen3-vl:4b", "mistral:7b", "gemma4:12b")

  for name <- Cpu do test(s"the lens of the last layer is the model's own distribution on the CPU: $name")(onCpu(name))
  for name <- Cuda do test(s"the lens of the last layer is the model's own distribution on CUDA: $name")(onCuda(name, exact = false))
  for name <- Cuda.take(3) do test(s"the lens of the last layer is the model's own distribution on exact CUDA: $name")(onCuda(name, exact = true))

  test("the answer rises in the late layers: Paris after 'The capital of France is'") {
    val gguf = file("llama3.2:1b")
    assume(gguf.isDefined, "llama3.2:1b is not available locally")
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resources(gguf.get, CudaBackend()) { (gguf, cuda) =>
      val model     = Transformer(cuda, gguf)
      val tokenizer = Tokenizer.fromGguf(gguf)
      val prompt    = Input.tokens(tokens(gguf))
      val layers    = model.config.layers
      val (own, tops) = model.lensPass(model.newSession(256), prompt, (0 until layers).map(LensTap(_, prompt.length - 1)))((_, _, logits) => Lens.top(logits, 1).head)
      val answer = Lens.top(own, 1).head
      assertEquals(tokenizer.decode(Seq(answer.id)).trim, "Paris")
      assertEquals(tops.last.id, answer.id)
      // Somewhere in the first half the lens leans elsewhere, and the answer is likelier at the end than there.
      val early = tops.take(layers / 2)
      assert(early.exists(_.id != answer.id), s"every layer already says ${answer.id}")
      assert(early.map(_.probability).min < tops.last.probability)
    }
  }

  test("the lens reads text decoders and refuses embedding models") {
    def refusal(name: String): Option[Option[String]] = file(name).map(f => Using.resource(f)(f => Lens.refusal(ModelConfig.fromGguf(f))))
    val refused = Seq("qwen3-embedding:0.6b" -> "vectors")
    val read    = Seq("qwen3.5:0.8b", "qwen4:latest", "mistral-5-nano:latest", "inkling-2-mini:latest", "nemotron-3.5-lightning:30b", "lfm2.5:24b", "lfm3:1.7b", "gemma4:e2b", "ministral-3:14b", "muse-glimmer-1.5:30b", "qwen3:0.6b", "llama3.2:1b", "gemma3:1b", "granite4.2:3b", "qwen3-vl:4b")
    val checked = refused.flatMap((name, why) => refusal(name).map(r => assert(r.exists(_.contains(why)), s"$name: $r"))) ++
      read.flatMap(name => refusal(name).map(r => assertEquals(r, None, name)))
    assume(checked.nonEmpty, "none of the models is available locally")
  }

  test("layers, positions and top are checked against the model and the prompt") {
    val gguf = Fixtures.quantized
    assume(gguf.isDefined, "qwen3:0.6b is not available locally")
    val config = ModelConfig.fromGguf(gguf.get)
    val layers = config.layers
    assertEquals(Lens.taps(config, LensAsk(), 7), Right((0 until layers).map(LensTap(_, 6))))
    assertEquals(Lens.taps(config, LensAsk(Some(LensLayers(2, 3)), LensPositions.All), 2), Right(IndexedSeq(LensTap(2, 0), LensTap(2, 1), LensTap(3, 0), LensTap(3, 1))))
    assertEquals(Lens.taps(config, LensAsk(Some(LensLayers(1, 1)), LensPositions.Selected(Seq(4))), 7), Right(IndexedSeq(LensTap(1, 4))))
    assert(Lens.taps(config, LensAsk(Some(LensLayers(0, layers))), 7).isLeft)
    assert(Lens.taps(config, LensAsk(positions = LensPositions.Selected(Seq(7))), 7).isLeft)
    assertEquals(Lens.taps(config, LensAsk(Some(LensLayers.Selected(Seq(3, 1))), LensPositions.Selected(Seq(5, 2))), 7),
      Right(IndexedSeq(LensTap(1, 2), LensTap(1, 5), LensTap(3, 2), LensTap(3, 5))))
    assertEquals(Lens.taps(config, LensAsk(Some(LensLayers.Every(layers - 1))), 7), Right(IndexedSeq(LensTap(0, 6), LensTap(layers - 1, 6))))
    // Three tokens of an answer behind seven of a prompt: the first was chosen at the prompt's last position.
    assertEquals(Lens.taps(config, LensAsk(Some(LensLayers(0, 0)), LensPositions.Generated), 7, after = 2), Right(IndexedSeq(LensTap(0, 6), LensTap(0, 7), LensTap(0, 8))))
    for wrong <- Seq(Nil, Seq(1, 1), Seq(-1), Seq(layers)) do assert(Lens.taps(config, LensAsk(Some(LensLayers.Selected(wrong))), 7).isLeft, wrong)
    assertEquals(Lens.taps(config, LensAsk(positions = LensPositions.Selected(0 to 7)), 7), Left("8 positions are named, more than the 7 of the prompt"))
    assert(Lens.taps(config, LensAsk(top = 0), 7).isLeft)
    assert(Lens.taps(config, LensAsk(), 0).isLeft)
    assertEquals(Lens.taps(config, LensAsk(Some(LensLayers(0, 0)), LensPositions.Latest(2)), 7), Right(IndexedSeq(LensTap(0, 5), LensTap(0, 6))))
    assertEquals(Lens.taps(config, LensAsk(positions = LensPositions.Latest(8)), 7), Lens.taps(config, LensAsk(positions = LensPositions.All), 7))
    // A reading keeps 2^20 tokens, the model's own output among them. Of a long prompt that is one layer, but not all.
    val top  = 1024.min(config.vocabSize)
    val long = (1 << 20) / top - 1
    assert(Lens.taps(config, LensAsk(positions = LensPositions.All, top = top), long).left.exists(_.contains("--top")))
    assert(Lens.taps(config, LensAsk(Some(LensLayers(0, 0)), LensPositions.All, top = top), long).isRight)
  }

  test("a pass cut into batches reads the same states as one that is not") {
    val gguf = Fixtures.quantized
    assume(gguf.isDefined, "qwen3:0.6b is not available locally")
    val prompt = Input.tokens(tokens(gguf.get))
    val taps   = for l <- IndexedSeq(0, 13, 27); row <- prompt.indices yield LensTap(l, row)
    // Batches of two rows, so that the pass of this prompt goes through each layer in several.
    def read(maxBatch: Int): (Seq[Int], Seq[Seq[Int]]) =
      val model = Transformer(CpuBackend(), gguf.get, maxBatch)
      assert(maxBatch >= prompt.length || prompt.length > model.maxBatch && prompt.length <= model.maxPass)
      val (own, states) = model.lensPass(model.newSession(256), prompt, taps)((_, _, logits) => Lens.top(logits, 3).map(_.id))
      (Lens.top(own, 3).map(_.id), states)
    val (whole, cut) = (read(Transformer.DefaultBatch), read(2))
    assertEquals(cut, whole)
  }

  test("JSON: layers by positions by top tokens, with id, text, probability and logit") {
    val gguf = Fixtures.quantized
    assume(gguf.isDefined, "qwen3:0.6b is not available locally")
    val model     = Transformer(CpuBackend(), gguf.get)
    val tokenizer = Tokenizer.fromGguf(gguf.get)
    val prompt    = Input.tokens(tokens(gguf.get))
    val taps      = Lens.taps(model.config, LensAsk(Some(LensLayers(25, 27)), LensPositions.All, 3), prompt.length).toOption.get
    val reading   = Lens.read(model)(model.newSession(256), LensPlan(prompt, taps, 3))
    val json      = LensCommand.json("qwen3:0.6b", tokenizer, reading)
    assertEquals(json("prompt").arr.map(_("id").num.toInt).toSeq, prompt.toSeq.flatMap(_.fold(Option(_))((_, _) => None)))
    assertEquals(json("layers").arr.map(_("layer").num.toInt).toSeq, Seq(25, 26, 27))
    for layer <- json("layers").arr do
      assertEquals(layer("positions").arr.map(_("position").num.toInt).toSeq, prompt.indices)
      for position <- layer("positions").arr; top = position("top").arr do
        assertEquals(top.length, 3)
        assert(top.forall(t => Set("id", "text", "probability", "logit").subsetOf(t.obj.keySet)))
        assert(top.map(_("probability").num).sliding(2).forall(p => p(0) >= p(1)))
    assertEquals(json("output")("top").arr.map(_("id").num.toInt).toSeq, json("layers").arr.last("positions").arr.last("top").arr.map(_("id").num.toInt).toSeq)
    val table = LensCommand.table(tokenizer, reading)
    assert(table.contains("output"), table)
  }

  test("a lens prompt longer than the slot context is a context overflow, not an internal failure") {
    val gguf = file("qwen3:0.6b")
    assume(gguf.isDefined, "qwen3:0.6b is not available locally")
    Using.resource(Engine.load(gguf.get.path.toString,
        EngineOptions(device = Device.Cpu, contextSize = 512, pastContext = true, prefixSharing = Some(false)))) { engine =>
      val prompt = Prompt.Raw("The capital of France is " * 200)
      val length = engine.promptLength(prompt).toOption.get
      assert(length > 512, length)
      val result = engine.lens(prompt, LensAsk(top = 1))
      assert(result.left.exists {
        case Rejection.ContextOverflow(needed, available) => needed == length && available == 512
        case _                                            => false
      }, result)
    }
  }

  test("a token's text is shown printably") {
    assertEquals(LensCommand.printable(" Paris\n\t\u0001"), "·Paris\\n\\t\\u0001")
  }

  test("the output projections of a reading are counted as the pass makes them") {
    val gguf = Fixtures.quantized
    assume(gguf.isDefined, "qwen3:0.6b is not available locally")
    val config = ModelConfig.fromGguf(gguf.get)
    val last   = config.layers - 1
    for layers <- Seq(Seq(last), Seq(0), Seq(0, 3, last)); rows <- Seq(1, Transformer.MaxLogitRows, Transformer.MaxLogitRows + 1, 100) do
      val taps = for layer <- layers.toIndexedSeq; row <- 0 until rows yield LensTap(layer, row)
      assertEquals(Lens.projections(config, layers, rows), Lens.groups(taps, last).length, (layers, rows))
  }
