package scallama.model

import java.nio.{ByteBuffer, ByteOrder}
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import scallama.{CardSuite, Fixtures}
import scallama.backend.{AxisPositions, CpuBackend, KvLayout, RopePairing, Span}
import scallama.cuda.CudaBackend
import scallama.gguf.GgufFile
import scallama.sampling.{Sampler, SamplingParams}
import scala.util.{Random, Using}

private[scallama] object SlidingWindowFixture:
  val context = 64
  val batch   = 4
  val window  = 3
  val headDim = 8
  val dim     = 2 * headDim
  val vocab   = 17
  def tokens(n: Int, seed: Int): Array[Int] = Array.tabulate(n)(i => (seed + 7 * i) % vocab)

  /** Read the one-shot embedding rows before pooling discards their order. */
  def independentStates(cpu: CpuBackend, file: GgufFile, inputs: Array[Input], projected: Boolean): Array[Float] =
    val config = ModelConfig.fromGguf(file)
    val weights = Weights[cpu.type](cpu, file, config)
    val stack = Layers[cpu.type](weights, config, batch)
    WholeText[cpu.type, stack.type](stack, config, batch).independent(cpu.alloc(batch * config.dim), inputs, projected)

  /** @param everywhere every layer sees every position and caches keys of its own
    * @param attentionShape optional query head count and head width for the single KV head
    */
  def modelFile[A](seed: Long, decision: Boolean = false, everywhere: Boolean = false, trained: Int = context,
      assistant: Boolean = false, constantOutput: Boolean = false, routedFirst: Boolean = false, family: String = "gemma4",
      independent: Boolean = false, projection: Option[Int] = None, declareWidth: Boolean = true, vocabulary: Int = vocab,
      eos: Int = 0, pooling: Option[Int] = None, firstToken: String = "a", tokenizerVocabulary: Int = -1, bos: Option[Int] = None,
      attentionShape: Option[(Int, Int)] = None, noncausal: Boolean = false, declaredProjection: Option[Int] = None, turned: Option[String] = None,
      fullLayers: Int = 5, seen: Int = window)(run: GgufFile => A): A =
    val words = if tokenizerVocabulary < 0 then vocabulary else tokenizerVocabulary
    val gemmaPattern = family == "gemma3" && !everywhere
    val layers = if everywhere then fullLayers else if gemmaPattern then 7 else 5
    val (queryHeads, keyWidth) = attentionShape.getOrElse((2, headDim))
    val queryWidth = queryHeads * keyWidth
    val settings = Seq("block_count" -> layers, "embedding_length" -> dim, "feed_forward_length" -> dim,
      "attention.head_count" -> queryHeads, "attention.head_count_kv" -> 1, "attention.shared_kv_layers" -> (if everywhere || independent then 0 else 2),
      "attention.sliding_window" -> seen, "context_length" -> trained) ++
      attentionShape.map(_ => "attention.key_length" -> keyWidth) ++
      pooling.map("pooling_type" -> _) ++ declaredProjection.orElse(projection.filter(_ => declareWidth)).map("embedding_length_out" -> _) ++ Option.when(routedFirst)(Seq("expert_count" -> 4, "expert_used_count" -> 2, "expert_feed_forward_length" -> dim)).toSeq.flatten
    val outputWidth = if family == "gemma-embedding2" then projection.getOrElse(dim) else vocabulary
    val classifier = projection.filter(_ => family != "gemma-embedding2").map(width => "cls.output.weight" -> Seq(width, dim))
    val tensors = classifier.toSeq ++ Seq("token_embd.weight" -> Seq(vocabulary, dim), "output.weight" -> Seq(outputWidth, dim), "output_norm.weight" -> Seq(dim)) ++
      (0 until layers).flatMap { l =>
        val owned = Seq("attn_k", "attn_v").filter(_ => independent || everywhere || l < 3).map(_ -> Seq(keyWidth, dim))
        val norms = Seq("attn_norm", "ffn_norm").map(_ -> Seq(dim)) ++
          Option.when(family == "qwen3")(Seq("attn_q_norm", "attn_k_norm").map(_ -> Seq(keyWidth))).toSeq.flatten
        val matrices = Seq("attn_q" -> Seq(queryWidth, dim), "attn_output" -> Seq(dim, queryWidth)) ++
          Seq("ffn_gate", "ffn_up", "ffn_down").map(_ -> Seq(dim, dim))
        val experts = if routedFirst && l == 0 then
          Seq("ffn_gate_inp" -> Seq(4, dim)) ++ Seq("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps").map(_ -> Seq(4, dim, dim))
        else Nil
        (owned ++ norms ++ matrices ++ experts).map((name, shape) => s"blk.$l.$name.weight" -> shape)
      } ++ (if !assistant then Nil else Seq("nextn.pre_projection.weight" -> Seq(dim, 2 * dim),
        "nextn.post_projection.weight" -> Seq(dim, dim), "blk.0.attn_q_norm.weight" -> Seq(keyWidth),
        "blk.0.post_attention_norm.weight" -> Seq(dim), "blk.0.post_ffw_norm.weight" -> Seq(dim),
        "blk.0.layer_output_scale.weight" -> Seq(1)))
    val tokenizer = assistant || pooling.isDefined
    val count = settings.size + 1 + (if decision then 1 else 0) + (if gemmaPattern then 0 else 1) + (if tokenizer then 4 else 0) + bos.fold(0)(_ => 2) +
      (if noncausal then 1 else 0) + turned.fold(0)(_ => 7)
    tensorFile(seed, tensors, count, constantOutput, firstToken.length * 4 + layers * 1024, turned) { (bytes, string) =>
      string("general.architecture")
      bytes.putInt(8)
      string(family)
      settings.foreach { (key, value) =>
        string(s"$family.$key")
        bytes.putInt(5).putInt(value)
      }
      if noncausal then
        string(s"$family.attention.causal")
        bytes.putInt(7).put(0.toByte): Unit
      turned.foreach { name =>
        val width = tensors.find(_._1 == name).get._2.last
        for (key, value) <- Seq("transform" -> "normalized-sylvester-walsh-hadamard", "axis" -> "input-last-dimension", "sign_mode" -> "explicit") do
          string(s"prism.hadamard.$key")
          bytes.putInt(8)
          string(value)
        string("prism.hadamard.block_size")
        bytes.putInt(5).putInt(2)
        string("prism.hadamard.weight_names")
        bytes.putInt(9).putInt(8).putLong(1L)
        string(name)
        string("prism.hadamard.sign_widths")
        bytes.putInt(9).putInt(5).putLong(1L).putInt(width)
        string("prism.hadamard.sign_values")
        bytes.putInt(9).putInt(5).putLong(width.toLong)
        (0 until width).foreach(i => bytes.putInt(if i % 2 == 0 then -1 else 1))
      }
      if decision then
        string("gemma4.decision.type")
        bytes.putInt(8)
        string("kev")
      if tokenizer then
        string("tokenizer.ggml.model")
        bytes.putInt(8)
        string("gpt2")
        string("tokenizer.ggml.tokens")
        bytes.putInt(9).putInt(8).putLong(words)
        val markers = Option.when(gemmaPattern)(Map(vocabulary - 2 -> "<start_of_image>", vocabulary - 1 -> "<end_of_image>")).getOrElse(Map.empty)
        (0 until words).foreach(i => string(markers.getOrElse(i, if i == 0 then firstToken else ('a' + i).toChar.toString)))
        string("tokenizer.ggml.token_type")
        bytes.putInt(9).putInt(5).putLong(words)
        (0 until words).foreach(_ => bytes.putInt(1))
        string("tokenizer.ggml.eos_token_id")
        bytes.putInt(5).putInt(eos): Unit
        bos.foreach { id =>
          string("tokenizer.ggml.add_bos_token")
          bytes.putInt(7).put(1.toByte)
          string("tokenizer.ggml.bos_token_id")
          bytes.putInt(5).putInt(id): Unit
        }
      if !gemmaPattern then
        string(s"$family.attention.sliding_window_pattern")
        bytes.putInt(9).putInt(5).putLong(layers)
        (if everywhere then Seq.fill(layers)(0) else Seq(1, 1, 0, 1, 0)).foreach(bytes.putInt)
    }(run)

  /** A square SigLIP tower with one transformer block and four pooled image rows. */
  def gemmaProjector[A](run: GgufFile => A): A =
    val width = 8
    val numbers = Seq("patch_size" -> 1, "image_size" -> 4, "projector.scale_factor" -> 2,
      "embedding_length" -> width, "attention.head_count" -> 2, "block_count" -> 1)
    val linear = Seq("attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_down").flatMap { name =>
      Seq(s"v.blk.0.$name.weight" -> Seq(width, width), s"v.blk.0.$name.bias" -> Seq(width))
    }
    val norms = Seq("v.blk.0.ln1", "v.blk.0.ln2", "v.post_ln").flatMap(n => Seq(s"$n.weight" -> Seq(width), s"$n.bias" -> Seq(width)))
    val tensors = linear ++ norms ++ Seq("v.patch_embd.weight" -> Seq(width, 3), "v.patch_embd.bias" -> Seq(width),
      "v.position_embd.weight" -> Seq(16, width), "mm.soft_emb_norm.weight" -> Seq(width), "mm.input_projection.weight" -> Seq(dim, width))
    tensorFile(1, tensors, numbers.size + 1, false) { (bytes, string) =>
      string("clip.vision.projector_type")
      bytes.putInt(8)
      string("gemma3")
      numbers.foreach { (key, value) => string(s"clip.vision.$key"); bytes.putInt(5).putInt(value): Unit }
    }(run)

  private[scallama] def tensorFile[A](seed: Long, tensors: Seq[(String, Seq[Int])], count: Int, constantOutput: Boolean = false,
      metadataBytes: Int = 0, turned: Option[String] = None, fixedValues: Map[String, Float] = Map.empty)
      (metadata: (ByteBuffer, String => Unit) => Unit)(run: GgufFile => A): A =
    val offsets = tensors.scanLeft(0)((at, t) => at + Math.ceilDiv(t._2.product * 4, 32) * 32)
    val bytes = ByteBuffer.allocate(8192 + metadataBytes + offsets.last).order(ByteOrder.LITTLE_ENDIAN)
    def string(value: String): Unit =
      val data = value.getBytes(StandardCharsets.UTF_8)
      bytes.putLong(data.length).put(data): Unit
    bytes.putInt(0x46554747).putInt(3).putLong(tensors.size).putLong(count)
    metadata(bytes, string)
    tensors.lazyZip(offsets).foreach { (tensor, offset) =>
      string(tensor(0))
      bytes.putInt(tensor(1).length)
      tensor(1).reverse.foreach(d => bytes.putLong(d))
      bytes.putInt(0).putLong(offset)
    }
    val first = Math.ceilDiv(bytes.position(), 32) * 32
    val rng = Random(seed)
    tensors.lazyZip(offsets).foreach { case ((name, shape), offset) =>
      bytes.position(first + offset)
      val values = Array.fill(shape.product) {
        fixedValues.getOrElse(name, if constantOutput && name == "output.weight" then 0f else if name.contains("norm") then 1f else (rng.nextGaussian() * 0.17).toFloat)
      }
      if turned.contains(name) then
        val scale = (1.0 / Math.sqrt(2.0)).toFloat
        for i <- values.indices by 2 do
          val (a, b) = (values(i), values(i + 1))
          values(i) = (b - a) * scale
          values(i + 1) = (-a - b) * scale
      values.foreach(bytes.putFloat)
    }
    val path = Files.createTempFile("scallama-window", ".gguf")
    try
      Files.write(path, bytes.array.take(bytes.position()))
      Using.resource(GgufFile.open(path))(run)
    finally Files.delete(path)

class SlidingWindowSuite extends CardSuite:
  import SlidingWindowFixture.*

  test("physical cache allocation and reads across each seam match dense storage") {
    val cpu = CpuBackend()
    for w <- Seq(1, 3, 9); n <- Seq(1, 4, 7) do
      val layout = KvLayout.windowed(context, Vector(2, 2, 0), Vector(w, Int.MaxValue, w))(_ => n)
      val cache = cpu.kvCache(layout)
      val ring = w - 1 + n
      assertEquals(cache.k.map(_.length).toList, List(2 * ring, 2 * context, 0))
      assertEquals(cpu.kvCacheBytes(layout), 2L * 4 * cache.k.map(_.length).sum)
      val dense = cpu.kvCache(context, Seq(2))
      for pos <- 0 until context by n do
        val count = Math.min(n, context - pos)
        val span = Span(1, count, pos, causal = pos % 2 == 0)
        val q = Fixtures.randomVector((1 + n) * 2, pos)
        val v = Fixtures.randomVector(q.length, 99 + pos)
        def output(c: cpu.KvCache) =
          cpu.kvStore(c, 0, span, q, v)
          val out = cpu.alloc(q.length)
          cpu.attention(q, c, 0, span, 1, 1, 2, 0.7f, w, out)
          out.toList
        assertEquals(output(cache), output(dense))
  }

  test("batched logits and states agree through wraps, borrowed KV and bidirectional prefill") {
    modelFile(17) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = batch)
      val dense = Transformer(CpuBackend(), file, maxBatch = context)
      assertEquals(model.cacheBytes(context), 2L * 4 * headDim * (context + (window - 1 + batch) + (window - 1 + model.maxPass)))
      assertEquals(dense.cacheBytes(context), 2L * 4 * headDim * 3 * context)
      val (a, b) = (model.newSession(context), model.newSession(context - 3))
      val (x, y) = (dense.newSession(context), dense.newSession(context - 3))
      for (an, bn) <- Seq((4, 1), (1, 3), (1, 1), (1, 1), (11, 3), (1, 1), (1, 1)) do
        val aa = Input.tokens(tokens(an, a.position))
        val bb = Input.tokens(tokens(bn, 3 + b.position))
        val got = model.evalTogether(Seq(a -> aa, b -> bb))
        val ref = dense.evalTogether(Seq(x -> aa, y -> bb))
        assertEquals(got.map(_.toList), ref.map(_.toList))
      val prompt = Input.tokens(tokens(25, 2))
      assertEquals(a.states(prompt).toList, x.states(prompt).toList)
      val image = SourceId(3, Reading.Together)
      val block = Array.tabulate(batch)(Input.row(image, _))
      val source = Rows(Fixtures.randomVector(batch * dim, 91))
      val start = a.position + 3
      val shown = prompt.take(3) ++ block ++ prompt.take(3)
      assertEquals(a.eval(shown, _ => source).toList, x.eval(shown, _ => source).toList)
      assertEquals(a.evalEach(tokens(3, 10)).map(_.toList), x.evalEach(tokens(3, 10)).map(_.toList))
      assertEquals(x.truncate(start + 2), start)
      assertEquals(a.truncate(start + 2), 0)
    }
  }

  test("a rewind retains precisely the history still in the ring across successive branches") {
    modelFile(44) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = batch)
      val dense = Transformer(CpuBackend(), file, maxBatch = context)
      val a = model.newSession(context)
      val b = dense.newSession(context)
      def advance(n: Int, seed: Int): Unit =
        val in = Input.tokens(tokens(n, seed))
        assertEquals(a.eval(in).toList, b.eval(in).toList)
      advance(6, 1)
      assertEquals(a.truncate(1), b.truncate(1)) // exactly full, no eviction yet
      advance(12, 5)
      assertEquals(a.truncate(10), b.truncate(10))
      advance(1, 3)
      assertEquals(a.truncate(9), b.truncate(9))
      assertEquals(a.truncate(8), 0) // still governed by the high water of 13
      b.truncate(0)
      advance(14, 6)
      assertEquals(a.truncate(0), 0)
      b.truncate(0)
      val image = SourceId(1, Reading.Together)
      val source = Rows(Fixtures.randomVector(batch * dim, 27))
      val shown = Input.tokens(tokens(8, 3)) ++ Array.tabulate(batch)(Input.row(image, _))
      assertEquals(a.eval(shown, _ => source).toList, b.eval(shown, _ => source).toList)
      assertEquals(a.truncate(10), 8)
      assertEquals(b.truncate(10), 8)
      advance(3, 9)
    }
  }

  test("decision sessions retain marked prefixes after long branches") {
    modelFile(34, decision = true) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = batch)
      assertEquals(model.cacheBytes(context), 2L * 4 * headDim * 3 * context)
      val session = model.newSession(context)
      val prefix = Input.tokens(tokens(8, 3))
      session.eval(prefix)
      session.mark()
      session.eval(Input.tokens(tokens(24, 5)))
      assertEquals(session.truncate(prefix.length), prefix.length)
      val branch = Input.tokens(tokens(7, 2))
      assertEquals(session.eval(branch).toList, model.newSession(context).eval(prefix ++ branch).toList)
    }
  }

  test("speculative rejection and a reused draft replay an evicted prefix") {
    modelFile(51) { file => modelFile(72) { other =>
      val target = Transformer(CpuBackend(), file, maxBatch = 1).newSession(context)
      val draft  = Transformer(CpuBackend(), other, maxBatch = 1).newSession(context)
      val ref    = Transformer(CpuBackend(), file, maxBatch = context).newSession(context)
      val prompt = tokens(12, 1)
      Seq(target, draft).foreach(_.eval(Input.tokens(prompt ++ tokens(14, 7))))
      val stats = SpeculativeGenerator.Stats()
      val actual = SpeculativeGenerator.tokens(target, draft, prompt, Sampler(SamplingParams.Greedy), 12, Set.empty, 8, 0.0, stats).toList
      def best(logits: Array[Float]): Int = logits.indices.maxBy(logits(_))
      val first = best(ref.eval(Input.tokens(prompt)))
      val expected = Iterator.iterate(first)(t => best(ref.eval(Array(Input.token(t))))).take(12).toList
      assertEquals(actual, expected)
      assert(stats.accepted < stats.drafted)
    }}
  }

  test("a rejected first proposal on a small ring keeps the rows it must rewind to") {
    modelFile(51, constantOutput = true) { file =>
      modelFile(72) { other =>
        val attended = scala.collection.mutable.ArrayBuffer.empty[Int]
        val targetBackend = new CpuBackend():
          override def attention(q: Buf, cache: KvCache, layer: Int, span: Span, heads: Int, kvHeads: Int, headDim: Int, scale: Float, window: Int, out: Buf, sinks: Option[Weight], cap: Option[Float]): Unit =
            if layer == 0 then attended += span.n
            super.attention(q, cache, layer, span, heads, kvHeads, headDim, scale, window, out, sinks, cap)
        val draftBackend = new CpuBackend():
          override def read(src: Buf, offset: Int, dst: Array[Float]): Unit =
            super.read(src, offset, dst)
            if dst.length == vocab then
              java.util.Arrays.fill(dst, -100f)
              dst(1) = 100f
        val target = Transformer(targetBackend, file, maxBatch = batch)
        val draft = Transformer(draftBackend, other, maxBatch = batch)
        val targetSession = target.newSession(context)
        val draftSession = draft.newSession(context)
        try
          val stats = SpeculativeGenerator.Stats()
          val prompt = tokens(3, 1)
          val produced = SpeculativeGenerator.tokens(targetSession, draftSession, prompt, Sampler(SamplingParams.Greedy), 8, Set.empty, 5, 0.0, stats).take(1).toList
          assertEquals(produced, List(0))
          assertEquals(attended.count(_ == prompt.length), 1, attended.toList.toString)
        finally
          targetSession.release()
          draftSession.release()
          targetBackend.close()
          draftBackend.close()
      }
    }
  }

  test("a failed multi-chunk pass discards a partially overwritten cache") {
    modelFile(17) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = batch)
      val session = model.newSession(context)
      session.eval(Input.tokens(tokens(13, 8)))
      val image = SourceId(1, Reading.Together)
      val shown = Input.tokens(tokens(batch, 2)) ++ Array.tabulate(batch + 1)(Input.row(image, _))
      val source = Rows(Fixtures.randomVector((batch + 1) * dim, 9))
      intercept[IllegalArgumentException](session.eval(shown, _ => source))
      assertEquals(session.position, 0)
      val input = Input.tokens(tokens(11, 1))
      assertEquals(session.eval(input).toList, model.newSession(context).eval(input).toList)
    }
  }

  test("CUDA compact attention matches dense attention across wrap and mixed session layouts") {
    assume(Fixtures.hasCuda, "CUDA unavailable")
    for (exact, way) <- Seq(true -> "rows", true -> "products", false -> "rows", false -> "products", false -> "kernel") do
      val gpu = CudaBackend(exact = exact, attentionBy = Some(way))
      try
        val (d, kvHeads) = if exact then (256, 2) else (64, 1)
        val heads = 2 * kvHeads
        val width = d * kvHeads
        val (local, batchRows) = (17, 8)
        val capacity = local - 1 + batchRows
        // With a period of 24 the bidirectional [21, 28) and causal [45, 53) both straddle a write seam.
        val rows = Seq(8, 8, 5, 7, 1, 1, 8, 7, 8, 1, 7)
        // Exercise different nonzero layer offsets in the float32 case, and the grouped
        // cross-session kernels at equal offsets in the float16 case.
        val widths = if exact then Vector(7, width) else Vector(width)
        val layer = widths.size - 1
        val shape = KvLayout.windowed(context, widths, widths.map(_ => local))(_ => batchRows)
        val ring = gpu.kvCache(shape)
        val full = gpu.kvCache(context, widths)
        val short = gpu.kvCache(capacity, widths)
        assertEquals(gpu.kvCacheBytes(shape), 2L * capacity * widths.sum * (if exact then 4 else 2))
        val angles = Array.tabulate(d / 2)(i => Math.pow(10000, -2.0 * i / d))
        val gain = Some(gpu.weight(Fixtures.f32Tensor("gain", 1, d, Fixtures.randomVector(d, 101).map(v => 1f + v * 0.2f))))
        def run(cache: gpu.KvCache, span: Span): Array[Float] =
          val alsoShort = span.n == 1
          val n = 1 + span.n + (if alsoShort then 1 else 0)
          def input(width: Int, seed: Int): gpu.Buf =
            val buf = gpu.alloc(n * width)
            gpu.write(buf, Fixtures.randomVector(n * width, span.pos0 + seed), n * width)
            buf
          val (q, k, v, out) = (input(heads * d, 3), input(width, 5), input(width, 7), gpu.alloc(n * heads * d))
          val places = Option.when(!span.causal) {
            AxisPositions(Array.tabulate(span.n * 3)(i => span.pos0 + i / 3 + 2 * (i % 3)), Array.tabulate(d / 2)(_ % 3))
          }
          val sequences = Seq(gpu.Sequence(cache, span, places)) ++
            Option.when(alsoShort)(gpu.Sequence(short, Span(span.row0 + 1, 1, 0), None))
          gpu.attend(q, k, v, out, layer, sequences, heads, kvHeads, d, angles, RopePairing.SplitHalf,
            gain, gain, gain, 1e-6f, 1f / Math.sqrt(d).toFloat, local)
          val result = new Array[Float]((n - 1) * heads * d)
          gpu.read(out, heads * d, result)
          result
        for (count, pos) <- rows.zip(rows.scanLeft(0)(_ + _)) do
          val span = Span(1, count, pos, causal = count != 7)
          val actual = run(ring, span)
          val expected = run(full, span)
          if exact then
            val end = pos + count
            // Isolate prepared K and V from softmax and weighted-value accumulation.
            for (r, f) <- Seq(ring.k -> full.k, ring.v -> full.v) do
              val stored = new Array[Float](capacity * width)
              val dense = new Array[Float](end * width)
              gpu.read(CudaBackend.DevBuf(r + ring.offsets(layer)), 0, stored)
              gpu.read(CudaBackend.DevBuf(f + full.offsets(layer)), 0, dense)
              for t <- Math.max(0, end - capacity) until end do
                assert(java.util.Arrays.equals(stored, (t % capacity) * width, (t % capacity + 1) * width, dense, t * width, (t + 1) * width), s"KV at $t, $way $span")
          val error = Fixtures.relativeError(actual, expected)
          if exact then assert(actual.sameElements(expected), s"float32 $way $span relative error $error")
          else assert(error < 0.005, s"float16 $way $span relative error $error")
      finally gpu.close()
  }
