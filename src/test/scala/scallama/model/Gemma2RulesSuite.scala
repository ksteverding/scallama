package scallama.model

import scallama.{MadeUpGguf, PromptEncoder, SourceRows}
import scallama.MadeUpGguf.{Meta, Tensor, decoderMetadata as model, gemmaPerLayerDecoder}
import scallama.audio.{AudioInput, PreparedAudio, SoundEncoder}
import scallama.backend.{Activation, Backend, CpuBackend, RopePairing}
import scallama.gguf.GgufError
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import java.nio.ByteBuffer
import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import scala.util.{Failure, Success, Try, Using}

/** What Gemma 2's files leave to the family: which layers see only a window (every second
  * one, from the first, as llama.cpp reads the family), the scale of the attention scores
  * (by the head size, but by the width per head in the 46 layers of the 27b), the embedding
  * scale, and the two soft caps the files do name. The headers are those of Ollama's
  * gemma2:2b, 9b and 27b, with a small vocabulary and context.
  */
class Gemma2RulesSuite extends munit.FunSuite:
  import DecoderLoad.*

  private def tensors(layers: Int, dim: Int): Seq[Tensor] =
    Tensor("token_embd.weight", Seq(16, dim)) +: Seq.tabulate(layers)(l => Tensor(s"blk.$l.attn_norm.weight", Seq(dim)))

  private def config(layers: Int, dim: Int, heads: Int, kvHeads: Int, headDim: Int, caps: Boolean = true, window: Option[Int] = Some(4096)): ModelConfig =
    val metadata = Seq(
      "general.architecture" -> Meta.Str("gemma2"),
      "gemma2.block_count" -> Meta.Num(layers),
      "gemma2.embedding_length" -> Meta.Num(dim),
      "gemma2.feed_forward_length" -> Meta.Num(4 * dim),
      "gemma2.attention.head_count" -> Meta.Num(heads),
      "gemma2.attention.head_count_kv" -> Meta.Num(kvHeads),
      "gemma2.attention.key_length" -> Meta.Num(headDim),
      "gemma2.attention.value_length" -> Meta.Num(headDim),
      "gemma2.context_length" -> Meta.Num(8192),
    ) ++ window.map(size => "gemma2.attention.sliding_window" -> Meta.Num(size)) ++
      (if caps then Seq("gemma2.attn_logit_softcapping" -> Meta.Real(50f), "gemma2.final_logit_softcapping" -> Meta.Real(30f)) else Nil)
    MadeUpGguf.withFile(metadata, tensors(layers, dim))(ModelConfig.fromGguf)

  private lazy val small  = config(layers = 26, dim = 2304, heads = 8, kvHeads = 4, headDim = 256)
  private lazy val medium = config(layers = 42, dim = 3584, heads = 16, kvHeads = 8, headDim = 256)
  private lazy val large  = config(layers = 46, dim = 4608, heads = 32, kvHeads = 16, headDim = 128)

  test("gemma2 is a family the engine runs, with split-half rotary pairs and GELU"):
    assertEquals(Architecture.parse("gemma2"), Right(Architecture.Gemma2))
    assertEquals(Architecture.Gemma2.ropePairing, RopePairing.SplitHalf)
    assertEquals(Architecture.Gemma2.activation, Activation.Gelu)

  test("every second layer of Gemma 2 sees a window, from the first; the others see everything"):
    for model <- Seq(small, medium, large) do
      val windows = model.attention.toSeq.map(_.window)
      assertEquals(windows.length, model.layers)
      for (window, layer) <- windows.zipWithIndex do
        assertEquals(window, if layer % 2 == 0 then 4096 else ModelConfig.Unlimited, s"layer $layer")

  test("a Gemma 2 file without a window has only global layers"):
    val model = config(layers = 4, dim = 16, heads = 2, kvHeads = 1, headDim = 8, window = None)
    assert(model.attention.forall(_.window == ModelConfig.Unlimited))

  test("windowed and global layers of Gemma 2 turn positions alike, on a base of 10,000"):
    assert(small.attention.forall(shape => shape.ropeBase == 10000f && shape.ropeScale == 1f && shape.headDim == 256))

  test("the 2b and the 9b scale attention scores by their head size"):
    assertEquals(small.attentionScale, 1f / 16)
    assertEquals(medium.attentionScale, 1f / 16)

  test("the 27b scales attention scores by its width per head, a twelfth, not by its head size"):
    assertEqualsFloat(large.attentionScale, 1f / 12, 1e-7f)
    assert(Math.abs(large.attentionScale - (1 / Math.sqrt(128)).toFloat) > 0.004f)

  test("Gemma 2 multiplies its embeddings by the root of its width"):
    assertEqualsFloat(small.embeddingScale, 48f, 1e-5f)
    assertEqualsFloat(large.embeddingScale, Math.sqrt(4608).toFloat, 1e-4f)

  test("the two soft caps come from the file"):
    assertEquals(small.attentionSoftCap, Some(50f))
    assertEquals(small.logitSoftCap, Some(30f))

  test("a file that names no soft caps has none"):
    val model = config(layers = 4, dim = 16, heads = 2, kvHeads = 1, headDim = 8, caps = false)
    assertEquals(model.attentionSoftCap, None)
    assertEquals(model.logitSoftCap, None)

  test("no other family caps its attention scores"):
    val metadata = Seq(
      "general.architecture" -> Meta.Str("gemma3"),
      "gemma3.block_count" -> Meta.Num(2),
      "gemma3.embedding_length" -> Meta.Num(8),
      "gemma3.feed_forward_length" -> Meta.Num(8),
      "gemma3.attention.head_count" -> Meta.Num(2),
      "gemma3.context_length" -> Meta.Num(64),
    )
    val model = MadeUpGguf.withFile(metadata, tensors(2, 8))(ModelConfig.fromGguf)
    assertEquals(model.attentionSoftCap, None)

  test("a Qwen attention layer cannot substitute keys for a missing value projection"):
    val metadata = model("qwen3", dim = 4, layers = 1)
    loadDecoder(metadata, decoderTensors)
    assert(rejectsLoad(loadDecoder(metadata, decoderTensors.filterNot(_.name == "blk.0.attn_v.weight"))))

  test("a pooled decoder cannot use a narrower stride without projecting its states"):
    val metadata = model("llama", dim = 4, layers = 1,
      "llama.pooling_type" -> Meta.Num(1), "llama.embedding_length_out" -> Meta.Num(2))
    val token = Seq(1f, 2f, 3f, 4f)
    val tensors = decoderTensors.map { t =>
      t.name match
        case "token_embd.weight"   => t.copy(f32 = Seq.fill(4)(0f) ++ token ++ Seq.fill(24)(0f))
        case "output_norm.weight"  => t.copy(f32 = Seq.fill(4)(1f))
        case _                     => t
    }
    val result = Try(MadeUpGguf.withFile(metadata, tensors) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val session = Transformer(cpu, file, maxBatch = 2).newSession(4)
        try session.embedding(Array(Input.token(1)), Pooling.Mean)
        finally session.release()
      }
    })
    result match
      case Success(vector) =>
        assertEquals(vector.length, token.size)
        vector.toSeq.zip(token).foreach((actual, value) => assertEqualsDouble(actual, value / math.sqrt(30.0), 1e-6))
      case Failure(_: IllegalArgumentException) | Failure(_: GgufError) => ()
      case Failure(error) => throw error

  test("a generating Gemma per-layer token table covers the entire primary vocabulary"):
    val metadata = model("gemma4", dim = 4, layers = 1, "gemma4.embedding_length_per_layer_input" -> Meta.Num(2))
    loadDecoder(metadata, gemmaPerLayerDecoder :+ Tensor("per_layer_token_embd.weight", Seq(8, 2)))
    val missing = rejectsLoad(loadDecoder(metadata, gemmaPerLayerDecoder))
    val short = rejectsLoad(loadDecoder(metadata, gemmaPerLayerDecoder :+ Tensor("per_layer_token_embd.weight", Seq(7, 2))))
    assertEquals((missing, short), (true, true))

  test("a Gemma KV borrower cannot read more heads than its producer stores"):
    val metadata = Seq(
      "general.architecture" -> Meta.Str("gemma4"),
      "gemma4.block_count" -> Meta.Num(3),
      "gemma4.embedding_length" -> Meta.Num(8),
      "gemma4.feed_forward_length" -> Meta.Num(16),
      "gemma4.attention.head_count" -> Meta.Num(4),
      "gemma4.attention.shared_kv_layers" -> Meta.Num(1),
      "gemma4.attention.sliding_window" -> Meta.Num(4),
      "gemma4.attention.sliding_window_pattern" -> Meta.Ints(Seq(1, 0, 0)),
      "gemma4.context_length" -> Meta.Num(8),
    )
    def read(counts: Int*): ModelConfig =
      val keyed = metadata :+ ("gemma4.attention.head_count_kv" -> Meta.Ints(counts))
      MadeUpGguf.withFile(keyed, tensors(3, 8))(ModelConfig.fromGguf)
    val _ = read(1, 1, 1)
    intercept[IllegalArgumentException] {
      read(1, 1, 2)
    }

  test("a media request after source number rollover reads its own rows"):
    val metadata = Seq("tokenizer.ggml.model" -> Meta.Str("gpt2"), "tokenizer.ggml.eos_token_id" -> Meta.Num(0),
      "tokenizer.ggml.tokens" -> Meta.Strings(Seq("<eos>")), "tokenizer.ggml.token_type" -> Meta.Ints(Seq(3)))
    MadeUpGguf.withFile(metadata, Nil) { file =>
      val ears: SoundEncoder = (audio, first, count) => audio.samples.slice(first, first + count)
      val hearing = new AudioInput:
        def rate: Int = 16000
        def rows(samples: Int): Int = samples
        def rowSamples: Int = 1
        def encoder(backend: Backend): SoundEncoder = ears
        override def prepare(encoded: Array[Byte], budget: Long): Either[String, PreparedAudio] =
          val contents = ByteBuffer.wrap(encoded).getInt()
          Right(PreparedAudio(Array(contents.toFloat), 1, contents.toString))
      val encoder = PromptEncoder("synthetic audio", Tokenizer.fromGguf(file), None, None, Some(hearing), false, 0)
      val cache = SourceRows(None, Some(ears))
      val contents = ByteBuffer.allocate(4)
      val files = Seq(contents.array())
      def encode(number: Int) =
        val _ = contents.putInt(0, number)
        encoder.bare(files).fold(reason => fail(reason.toString), identity)

      val first = encode(0)
      assertEquals(cache.of(first.sources, first.inputs, cancelled = false).values.head.values.toList, List(0f))
      // Advance through the original 18-bit number space without entering the model worker.
      for number <- 1 until 262143 do
        val _ = encode(number)
      val next = encode(-1)
      val read = cache.of(next.sources, next.inputs, cancelled = false).values.head
      assertEquals(read.values.toList, List(-1f))
    }

  test("two requests in one pass can read different clips with the same source number"):
    import scallama.{Command, CompletionRequest, Device, Encoded, EngineOptions, Job, Metrics, Prepared, Prompt, Scheduler}
    SlidingWindowFixture.modelFile(67, everywhere = true, assistant = true) { file =>
      val dim = SlidingWindowFixture.dim
      val clips = Seq(1f, -1f).map(value => Array.fill(dim)(value))
      val writes = scala.collection.mutable.ArrayBuffer.empty[List[Float]]
      val backend = new CpuBackend():
        override def write(dst: Buf, src: Array[Float], elems: Int): Unit =
          if elems == 2 * dim then writes += src.take(elems).toList
          super.write(dst, src, elems)
      Using.resource(backend) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 2)
        val tokenizer = Tokenizer.fromGguf(file)
        val id = SourceId(1, Reading.InOrder)
        val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 1, pastEnd = true)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val jobs = clips.zipWithIndex.map { (clip, i) =>
          val sound = Prepared.Sound(PreparedAudio(clip, 1, i.toString), 0, 1)
          val job = Job(request, Encoded(Array(Input.row(id, 0)), Seq(id -> sound)), _ => (), metrics, tokenizer)
          inbox.put(Command.Generate(job))
          job
        }
        CompletableFuture.allOf(jobs.map(_.result)*).thenRun(() => inbox.put(Command.Shutdown))
        val ears: SoundEncoder = (audio, _, _) => audio.samples
        Scheduler(model, None, None, Some(ears), None, EngineOptions(device = Device.Cpu, contextSize = 8, parallel = 2),
          false, metrics, Set.empty, inbox).run()
        assert(jobs.forall(_.result.join().isRight))
        assert(writes.contains(clips.flatMap(_.toList).toList), "the batched embeddings must contain both clips in order")
      }
    }

  test("public input constructors keep token IDs and source rows in their own domains"):
    val last = SourceId(SourceId.Count - 1, Reading.InOrder)
    val index = SourceId.MaxRows - 1
    val row = Input.row(last, index)
    assertEquals(row.source, Some(last))
    assertEquals(row.fold(_ => -1)((_, index) => index), index)

    val negativeSource = Try(Input.row(SourceId(-1, Reading.Together), 0)).failed.toOption
    val negativeToken = Try(Input.tokens(Array(1, -1))).failed.toOption
    assertEquals(Seq(negativeSource, negativeToken).map(_.exists(_.isInstanceOf[IllegalArgumentException])), Seq(true, true))
