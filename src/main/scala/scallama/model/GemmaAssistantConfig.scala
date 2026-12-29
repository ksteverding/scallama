package scallama.model

import scallama.gguf.{Dequant, GgufFile, MetaReader}
import java.nio.{ByteBuffer, ByteOrder}
import java.security.MessageDigest
import java.util.{HexFormat, Locale}

/** The assistant's blocks use the target's last layer that produces KV for each kind of
  * attention. Each attention shape records that layer in `borrowed`.
  */
final case class GemmaAssistantConfig(
    dim: Int,
    targetDim: Int,
    ffnDim: Int,
    heads: Int,
    attention: IArray[AttentionShape],
    vocabSize: Int,
    normEps: Float,
    logitSoftCap: Option[Float] = None,
    rotaryDivisors: Option[Vector[Float]] = None,
):
  def layers: Int = attention.length

object GemmaAssistantConfig:
  private val Arch = "gemma4-assistant"

  private def shape(file: GgufFile, name: String, dims: Int*): Unit =
    val actual = file.tensorOpt(name).getOrElse(throw IllegalArgumentException(s"missing tensor '$name' in ${file.path}")).shape
    require(actual.sameElements(dims), s"$name has shape ${actual.mkString("×")}, expected ${dims.mkString("×")}")

  /** Validates the files before any backend weights are allocated. The target's tokenizer supplies
    * stopping and special-token semantics. The assistant only consumes token IDs.
    */
  def fromGguf(assistant: GgufFile, target: GgufFile): GemmaAssistantConfig =
    require(target.get[String]("general.architecture").contains(Architecture.Gemma4.id), s"the assistant requires a ${Architecture.Gemma4.id} target")
    val backbone = ModelConfig.fromGguf(target)
    val config   = geometry(assistant, backbone)
    shape(target, "token_embd.weight", config.vocabSize, config.targetDim)
    val tokens = target[IArray[String]]("tokenizer.ggml.tokens")
    require(tokens.length == config.vocabSize && tokens.sameElements(assistant[IArray[String]]("tokenizer.ggml.tokens")),
      "assistant and target token IDs differ")
    val pair = checkCheckpoint(assistant, target, config)
    validateTargetKv(target, backbone, pair.tiedGlobalValues)
    val divisors = config.attention.find(_.ropeFactors).map { a =>
      val pairs = a.headDim / 2
      val name = "rope_freqs.weight"
      val producer = target.tensorOpt(name).fold(Vector.fill(pairs)(1f)) { t =>
        shape(target, name, pairs)
        Dequant.all(t).toVector
      }
      require(producer.forall(d => d.isFinite && d > 0f), "target rotary divisors must be positive and finite")
      require(Dequant.all(assistant.tensor(name)).sameElements(producer), "assistant and target rotary divisors differ")
      producer
    }
    config.copy(rotaryDivisors = divisors)

  /** Earlier target layers also feed the states that the assistant drafts from.
    *
    * Every sliding layer that produces KV has its own V. Google's attention_k_eq_v applies to
    * global layers.
    */
  private[model] def validateTargetKv(target: GgufFile, backbone: ModelConfig, tiedGlobalValues: Boolean): Unit =
    for i <- 0 until backbone.layers if backbone.attention(i).borrowed.isEmpty do
      val a       = backbone.attention(i)
      val kvWidth = Math.multiplyExact(a.headDim, a.kvHeads)
      val global  = a.window == ModelConfig.Unlimited
      val suffix  = if global then "" else "_swa"
      require(target[Int](s"${Architecture.Gemma4.id}.attention.value_length$suffix") == a.headDim, s"target value width differs at KV layer $i")
      shape(target, s"blk.$i.attn_k.weight", kvWidth, backbone.dim)
      val v = s"blk.$i.attn_v.weight"
      if !global || !tiedGlobalValues || target.tensorOpt(v).isDefined then shape(target, v, kvWidth, backbone.dim)

  private[model] def geometry(file: GgufFile, target: ModelConfig): GemmaAssistantConfig =
    require(file.get[String]("general.architecture").contains(Arch), s"expected a $Arch GGUF")
    require(target.architecture == Architecture.Gemma4 && target.causal, "the assistant requires a causal Gemma 4 target")
    Geometry(file, target).read()

  private final class Geometry(file: GgufFile, target: ModelConfig):
    private def required[A: MetaReader](key: String): A = file[A](s"$Arch.$key")
    private def int(key: String): Int = required[Int](key)
    private val dim       = int("embedding_length")
    private val targetDim = int("embedding_length_out")
    private val heads     = int("attention.head_count")
    private val ffn       = int("feed_forward_length")
    private val blocks    = int("block_count")
    require(Seq(dim, heads, ffn, blocks).forall(_ > 0), "assistant dimensions must be positive")
    require(targetDim > 0 && targetDim == target.dim, s"assistant backbone width $targetDim differs from target width ${target.dim}")
    require(int("nextn_predict_layers") == blocks && int("attention.shared_kv_layers") == blocks,
      "each assistant block must predict from shared target KV")
    require(int("context_length") == target.trainedContext, "assistant and target trained contexts differ")

    def read(): GemmaAssistantConfig =
      val attention = attentionShapes()
      checkTensors(attention)
      val normEps = required[Float]("attention.layer_norm_rms_epsilon")
      val softCap = file.get[Float](s"$Arch.final_logit_softcapping").filter(_ != 0f)
      require(normEps.isFinite && normEps > 0 && softCap.forall(v => v.isFinite && v > 0), "invalid assistant norm epsilon or logit cap")
      GemmaAssistantConfig(dim, targetDim, ffn, heads, attention, target.vocabSize, normEps, softCap)

    private def attentionShapes(): IArray[AttentionShape] =
      val pattern = required[IArray[Int]]("attention.sliding_window_pattern")
      require(pattern.length == blocks && pattern.forall(v => v == 0 || v == 1), "invalid assistant sliding-window pattern")
      val kvHeads = file.get[Int](s"$Arch.attention.head_count_kv").map(IArray.fill(blocks)(_))
        .getOrElse(required[IArray[Int]]("attention.head_count_kv"))
      require(kvHeads.length == blocks, "assistant KV head counts do not cover its blocks")
      val window = int("attention.sliding_window")
      require(window > 0 && window < ModelConfig.Unlimited, "invalid assistant sliding window")
      IArray.tabulate(blocks) { i =>
        val local = pattern(i) == 1
        val suffix = if local then "_swa" else ""
        val headDim = int(s"attention.key_length$suffix")
        require(headDim > 0 && headDim % 2 == 0 && headDim == int(s"attention.value_length$suffix"),
          s"unsupported assistant key/value widths at block $i")
        require(int(s"rope.dimension_count$suffix") == headDim, s"unsupported assistant rotary width at block $i")
        val source = (0 until target.layers).reverseIterator.find { l =>
          val a = target.attention(l)
          a.borrowed.isEmpty && (a.window != ModelConfig.Unlimited) == local
        }.getOrElse(throw IllegalArgumentException(s"no target KV producer for assistant block $i"))
        val producer = target.attention(source)
        val span     = if local then window else ModelConfig.Unlimited
        val ropeBase = required[Float](s"rope.freq_base$suffix")
        require(producer.window == span && producer.kvHeads == kvHeads(i) && producer.headDim == headDim &&
          kvHeads(i) > 0 && heads % kvHeads(i) == 0, s"assistant block $i is incompatible with target KV layer $source")
        require(ropeBase.isFinite && ropeBase > 0 && producer.ropeBase == ropeBase && producer.ropeScale == 1f,
          s"assistant rotary frequencies differ from target layer $source")
        producer.copy(borrowed = Some(source))
      }

    private def checkTensors(attention: IArray[AttentionShape]): Unit =
      shape(file, "nextn.pre_projection.weight", dim, Math.multiplyExact(2, targetDim))
      shape(file, "nextn.post_projection.weight", targetDim, dim)
      shape(file, "token_embd.weight", target.vocabSize, dim)
      shape(file, "output_norm.weight", dim)
      require(file.tensorOpt("output.weight").isEmpty, "the assistant requires a tied vocabulary projection")
      require(!file.tensors.keysIterator.exists(_.startsWith("masked_embd_")), "masked assistant embeddings are unsupported")
      for i <- 0 until blocks do
        val a = attention(i)
        val q = Math.multiplyExact(heads, a.headDim)
        def block(name: String, dims: Int*): Unit = shape(file, s"blk.$i.$name.weight", dims*)
        Seq("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm").foreach(block(_, dim))
        block("attn_q", q, dim)
        block("attn_q_norm", a.headDim)
        block("attn_output", dim, q)
        block("layer_output_scale", 1)
        block("ffn_gate", ffn, dim)
        block("ffn_up", ffn, dim)
        block("ffn_down", dim, ffn)
        if a.ropeFactors then shape(file, "rope_freqs.weight", a.headDim / 2)

  // Ollama exports can be labelled simply "Source" and "Assistant". QAT changes the checkpoint
  // while keeping all dimensions. Check two unquantized gain vectors that survive GGUF matrix
  // quantization. The SHA-256 hashes below are of Google's first input RMS gain followed by the
  // final RMS gain, both as little-endian F32, for each published pair.
  private case class Checkpoint(name: String, tiedGlobalValues: Boolean, target: String, assistant: String)
  private val checkpoints = Seq(
    Checkpoint("e2b-it", tiedGlobalValues = false, "86180062fe2ed00ca7bbe4cd08fc7349e4a44008ca9865c0bfc209ea7dcbe966", "0f58e7d5a3a61429123a1f2931744c2d39fa3cc53affcd0e627da90e3b4e09da"),
    Checkpoint("12b-it", tiedGlobalValues = true, "b91b735dc685ad33fc4f3afc8b41ab01c589df0ba2c3c3a5fc2bad1916d10ae3", "9308f1b77e8bd236f485e1fb70e2248bda07c2ab1273d28c15a23300419a3af9"),
    Checkpoint("e4b-it", tiedGlobalValues = false, "af1a18a8006394e4a0eda2ded20965a45a344b7505ff0378282b2d3b06a0f5dd", "b4c91c0f40c7bbe85704cc89569f4bccf080914ae3cc82abfd290df4073be9ac"),
    Checkpoint("26b-a4b-it", tiedGlobalValues = true, "098b28165c05b9aa173deb290b77b95e3c1a159b51b77d1d1ff8391d4453c1d4", "f89852e9a87d5e994f909c878eaa155d734131d5b5ca2f7b61a8f7511539754f"),
    Checkpoint("31b-it", tiedGlobalValues = true, "446d466c49fe089198ebe859a22b38245121a899c2d31e37884ff6dc507898cb", "21f6febc4af233dad48b49647b30a4945ae8ec20b3dd2c36d8d5167464bff295"),
    Checkpoint("e2b-it-qat", tiedGlobalValues = false, "faf5b2a5f83b52487db6346a7fa8cb943a5a27acad54e2811b73f9351e6b25e0", "7737ecd2d0e4fb011f762573c71fc76616ae118c69f2aeec644d4e482d1594b9"),
    Checkpoint("12b-it-qat", tiedGlobalValues = true, "6876a1854e8571cfee65c6b7f779710a77133e1cafa4d3178d9c8100157e6b5f", "98c3263b28f8c3aada839dab7a83d20054b1fe1741545336c8867e4ae14fbe65"),
    Checkpoint("e4b-it-qat", tiedGlobalValues = false, "1f2a4e0b9dc64f28da365847a04228d32c9cd83ba63043d94438916dd4c8948c", "9087dfd328d0f0ade323669d8cfcde78e8e29994ff001412cc876e92d518d26e"),
    Checkpoint("26b-a4b-it-qat", tiedGlobalValues = true, "a42799c0daf6b7a41fc65aa4bdbf0616a295524fc38486d9fddb29c98c6dd2a1", "029423cd3a8f500082a786763d83ec74f82ab059acff87c12e410a3b62e72bad"),
    Checkpoint("31b-it-qat", tiedGlobalValues = true, "abc63a7d80ac7c470e248c5e711fac6938b9fb4a1cda8a04fd2a8d2273cb9bbf", "c6a586deab5836a8ebab6e06aa63617eae8dafa88924590660be9e0a79ac582a"),
  )

  private def fingerprint(file: GgufFile, width: Int): String =
    val md = MessageDigest.getInstance("SHA-256")
    for name <- Seq("blk.0.attn_norm.weight", "output_norm.weight") do
      shape(file, name, width)
      val bytes = ByteBuffer.allocate(width * 4).order(ByteOrder.LITTLE_ENDIAN)
      bytes.asFloatBuffer().put(Dequant.all(file.tensor(name)))
      md.update(bytes)
    HexFormat.of().formatHex(md.digest())

  private def checkCheckpoint(assistant: GgufFile, target: GgufFile, config: GemmaAssistantConfig): Checkpoint =
    val targetId    = fingerprint(target, config.targetDim)
    val assistantId = fingerprint(assistant, config.dim)
    val pair = checkpoints.find(_.target == targetId).getOrElse(throw IllegalArgumentException(
      s"unrecognized Gemma target checkpoint in ${target.path}. Expected a Google E2B, E4B, 12B, 26B-A4B or 31B IT or QAT IT pair. " +
        "The loader recognizes only these published checkpoint signatures."))
    require(pair.assistant == assistantId, s"assistant checkpoint does not match ${pair.name}")
    // Generic exporter names are common. Check any size and QAT markers that are present.
    val sizes = """\b(e2b|e4b|12b|26b|31b)\b""".r
    for file <- Seq(target, assistant); key <- Seq("general.name", "general.basename", "general.base_model.0.name") do
      file.get[String](key).foreach { value =>
        val name = value.toLowerCase(Locale.ROOT).replace('_', '-')
        val preQat = name.contains("preqat") || name.contains("pre-qat")
        val matchesTraining = if preQat then !pair.name.endsWith("-qat") else !name.contains("qat") || pair.name.endsWith("-qat")
        require(sizes.findAllIn(name).forall(pair.name.startsWith) && matchesTraining,
          s"$key '$value' disagrees with the ${pair.name} checkpoint")
      }
    pair
