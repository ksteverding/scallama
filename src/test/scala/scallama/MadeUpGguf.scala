package scallama

import scallama.gguf.{GgmlType, GgufFile, MetaValue, TensorInfo}
import scallama.tokenizer.Tokenizer
import java.lang.foreign.ValueLayout
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import scala.util.Using

/** A GGUF file made up in a suite: metadata of the kinds a fixture needs, and tensors of a
  * chosen shape and type whose values default to zero. `Tensor.dims` is in the engine's order (rows
  * first), so the file stores them reversed as GGUF does.
  */
private[scallama] object MadeUpGguf:
  sealed trait Meta
  object Meta:
    final case class Str(value: String) extends Meta
    final case class Num(value: Int) extends Meta
    final case class Unsigned(value: Long) extends Meta
    final case class Real(value: Float) extends Meta
    final case class Real64(value: Double) extends Meta
    final case class Bool(value: Boolean) extends Meta
    final case class Bools(values: Seq[Boolean]) extends Meta
    final case class Strings(values: Seq[String]) extends Meta
    final case class Ints(values: Seq[Int]) extends Meta
    final case class Floats(values: Seq[Float]) extends Meta
    final case class Wides(values: Seq[Long]) extends Meta

  /** What a file says, for a fixture that changes a part of it. */
  def meta(value: MetaValue): Meta = value match
    case MetaValue.Num(n) => Meta.Num(Math.toIntExact(n))
    case MetaValue.Real(r) => Meta.Real(r.toFloat)
    case MetaValue.Bool(b) => Meta.Bool(b)
    case MetaValue.Str(s) => Meta.Str(s)
    case MetaValue.Strs(s) => Meta.Strings(s.toIndexedSeq)
    case MetaValue.Nums(n) => Meta.Ints(n.toIndexedSeq)
    case MetaValue.Reals(r) => Meta.Floats(r.toIndexedSeq)
    case MetaValue.Wides(n) => Meta.Wides(n.toIndexedSeq)
    case MetaValue.WideUnsigned(n) => Meta.Unsigned(n)

  /** @param dims the engine's shape: outermost dimension first, the reverse of the file's
    * @param raw  the tensor's bytes as the file stores them, for a type other than F32
    */
  final case class Tensor(name: String, dims: Seq[Int], tpe: GgmlType = GgmlType.F32, f32: Seq[Float] = Nil, raw: Seq[Byte] = Nil)

  /** A tensor of F16 with `values`, each rounded to the nearest number that F16 holds. */
  def half(name: String, dims: Seq[Int], values: Array[Float]): Tensor =
    val stored = ByteBuffer.allocate(values.length * java.lang.Short.BYTES).order(ByteOrder.LITTLE_ENDIAN)
    values.foreach(value => stored.putShort(java.lang.Float.floatToFloat16(value)))
    Tensor(name, dims, GgmlType.F16, raw = stored.array.toIndexedSeq)

  def decoderMetadata(architecture: String, dim: Int, layers: Int, more: (String, Meta)*): Seq[(String, Meta)] = Seq(
    "general.architecture" -> Meta.Str(architecture),
    s"$architecture.embedding_length" -> Meta.Num(dim),
    s"$architecture.attention.head_count" -> Meta.Num(2),
    s"$architecture.block_count" -> Meta.Num(layers),
    s"$architecture.context_length" -> Meta.Num(8),
    s"$architecture.feed_forward_length" -> Meta.Num(2 * dim),
  ) ++ more

  def turned(blockSize: Int, signWidth: Int, names: String*): Seq[(String, Meta)] = Seq(
    "prism.hadamard.block_size" -> Meta.Num(blockSize), "prism.hadamard.weight_names" -> Meta.Strings(names),
    "prism.hadamard.transform" -> Meta.Str("normalized-sylvester-walsh-hadamard"),
    "prism.hadamard.axis" -> Meta.Str("input-last-dimension"), "prism.hadamard.sign_mode" -> Meta.Str("explicit"),
    "prism.hadamard.sign_widths" -> Meta.Ints(Seq(signWidth)), "prism.hadamard.sign_values" -> Meta.Ints(Seq.tabulate(signWidth)(i => if i % 2 == 0 then 1 else -1)),
  )

  def denseDecoder(dim: Int): Seq[Tensor] = Seq(Tensor("token_embd.weight", Seq(8, dim)), Tensor("output_norm.weight", Seq(dim)),
    Tensor("blk.0.attn_norm.weight", Seq(dim)), Tensor("blk.0.attn_q.weight", Seq(dim, dim)), Tensor("blk.0.attn_k.weight", Seq(dim, dim)),
    Tensor("blk.0.attn_v.weight", Seq(dim, dim)), Tensor("blk.0.attn_output.weight", Seq(dim, dim)),
    Tensor("blk.0.ffn_norm.weight", Seq(dim)), Tensor("blk.0.ffn_gate.weight", Seq(2 * dim, dim)),
    Tensor("blk.0.ffn_up.weight", Seq(2 * dim, dim)), Tensor("blk.0.ffn_down.weight", Seq(dim, 2 * dim)))

  def gemmaPerLayerDecoder: Seq[Tensor] = denseDecoder(4) ++ Seq(
    Tensor("per_layer_model_proj.weight", Seq(2, 4)), Tensor("per_layer_proj_norm.weight", Seq(2)),
    Tensor("blk.0.inp_gate.weight", Seq(2, 4)), Tensor("blk.0.proj.weight", Seq(4, 2)), Tensor("blk.0.post_norm.weight", Seq(4)),
  )

  /** A tokenizer with the printable ASCII characters, each a token, and `controls`. */
  def withTokenizer[A](controls: Seq[String])(body: Tokenizer => A): A =
    // GPT-2 spells a space, a newline and a tab as Ġ, Ċ and ĉ.
    val letters = (('!' to '~') ++ Seq('Ġ', 'Ċ', 'ĉ')).map(_.toString)
    val special = "<eos>" +: controls
    val metadata = Seq("tokenizer.ggml.model" -> Meta.Str("gpt2"), "tokenizer.ggml.eos_token_id" -> Meta.Num(0),
      "tokenizer.ggml.tokens" -> Meta.Strings(special ++ letters), "tokenizer.ggml.token_type" -> Meta.Ints(Seq.fill(special.size)(3) ++ Seq.fill(letters.size)(1)))
    withFile(metadata, Nil)(file => body(Tokenizer.fromGguf(file)))

  def withFile[A](metadata: Seq[(String, Meta)], tensors: Seq[Tensor])(run: GgufFile => A): A =
    val path = Files.createTempFile("scallama-made-up", ".gguf")
    try
      Files.write(path, bytes(metadata, tensors))
      Using.resource(GgufFile.open(path))(run)
    finally Files.delete(path)

  /** The entries and the tensors of a file, to be written again with something changed. */
  def parts(path: Path): (Seq[(String, Meta)], Seq[Tensor]) = Using.resource(GgufFile.open(path)) { file =>
    (file.metadata.toSeq.map((key, value) => key -> meta(value)),
      file.storedTensors.values.toSeq.map(t => Tensor(t.name, t.shape, t.tpe, raw = t.data.toArray(ValueLayout.JAVA_BYTE).toIndexedSeq)))
  }

  /** The model of `whole` as `parts` files in `folder`, as `gguf-split` writes them: part i
    * has the tensors `tensors(i)`, the first alone has the model's metadata.
    */
  def split(whole: GgufFile, folder: Path, name: String, tensors: Seq[Seq[TensorInfo]]): Seq[Path] =
    val metadata = whole.metadata.toSeq.map((key, value) => key -> (value match
      case MetaValue.Num(n)           => Meta.Num(n.toInt)
      case MetaValue.Real(x)          => Meta.Real(x.toFloat)
      case MetaValue.Bool(flag)       => Meta.Bool(flag)
      case MetaValue.Str(text)        => Meta.Str(text)
      case MetaValue.Strs(words)      => Meta.Strings(words)
      case MetaValue.Nums(numbers)    => Meta.Ints(numbers)
      case MetaValue.Reals(numbers)   => Meta.Floats(numbers)
      case MetaValue.Wides(numbers)   => Meta.Wides(numbers)
      case MetaValue.WideUnsigned(bits) => throw IllegalArgumentException(s"$key: $bits is not written here")))
    tensors.zipWithIndex.map { (own, i) =>
      val numbers = splitNumbers(i, tensors.size, tensors.map(_.size).sum)
      Files.write(folder.resolve(f"$name-${i + 1}%05d-of-${tensors.size}%05d.gguf"), bytes(if i == 0 then metadata ++ numbers else numbers,
        own.map(t => Tensor(t.name, t.shape, t.tpe, raw = t.data.toArray(java.lang.foreign.ValueLayout.JAVA_BYTE).toSeq))))
    }

  def splitNumbers(no: Int, count: Int, tensors: Int): Seq[(String, Meta)] =
    Seq("split.no" -> Meta.Num(no), "split.count" -> Meta.Num(count), "split.tensors.count" -> Meta.Num(tensors))

  /** With `header`, a suite can append a sparse tail for a directory of full-sized tensors. */
  def bytes(metadata: Seq[(String, Meta)], tensors: Seq[Tensor], header: Boolean = false): Array[Byte] =
    val offsets = tensors.scanLeft(0L) { (at, tensor) =>
      at + Math.ceilDiv(tensor.tpe.byteSize(elements(tensor.dims)), 32L) * 32L
    }
    require(!header || tensors.forall(t => t.f32.isEmpty && t.raw.isEmpty))
    val dataBytes = if header then 0L else offsets.last
    val listed    = metadata.iterator.map(_._2).collect {
      case Meta.Strings(words)  => words.iterator.map(w => 8 + 4 * w.length).sum
      case Meta.Ints(numbers)   => 4 * numbers.size
      case Meta.Floats(numbers) => 4 * numbers.size
      case Meta.Wides(numbers)  => 8 * numbers.size
    }.sum
    val buffer    = ByteBuffer.allocate((1 << 16) + listed + dataBytes.toInt).order(ByteOrder.LITTLE_ENDIAN)
    def string(text: String): Unit =
      val raw = text.getBytes(UTF_8)
      buffer.putLong(raw.length).put(raw): Unit
    buffer.putInt(0x46554747).putInt(3).putLong(tensors.length).putLong(metadata.length): Unit
    metadata.foreach((key, value) =>
      string(key)
      value match
        case Meta.Str(text)     => buffer.putInt(8); string(text)
        case Meta.Num(number)   => buffer.putInt(5).putInt(number)
        case Meta.Unsigned(n)   => buffer.putInt(4).putInt(n.toInt)
        case Meta.Real(number)  => buffer.putInt(6).putFloat(number)
        case Meta.Real64(value) => buffer.putInt(12).putDouble(value)
        case Meta.Bool(flag)    => buffer.putInt(7).put(if flag then 1.toByte else 0.toByte)
        case Meta.Bools(flags)  =>
          buffer.putInt(9).putInt(7).putLong(flags.length)
          flags.foreach(flag => buffer.put(if flag then 1.toByte else 0.toByte))
        case Meta.Strings(words) =>
          buffer.putInt(9).putInt(8).putLong(words.length)
          words.foreach(string)
        case Meta.Ints(numbers) =>
          buffer.putInt(9).putInt(5).putLong(numbers.length)
          numbers.foreach(buffer.putInt)
        case Meta.Wides(numbers) =>
          buffer.putInt(9).putInt(10).putLong(numbers.length)
          numbers.foreach(buffer.putLong)
        case Meta.Floats(numbers) =>
          buffer.putInt(9).putInt(6).putLong(numbers.length)
          numbers.foreach(buffer.putFloat)
    )
    tensors.lazyZip(offsets).foreach { (tensor, at) =>
      string(tensor.name)
      buffer.putInt(tensor.dims.length)
      tensor.dims.reverse.foreach(dimension => buffer.putLong(dimension.toLong))
      buffer.putInt(tensor.tpe.id).putLong(at)
    }
    buffer.position(Math.ceilDiv(buffer.position(), 32) * 32)
    val start = buffer.position()
    if !header then tensors.lazyZip(offsets).foreach { (tensor, at) =>
      if tensor.f32.nonEmpty then
        require(tensor.tpe == GgmlType.F32 && tensor.f32.length == elements(tensor.dims))
        buffer.position(start + at.toInt)
        tensor.f32.foreach(buffer.putFloat)
      else if tensor.raw.nonEmpty then
        require(tensor.raw.length == tensor.tpe.byteSize(elements(tensor.dims)))
        buffer.position(start + at.toInt)
        buffer.put(tensor.raw.toArray): Unit
    }
    buffer.position(start + dataBytes.toInt)
    java.util.Arrays.copyOf(buffer.array, buffer.position())

  private def elements(dims: Seq[Int]): Long = dims.foldLeft(1L)(_ * _)
