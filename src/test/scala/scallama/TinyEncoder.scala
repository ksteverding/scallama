package scallama

import java.nio.{ByteBuffer, ByteOrder}
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import scallama.gguf.MetaValue
import scallama.gguf.MetaValue.*

/** A complete one-block GGUF. Every projection, bias, norm and input row has distinct values. */
private object TinyEncoder:
  val words = IArray("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "▁bolt", "▁bo", "lt", "s", "▁!", "▁舟", "▁BÓLT", "▁bólt", "▁BOLT")
  val width = 4
  val hidden = 6
  private val block = "blk.0."

  def row(name: String, r: Int, n: Int): Vector[Double] = Vector.tabulate(n) { i =>
    val offset = Math.floorMod(name.hashCode, 89) + 1
    val wave = math.sin((r * 23 + i * 7 + 1) * offset * 0.051)
    val value = if name.endsWith("norm.weight") then 1 + 0.31 * wave else 0.39 * wave
    value.toFloat.toDouble
  }

  def write(path: Path, context: Int = 8, pool: Int = 1, lower: Boolean = true, strip: Boolean = true, tokenizerModel: String = "bert", output: Option[Int] = None, half: Option[String] = None, eos: Int = 3, separator: Int = 3, unknown: Int = 1): Unit =
    val meta: Seq[(String, MetaValue)] = Seq(
      "general.architecture" -> Str("bert"), "bert.embedding_length" -> Num(width),
      "bert.feed_forward_length" -> Num(hidden), "bert.block_count" -> Num(1), "bert.attention.head_count" -> Num(2),
      "bert.context_length" -> Num(context), "bert.attention.causal" -> Bool(false),
      "bert.attention.layer_norm_epsilon" -> Real(1e-5), "bert.pooling_type" -> Num(pool),
      "tokenizer.ggml.model" -> Str(tokenizerModel), "tokenizer.ggml.tokens" -> Strs(words),
      "tokenizer.ggml.token_type" -> Nums(IArray.tabulate(words.length)(i => if i == 0 then 3 else 1)),
      "tokenizer.ggml.token_type_count" -> Num(2), "tokenizer.ggml.unknown_token_id" -> Num(unknown),
      "tokenizer.ggml.cls_token_id" -> Num(2), "tokenizer.ggml.seperator_token_id" -> Num(separator),
      "tokenizer.ggml.eos_token_id" -> Num(eos), "tokenizer.ggml.mask_token_id" -> Num(4),
      "tokenizer.ggml.normalizer.lowercase" -> Bool(lower), "tokenizer.ggml.normalizer.strip_accents" -> Bool(strip),
    ) ++ output.map(n => "bert.embedding_length_out" -> Num(n))
    val tables = Seq(("token_embd", words.length, width), ("position_embd", context, width), ("token_types", 2, width))
    val matrices = Seq(("attn_q", width, width), ("attn_k", width, width), ("attn_v", width, width),
      ("attn_output", width, width), ("ffn_up", hidden, width), ("ffn_down", width, hidden))
    val tensors = tables.map((s, r, c) => (s + ".weight", r, c)) ++ matrices.flatMap { (s, r, c) =>
      Seq((block + s + ".weight", r, c), (block + s + ".bias", 1, r))
    } ++ Seq("token_embd_norm", block + "attn_output_norm", block + "layer_output_norm").flatMap { s =>
      Seq((s + ".weight", 1, width), (s + ".bias", 1, width))
    }
    def aligned(n: Int) = (n + 31) & ~31
    val offsets = tensors.scanLeft(0)((at, t) => at + aligned(t._2 * t._3 * 4))
    val buf = ByteBuffer.allocate(8192 + offsets.last).order(ByteOrder.LITTLE_ENDIAN)
    def string(s: String): Unit =
      val bytes = s.getBytes(UTF_8)
      buf.putLong(bytes.length).put(bytes): Unit
    buf.putInt(0x46554747).putInt(3).putLong(tensors.size).putLong(meta.size)
    meta.foreach { (key, value) =>
      string(key)
      value match
        case Num(n)  => buf.putInt(4).putInt(n.toInt)
        case Real(n) => buf.putInt(6).putFloat(n.toFloat)
        case Bool(b) => buf.putInt(7).put(if b then 1.toByte else 0.toByte)
        case Str(s)  => buf.putInt(8); string(s)
        case Strs(xs) => buf.putInt(9).putInt(8).putLong(xs.length); xs.foreach(string)
        case Nums(xs) => buf.putInt(9).putInt(5).putLong(xs.length); xs.foreach(buf.putInt)
        case Reals(_) | WideUnsigned(_) | Wides(_) => throw AssertionError("unexpected fixture metadata")
    }
    tensors.zip(offsets).foreach { case ((name, rows, cols), offset) =>
      string(name)
      buf.putInt(if rows == 1 then 1 else 2).putLong(cols)
      if rows != 1 then buf.putLong(rows): Unit
      buf.putInt(if half.contains(name) then 1 else 0).putLong(offset)
    }
    val start = aligned(buf.position)
    tensors.zip(offsets).foreach { case ((name, rows, cols), offset) =>
      buf.position(start + offset)
      (0 until rows).foreach(r => row(name, r, cols).foreach(v => buf.putFloat(v.toFloat)))
    }
    Files.write(path, buf.array().take(start + offsets.last)): Unit

  /** Scalar post-norm reference. Both heads see every position. */
  def expected(ids: Vector[Int], first: Boolean): Vector[Double] =
    type Row = Vector[Double]
    def add(a: Row, b: Row): Row = a.lazyZip(b).map(_ + _)
    def dot(a: Row, b: Row) = a.lazyZip(b).map(_ * _).sum
    def norm(x: Row, name: String): Row =
      val mean = x.sum / width
      val inv = 1.0 / math.sqrt(x.map(v => math.pow(v - mean, 2)).sum / width + 1e-5)
      val gain = row(name + ".weight", 0, width)
      val bias = row(name + ".bias", 0, width)
      x.indices.map(i => (x(i) - mean) * inv * gain(i) + bias(i)).toVector
    def linear(x: Row, name: String, size: Int): Row =
      val bias = row(block + name + ".bias", 0, size)
      Vector.tabulate(size)(r => dot(x, row(block + name + ".weight", r, x.size)) + bias(r))
    val x = ids.zipWithIndex.map { (id, pos) =>
      norm(add(add(row("token_embd.weight", id, width), row("token_types.weight", 0, width)), row("position_embd.weight", pos, width)), "token_embd_norm")
    }
    val q = x.map(linear(_, "attn_q", width))
    val k = x.map(linear(_, "attn_k", width))
    val v = x.map(linear(_, "attn_v", width))
    val states = x.indices.map { i =>
      val attended = Vector.tabulate(width) { d =>
        val start = d / 2 * 2
        val scores = k.map(key => math.exp(dot(q(i).slice(start, start + 2), key.slice(start, start + 2)) / math.sqrt(2)))
        scores.indices.map(j => scores(j) * v(j)(d)).sum / scores.sum
      }
      val y = norm(add(x(i), linear(attended, "attn_output", width)), block + "attn_output_norm")
      val h = linear(y, "ffn_up", hidden).map(t => t / 2 * (1 + math.tanh(math.sqrt(2 / math.Pi) * (t + 0.044715 * t * t * t))))
      norm(add(y, linear(h, "ffn_down", width)), block + "layer_output_norm")
    }
    val pooled = if first then states.head else Vector.tabulate(width)(d => states.map(_(d)).sum / ids.length)
    pooled.map(_ / math.sqrt(dot(pooled, pooled)))
