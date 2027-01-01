package scallama.model

import scallama.Sizes
import scallama.loop
import scallama.backend.MemorySize
import scallama.gguf.{GgufError, GgufFile, MetaReader}
import java.lang.Long.remainderUnsigned

/** The residual streams of a model that keeps more than one stream (hyper-connections):
  * `count` streams, each of the model's width, and `lowRank`, the width of the product by
  * which a mixer gates them.
  */
final case class StreamShape(count: Int, lowRank: Int):
  require(count > 1 && lowRank > 0, s"hyper-connections need more than one stream and a positive rank, got $count and $lowRank")

/** Attention over the blocks that an indexer scores best. Qwen4 averages the keys of each
  * block and includes the unfinished block in addition to `budget` tokens. NemoChonk scores
  * each token separately, so its block has one key and is always complete.
  */
final case class IndexerShape(heads: Int, headDim: Int, budget: Int, block: Int):
  require(heads > 0 && headDim > 0, s"an indexer needs heads of a positive width, got $heads of $headDim")
  require(block > 0 && budget > 0 && budget % block == 0, s"an indexer's budget of $budget tokens is not whole blocks of $block")
  /** The longest sequence for which the indexer chooses every finished block, so attention sees all of it. */
  def exactUntil: Int = (budget.toLong + block - 1).min(Int.MaxValue).toInt

  /** Only a block of several positions keeps raw keys to pool from; a block of one position
    * keeps no raw keys.
    */
  private[model] def memory(held: Int, raw: Boolean): MemorySize =
    MemorySize(if raw && block > 1 then Math.multiplyExact(held, headDim) else 0, Math.multiplyExact(held / block, headDim))

  private[model] def planes(layers: Int, held: Int, raw: Boolean): Seq[Long] =
    val size = memory(held, raw)
    if block == 1 then Seq(Math.multiplyExact(4L * layers, size.window.toLong)) else size.devicePlanes(layers)

/** Hashed n-gram embeddings (Qwen4). In layer `layer`, a token and the `size - 1` tokens
  * before it choose rows of one table. There are `headsPerSize` heads for each n-gram
  * length from two to `size`.
  *
  * @param width       values in a row of the table
  * @param kernel      taps of the convolution over what the rows become; the convolution is
  *                    dilated by `size`
  * @param endToken    the token that cuts the window, and what a missing predecessor counts as
  * @param imageToken  what a row of a picture counts as
  * @param videoToken  what a row of a pair of a video's frames counts as. The model's own
  *                    code hashes the prompt's tokens, which are the video's where its
  *                    frames stand
  * @param multipliers for each position in the window, what its token is multiplied by
  *                    (64 bits, wrapping)
  * @param offsets     for each head, where its rows begin in the table
  * @param moduli      for each head, how many rows it has
  */
final case class NgramShape(layer: Int, size: Int, headsPerSize: Int, width: Int, kernel: Int, endToken: Int, imageToken: Int, videoToken: Int,
    multipliers: IArray[Long], offsets: IArray[Int], moduli: IArray[Int]):
  def heads: Int = Sizes.elements(size - 1, headsPerSize)
  /** The rows of history that the convolution needs for a sequence. */
  def history: Int = Math.multiplyExact(kernel - 1, size)
  /** Rows the table must have. */
  def rows: Int = (0 until heads).map(h => offsets(h) + moduli(h)).max

  /** Whether a table shape (rows first) is one the hash reads: rows of `width`, enough of
    * them, and no other dimension.
    */
  def reads(table: IArray[Int]): Boolean = table.length == 2 && table(1) == width && table(0) >= rows

  /** The rows of the table for a token. `window(0)` is the token and `window(s)` is the token
    * `s` positions before it; a missing token counts as `endToken`. An end token that comes
    * before the token in the text cuts the window: it and every token older than it count as
    * end tokens.
    */
  def rowsOf(window: IndexedSeq[Int]): IArray[Int] =
    require(window.length == size, s"an n-gram window of ${window.length} tokens, where the model reads $size")
    val rows = new Array[Int](heads)
    choose(window.toArray, rows, 0)
    IArray.unsafeFromArray(rows)

  /** Writes the same rows into `rows` from `first` on. A prompt's pass asks for thousands of
    * them while the card waits.
    */
  private def choose(window: Array[Int], rows: Array[Int], first: Int): Unit =
    val cut = (1 until size).find(window(_) == endToken).getOrElse(size)
    def at(place: Int) = if place < cut then window(place) else endToken
    for longer <- 0 until size - 1 do
      val mixed = (0 until longer + 2).foldLeft(0L)((hash, place) => hash ^ (at(place).toLong * multipliers(place)))
      loop(headsPerSize) { i =>
        val head = Sizes.elements(longer, headsPerSize) + i
        rows(first + head) = (remainderUnsigned(mixed, moduli(head).toLong) + offsets(head)).toInt
      }

  /** The rows of the table for each of the `n` rows of a pass, head after head. A row that
    * is not a token counts as `imageToken`, or as `videoToken` where its source is a
    * video's. A row that a sequence never read counts as `endToken`.
    */
  def rowsOfPass(n: Int, sequences: Seq[NgramShape.Read]): Array[Int] =
    val rows = new Array[Int](Sizes.elements(n, heads))
    // llama.cpp stores the image token in the cache cell of a row that is not a token, and
    // reads predecessors from those cells.
    for read <- sequences; t <- read.inputs.indices do
      def counted(input: Input) = input.fold(identity)((source, _) => if read.video(source) then videoToken else imageToken)
      val window = Array.tabulate(size)(back => if back <= t then counted(read.inputs(t - back)) else read.earlier(back - t).fold(endToken)(counted))
      choose(window, rows, Sizes.elements(read.row0 + t, heads))
    rows

object NgramShape:
  /** The inputs of one sequence in a pass, from row `row0` on. `earlier(back)` is the input
    * the sequence read `back` positions before the pass, if it read that many. `video` says
    * which of its sources are a video's frames.
    */
  final case class Read(row0: Int, inputs: Array[Input], earlier: Int => Option[Input], video: SourceId => Boolean = _ => false)

/** What a Qwen4 file says beyond the common settings (`ModelConfig.fromGguf`). */
private[model] final case class Qwen4Config(streams: StreamShape, indexer: IndexerShape, ngrams: Option[NgramShape])

private[model] object Qwen4Config:
  def apply(g: GgufFile, layers: Int, recurrent: IArray[Boolean]): Qwen4Config =
    val family = Architecture.Qwen4.id
    def required[A: MetaReader](name: String): A         = g[A](s"$family.$name")
    def optional[A: MetaReader](name: String): Option[A] = g.get[A](s"$family.$name")

    // One block size for every layer of attention; a layer of linear attention has none.
    val ratios = optional[IArray[Int]]("attention.compress_ratios").getOrElse(IArray.empty[Int])
    require(ratios.length >= layers, s"attention.compress_ratios has ${ratios.length} entries, fewer than the model's $layers layers")
    require((0 until layers).forall(l => recurrent(l) == (ratios(l) == 0)), "a layer of attention without a block size, or a block size on a layer of linear attention")
    val blocks = ratios.take(layers).filter(_ != 0).distinct
    require(blocks.length == 1, s"layers of attention with block sizes ${blocks.mkString(", ")}, where the engine reads one for all")
    require(blocks(0) > 1, s"Qwen4's attention.compress_ratios must group several tokens, got ${blocks(0)}")
    val indexer = IndexerShape(
      required[Int]("attention.indexer.head_count"),
      required[Int]("attention.indexer.key_length"),
      required[Int]("attention.indexer.top_k"),
      blocks(0))

    val table   = optional[IArray[Int]]("ple.layers").map(ngrams(g, _, layers, recurrent))
    val streams = StreamShape(required[Int]("hyper_connection.count"), required[Int]("hyper_connection.low_rank"))
    Qwen4Config(streams, indexer, table)

  /** The n-gram embeddings, with their table in the file checked against the hash.
    *
    * @param at the layers that read them
    */
  private def ngrams(g: GgufFile, at: IArray[Int], layers: Int, recurrent: IArray[Boolean]): NgramShape =
    def required[A: MetaReader](name: String): A = g[A](s"${Architecture.Qwen4.id}.$name")
    require(at.length == 1 && at(0) >= 0 && at(0) < layers && recurrent(at(0)),
      s"n-gram embeddings in layers ${at.mkString(", ")}, where the engine reads them in one layer of linear attention")
    val size = required[Int]("ple.ngram_size")
    val per  = required[Int]("ple.heads_per_ngram")
    require(size >= 2 && size <= 8 && per >= 1 && per <= 64, s"n-grams of up to $size tokens with $per heads each are not a table this engine reads")
    val heads       = Sizes.elements(size - 1, per)
    val multipliers = required[IArray[Long]]("ple.layer_multipliers")
    val offsets     = required[IArray[Int]]("ple.head_offsets")
    val moduli      = required[IArray[Int]]("ple.head_vocab_sizes")
    require(multipliers.length >= size && offsets.length >= heads && moduli.length >= heads,
      "the n-gram hash has fewer multipliers or heads than the model reads")
    require((0 until heads).forall(h => moduli(h) > 0 && offsets(h) >= 0 && offsets(h).toLong + moduli(h) <= Int.MaxValue),
      "the rows of an n-gram head do not fit a row index")
    val end   = required[Int]("ple.eos_token_id")
    val image = g.get[Int](s"${Architecture.Qwen4.id}.ple.image_token_id").filter(_ != 0).getOrElse(end)
    val video = g.get[IArray[String]]("tokenizer.ggml.tokens").map(_.indexOf("<|video_pad|>")).filter(_ >= 0).getOrElse(image)
    val shape = NgramShape(
      layer = at(0), size = size, headsPerSize = per, width = required[Int]("embedding_length_per_layer_input"), kernel = required[Int]("ple.conv_kernel"),
      endToken = end, imageToken = image, videoToken = video,
      multipliers = multipliers.take(size), offsets = offsets.take(heads), moduli = moduli.take(heads))
    require(shape.width > 0 && shape.kernel > 0, "the n-gram table has no row width or no convolution")
    val table = g.tensorOpt("per_layer_token_embd.weight").getOrElse(throw GgufError(
      s"${g.path} leaves out its n-gram table (per_layer_token_embd.weight), as tuned Qwen4 files do: name a file or model that has it with " +
        "--ngram-table, for example the model it was tuned from (llama.cpp's --ple)"))
    require(shape.reads(table.shape), s"${table.name} is ${table.shape.mkString("×")}, where the hash reads ${shape.rows} rows of ${shape.width}")
    shape
