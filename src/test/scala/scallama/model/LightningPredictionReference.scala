package scallama.model

import scallama.gguf.{Dequant, GgufFile}

/** Lightning's prediction block in Double, row by row, as `research/lightning-store.md` writes it
  * down from the publisher's implementations. It shares no code with the engine but the reading
  * of the file.
  *
  * @param states the target's states before its last norm, one for each position
  */
private[model] final class LightningPredictionReference(file: GgufFile, block: Int, states: IndexedSeq[Array[Double]]):
  private def number(name: String) = file[Int](s"nemotron_h_moe.$name")
  private val (dim, heads, width) = (number("embedding_length"), number("attention.head_count"), number("attention.key_length"))
  private val (experts, used, hidden) = (number("expert_count"), number("expert_used_count"), number("expert_feed_forward_length"))
  private val keyHeads = file[IArray[Int]]("nemotron_h_moe.attention.head_count_kv")(block)

  private type Row = Array[Double]
  private def stored(name: String): Row = Dequant.all(file.tensor(name)).map(_.toDouble)
  private def own(name: String): Row = stored(s"blk.$block.$name")

  private def rms(x: Row, gain: Row): Row =
    val scale = 1 / Math.sqrt(x.map(v => v * v).sum / x.length + 1e-5)
    x.indices.map(i => x(i) * scale * gain(i)).toArray
  private def dot(a: Row, b: Row): Double = a.indices.map(i => a(i) * b(i)).sum
  /** The product of a matrix with one row of numbers for each output. */
  private def times(matrix: Row, x: Row): Row = matrix.grouped(x.length).map(dot(_, x)).toArray
  private def plus(a: Row, b: Row): Row = a.indices.map(i => a(i) + b(i)).toArray

  private val embeddings = stored("token_embd.weight").grouped(dim).toVector
  private val output     = stored("output.weight")

  /** What the predictor's own cache holds for one position. */
  private final case class Kept(key: Row, value: Row)

  private def attended(x: Row, before: Vector[Kept]): (Row, Vector[Kept]) =
    val query = times(own("attn_q.weight"), x)
    val cache = before :+ Kept(times(own("attn_k.weight"), x), times(own("attn_v.weight"), x))
    val mixed = (0 until heads).flatMap { head =>
      def part(row: Row, of: Int) = row.slice(of * width, (of + 1) * width)
      val shared = head / (heads / keyHeads)
      val scores = cache.map(kept => dot(part(query, head), part(kept.key, shared)) / Math.sqrt(width))
      val most   = scores.max
      val shares = scores.map(s => Math.exp(s - most))
      (0 until width).map(i => cache.indices.map(p => shares(p) * part(cache(p).value, shared)(i)).sum / shares.sum)
    }
    (times(own("attn_output.weight"), mixed.toArray), cache)

  private def expert(up: Row, down: Row, x: Row): Row = times(down, times(up, x).map(v => Math.pow(v.max(0), 2)))

  private def routed(x: Row): Row =
    val scores = times(own("ffn_gate_inp.weight"), x).map(v => 1 / (1 + Math.exp(-v)))
    val bias   = own("exp_probs_b.bias")
    val chosen = (0 until experts).sortBy(e => -(scores(e) + bias(e))).take(used)
    val total  = chosen.map(scores).sum
    val (ups, downs) = (own("ffn_up_exps.weight").grouped(hidden * dim).toVector, own("ffn_down_exps.weight").grouped(dim * hidden).toVector)
    chosen.map(e => expert(ups(e), downs(e), x).map(_ * scores(e) / total * 2.5)).reduce(plus)

  /** One step of the predictor: its last state and its cache, for the state of the row before and the next token. */
  private def step(state: Row, token: Int, cache: Vector[Kept]): (Row, Vector[Kept]) =
    val pair = rms(embeddings(token), own("nextn.enorm.weight")) ++ rms(state, own("nextn.hnorm.weight"))
    val x = times(own("nextn.eh_proj.weight"), pair)
    val (mixed, kept) = attended(rms(x, own("attn_norm.weight")), cache)
    val y = plus(x, mixed)
    val z = rms(y, own("post_attention_norm.weight"))
    val sum = Seq(routed(z), expert(own("ffn_up_shexp.weight"), own("ffn_down_shexp.weight"), z), y).reduce(plus)
    (rms(sum, own("nextn.shared_head_norm.weight")), kept)

  /** The logits of `proposals` tokens in a row after the target has read `tokens` and written
    * `next`. Each proposal is the likeliest token.
    */
  def drafts(tokens: IndexedSeq[Int], next: Int, proposals: Int): Vector[Array[Double]] =
    val gain  = stored("output_norm.weight")
    val after = tokens.tail :+ next
    val read  = tokens.indices.scanLeft((Array.emptyDoubleArray, Vector.empty[Kept])) { case ((_, cache), p) =>
      step(rms(states(p), gain), after(p), cache)
    }.last
    Iterator.iterate(read) { (state, cache) =>
      val logits = times(output, state)
      step(state, logits.indices.maxBy(logits), cache)
    }.take(proposals).map((state, _) => times(output, state)).toVector
