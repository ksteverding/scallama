package scallama.model

import scallama.{dot, loop, sumOf}
import scallama.gguf.{Dequant, GgufFile, TensorInfo}

/** Per-layer Jacobian-lens (or logit-lens) readout directions in residual-stream space.
  *
  * For a token `t` with output row `w_t` and final normalization gain `g`, let `u_t = w_t * g`.
  * At layer `l` with Jacobian matrix `J_l`, the unnormalized direction is `v_{t,l} = J_l^T u_t`
  * (or `u_t` itself when there is no matrix for `l`, as in the logit lens or at the target layer).
  * For any residual state `h`, `<v_{t,l}, h> = <u_t, J_l h> = rms(J_l h) * logit(t | h)` before
  * any output logit scale or soft cap (Gurnee et al., 2026, §§2.1, 2.5).
  *
  * Shared by [[LensSteering]] and directional watch probes so per-word, per-layer directions are
  * defined and computed in one place.
  */
final class LensDirectionSet private[model] (
    val dim: Int,
    private val vectors: Map[Int, Map[Int, Array[Float]]],
):
  /** Raw direction `v_{t,l}` for `layer` and `token`, if prepared. */
  def raw(layer: Int, token: Int): Option[Array[Float]] = vectors.get(layer).flatMap(_.get(token))

  /** Unit-normalized direction `v_{t,l} / ||v_{t,l}||_2` for `layer` and `token`, if prepared. */
  def unit(layer: Int, token: Int): Option[Array[Float]] = raw(layer, token).map(LensDirections.unit)

  /** Layers present in this direction set, sorted. */
  def layers: IndexedSeq[Int] = vectors.keys.toIndexedSeq.sorted

  /** Token IDs prepared for `layer`. */
  def tokensAt(layer: Int): Set[Int] = vectors.get(layer).fold(Set.empty[Int])(_.keySet)

object LensDirections:
  /** Decodes `w_t * g` for each distinct token ID in `tokens`, reading only the requested rows of
    * the output projection (or tied embedding table) and the final normalization gain.
    */
  private[model] def weightedRows(gguf: GgufFile, tokens: Seq[Int], dim: Int): Map[Int, Array[Float]] =
    val distinct = tokens.distinct
    if distinct.isEmpty then Map.empty
    else
      val gain   = gguf.tensorOpt("output_norm.weight").orElse(gguf.tensorOpt("token_embd_norm.weight")).map(Dequant.all)
      val head   = gguf.tensorOpt("output.weight").getOrElse(gguf.tensor("token_embd.weight"))
      val reader = Dequant.reader(head)
      distinct.map { id =>
        val row = new Array[Float](dim)
        reader(id, row, 0)
        gain.foreach(g => loop(dim)(i => row(i) *= g(i)))
        id -> row
      }.toMap

  /** Builds raw directions `v_{t,l} = J_l^T (w_t * g)` for every `(layer, token)` pair.
    * Decodes each Jacobian matrix row once across all requested tokens so no full `d x d` copy
    * is held in memory or VRAM. Layers without a matrix in `lens` (the target layer, or any layer
    * when `lens` is `None`) use `w_t * g` directly.
    */
  private[model] def raw(gguf: GgufFile, lens: Option[JacobianLens], tokens: Seq[Int], layers: Seq[Int], dim: Int): LensDirectionSet =
    val distinctTokens = tokens.distinct.toIndexedSeq
    val distinctLayers = layers.distinct.sorted
    val weighted       = weightedRows(gguf, distinctTokens, dim)
    val baseRows       = distinctTokens.map(weighted)
    val byLayer = distinctLayers.map { layer =>
      val mapped = lens.flatMap(_.matrix(layer)) match
        case None         => distinctTokens.zip(baseRows).toMap
        case Some(tensor) => distinctTokens.zip(transposeMultiplyAll(tensor, baseRows, dim)).toMap
      layer -> mapped
    }.toMap
    new LensDirectionSet(dim, byLayer)

  /** Computes `J^T u` where `tensor` stores `J` row-major `[dim, dim]`, decoding one row at a time. */
  private[model] def transposeMultiply(tensor: TensorInfo, u: Array[Float], dim: Int): Array[Float] =
    transposeMultiplyAll(tensor, IndexedSeq(u), dim).head

  /** Computes `J^T u_k` for every vector `u_k` in `us` in a single row-by-row pass over `tensor`. */
  private[model] def transposeMultiplyAll(tensor: TensorInfo, us: IndexedSeq[Array[Float]], dim: Int): IndexedSeq[Array[Float]] =
    if us.isEmpty then IndexedSeq.empty
    else
      val reader = Dequant.reader(tensor)
      val row    = new Array[Float](dim)
      val accs   = Array.fill(us.length)(new Array[Double](dim))
      loop(dim) { o =>
        reader(o, row, 0)
        loop(us.length) { k =>
          val uo = us(k)(o).toDouble
          if uo != 0.0 then
            val acc = accs(k)
            loop(dim)(j => acc(j) += uo * row(j).toDouble)
        }
      }
      IndexedSeq.tabulate(us.length) { k =>
        val out = new Array[Float](dim)
        val acc = accs(k)
        loop(dim)(j => out(j) = acc(j).toFloat)
        out
      }

  /** Unit vector `v / ||v||_2`, requiring a non-zero norm. */
  def unit(v: Array[Float]): Array[Float] =
    val norm = Math.sqrt(sumOf(v.length)(i => v(i).toDouble * v(i).toDouble))
    require(norm > 1e-12, "lens direction has zero length")
    val out = new Array[Float](v.length)
    loop(v.length)(i => out(i) = (v(i).toDouble / norm).toFloat)
    out

  /** Unit vector in the direction of `pos - neg`. */
  def unitDiff(pos: Array[Float], neg: Array[Float]): Array[Float] =
    require(pos.length == neg.length, s"direction lengths differ (${pos.length} vs ${neg.length})")
    val diff = new Array[Float](pos.length)
    loop(pos.length)(i => diff(i) = pos(i) - neg(i))
    unit(diff)

  /** Inner product `<rawDir, state[offset .. offset + dim)>`, equal to `rms(J_l h) * logit(t | h)`. */
  def projection(rawDir: Array[Float], state: Array[Float], offset: Int = 0): Double =
    dot(rawDir, 0, state, offset, rawDir.length)

  /** Euclidean norm `||state[offset .. offset + dim)||_2`, reusable across many word probes on one state. */
  def stateNorm(state: Array[Float], dim: Int, offset: Int = 0): Double =
    Math.sqrt(dot(state, offset, state, offset, dim))

  /** Cosine similarity `<unitDir, state[offset .. offset + dim)> / ||state||_2`, or 0 for a zero state. */
  def cosine(unitDir: Array[Float], state: Array[Float], offset: Int = 0): Double =
    cosineWithNorm(unitDir, state, stateNorm(state, unitDir.length, offset), offset)

  /** Cosine similarity reusing a precomputed `norm = stateNorm(state, unitDir.length, offset)`. */
  def cosineWithNorm(unitDir: Array[Float], state: Array[Float], norm: Double, offset: Int = 0): Double =
    if norm <= 1e-12 then 0.0 else dot(unitDir, 0, state, offset, unitDir.length) / norm

  /** Control-normalized z-score `(<v_t, h> - mean_c <v_c, h>) / std_c(<v_c, h>)`.
    * Because the unknown scalar `rms(J_l h)` multiplies every token's pre-RMSNorm projection equally,
    * this equals the exact z-score of `logit(t | h)` against the control tokens' logits without
    * computing `J_l h` or the full vocabulary projection (compare Gurnee et al., 2026, §A.21).
    * Returns 0.0 when control variance is zero or no controls are given.
    */
  def controlZScore(rawDir: Array[Float], controls: IndexedSeq[Array[Float]], state: Array[Float], offset: Int = 0): Double =
    if controls.length < 2 then 0.0
    else
      val scores = new Array[Double](controls.length)
      val mean   = sumOf(controls.length) { i =>
        val s = projection(controls(i), state, offset)
        scores(i) = s
        s
      } / controls.length
      val variance = sumOf(controls.length) { i =>
        val d = scores(i) - mean
        d * d
      } / controls.length
      val std = Math.sqrt(variance)
      if std <= 1e-12 then 0.0 else (projection(rawDir, state, offset) - mean) / std
