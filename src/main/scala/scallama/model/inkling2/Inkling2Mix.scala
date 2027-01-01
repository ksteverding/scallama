package scallama.model.inkling2

import scallama.Sizes
import scallama.{loop, sumOf}

/** The two operations that thread the residual state of the inkling2 loop family. Both work
  * on a single token; the caller loops over tokens. `mix` normalizes
  * the saved residual states of the blocks and the current one, and mixes them. `control`
  * weighs the current state against the loop's message. Every sum is accumulated in double
  * precision and rounded once per vector.
  */
object Inkling2Mix:
  // Mixing and control use a fixed epsilon even when the file gives another for the layer norms.
  private[scallama] inline val StateEps = 1e-6

  /** Returns the state normalized with no channel weight and the family's epsilon. Every
    * state is compared in this form.
    */
  private def norm(x: Array[Float]): Array[Float] =
    Inkling2Ops.rmsNorm(x, None, StateEps.toFloat)

  /** `mix` is attention over depth. `blocks` holds the saved residual states, oldest first
    * (b₀ .. b_{n-1}, in the order they were pushed), and `cur` is the current state. `nEmbd`
    * is `cur.length`. The states that take part in attention are `[norm(b_{n-1}), …,
    * norm(b₀), norm(cur)]`: the newest block first, the oldest block last before `cur`, and
    * `cur` itself last. With no blocks there is only the state `norm(cur)`. Query `j` is the
    * slice `query(j·nEmbd until (j+1)·nEmbd)` of the `{nEmbd, nQuery}` ggml matrix `query`.
    * Each state `s` scores `(s · queryⱼ) / √nEmbd` in double. The scores go through a plain
    * softmax with the maximum subtracted and no sink term. The answer is the convex
    * combination `Σₛ p(s)·s` of the normalized states. The `nQuery` answers are returned in
    * query order.
    */
  def mix(blocks: Seq[Array[Float]], cur: Array[Float], query: Array[Float],
      nQuery: Int): Array[Array[Float]] =
    val nEmbd      = cur.length
    val newest     = blocks.toArray.reverse.map(norm)
    val states     = newest :+ norm(cur)
    val invScale   = 1.0 / Math.sqrt(nEmbd.toDouble)
    val out        = new Array[Array[Float]](nQuery)
    loop(nQuery) { j =>
      val qAt    = j * nEmbd
      val scores = states.map(s => sumOf(nEmbd)(i => s(i).toDouble * query(qAt + i)) * invScale)
      val top    = scores.max
      val exps   = scores.map(s => Math.exp(s - top))
      val total  = sumOf(exps.length)(s => exps(s))
      val answer = new Array[Float](nEmbd)
      loop(nEmbd) { i =>
        val mixed = sumOf(states.length) { s =>
          (exps(s) / total) * states(s)(i).toDouble
        }
        answer(i) = mixed.toFloat
      }
      out(j) = answer
    }
    out

  /** `control` is the controller of the loop. `nEmbd` is `cur.length`. The gate is the
    * concatenation `[norm(cur), norm(message)]`: 2·nEmbd floats, with the first half from
    * `cur`. `down` is a ggml `{2·nEmbd, rank}` matrix, so `h = matvec(down, 2·nEmbd, rank,
    * gate)`. `gain` and `forget` are ggml `{rank, nEmbd}` matrices, so `g = tanh(matvec(gain,
    * rank, nEmbd, h))` and `f = tanh(matvec(forget, rank, nEmbd, h))`, with tanh applied
    * elementwise in double. The output keeps the raw, unnormalized values:
    * `out(i) = (1 − f(i))·cur(i) + g(i)·message(i)`.
    */
  def control(cur: Array[Float], message: Array[Float], down: Array[Float],
      gain: Array[Float], forget: Array[Float], rank: Int): Array[Float] =
    val nEmbd   = cur.length
    val normCur = norm(cur)
    val normMsg = norm(message)
    val gate    = new Array[Float](Sizes.elements(2, nEmbd))
    loop(nEmbd) { i => gate(i) = normCur(i) }
    loop(nEmbd) { i => gate(nEmbd + i) = normMsg(i) }
    val h    = Inkling2Ops.matvec(down, 2 * nEmbd, rank, gate)
    val gRaw = Inkling2Ops.matvec(gain, rank, nEmbd, h)
    val fRaw = Inkling2Ops.matvec(forget, rank, nEmbd, h)
    val out  = new Array[Float](nEmbd)
    loop(nEmbd) { i =>
      val g = Math.tanh(gRaw(i).toDouble)
      val f = Math.tanh(fRaw(i).toDouble)
      out(i) = ((1.0 - f) * cur(i).toDouble + g * message(i).toDouble).toFloat
    }
    out
