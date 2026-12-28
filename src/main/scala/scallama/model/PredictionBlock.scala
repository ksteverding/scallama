package scallama.model

import scallama.backend.{Backend, StreamSize, WeightLoader}
import scallama.gguf.{GgufFile, TensorInfo}
import scallama.{loop, Top}

/** The prediction layer that a file holds behind its target's layers (`nextn`). It is one
  * ordinary layer of the family. For the row at `t` it reads the target's state there and
  * joins it with the embedding of the token at `t + 1`. Through the target's output matrix
  * it says what follows at `t + 2`. In Qwen4 the state is the target's residual streams; in
  * Qwen3.5 it is the normalized final state.
  *
  * @param shape the layer's attention
  * @param rows  the most rows of a pass
  */
private[model] final class PredictionBlock[B <: Backend & Singleton](val target: Layers[B], file: GgufFile, config: ModelConfig, shape: AttentionShape, val rows: Int, positions: Int):
  import config.{dim, normEps, vocabSize}

  val backend: target.backend.type = target.backend
  import backend.{Buf, Weight}
  val one: ModelConfig = config.copy(attention = IArray(shape), delta = None, recurrent = IArray(false), ngrams = None, deepstack = 0)
  private val weights = Weights[backend.type](backend, file, one, positions = positions, offset = config.layers)
  val layer: Layers[backend.type] = Layers[backend.type](weights, one, rows)
  private val size    = weights.streamed.fold(StreamSize(1, dim))(_.size)

  private def named(name: String) = s"blk.${config.layers}.nextn.$name.weight"
  private val loader = WeightLoader[backend.type](backend, file)
  private def gain(name: String, elems: Int): Weight =
    val t = file.tensor(named(name))
    require(t.elems == elems, s"${t.name} has ${t.elems} values, where the prediction layer needs $elems")
    loader.float32(t.name)
  private val embedding  = gain("enorm", dim)
  private val hidden     = gain("hnorm", size.width)
  private val projection =
    val t: TensorInfo = file.tensor(named("eh_proj"))
    require(t.shape.sameElements(Seq(dim, 2 * dim)), s"${t.name} is ${t.shape.mkString("[", "×", "]")}, where the prediction layer needs [$dim×${2 * dim}]")
    backend.weight(t)
  // Qwen4 joins its streams before the output instead (`StreamWeights.beforeOutput`).
  private val finalNorm  = Option.when(weights.streamed.isEmpty)(gain("shared_head_norm", dim))

  private val joined  = backend.alloc(layer.sized(rows, Math.multiplyExact(2, size.width), "the joined states"))
  private val host    = new Array[Float](rows * dim)
  private val lastRow = backend.alloc(dim)
  private val logits  = backend.alloc(vocabSize)
  private lazy val distribution = new Array[Float](vocabSize)

  /** The states of the last pass, from which the next token would be read: rows of the model's width. */
  val states: Buf = backend.alloc(rows * dim)

  /** Runs the layer over the rows of `run`: row `i` joins `state`'s row `first + i` with `token(i)`. */
  def apply(run: layer.Run, state: Buf, first: Int)(token: Int => Int): Unit =
    val n = run.span.n
    loop(n)(i => weights.embed(token(i), host, i * dim))
    backend.write(states, host, n * dim)
    backend.pairStreams(states, state, embedding, hidden, first, n, size, normEps, joined)
    backend.matmul(joined, n * size.count)(projection -> (if weights.streamed.isDefined then layer.residuals else states))
    layer(0, states, n, Seq(run))
    finalNorm.foreach(backend.rmsNorm(states, _, n, dim, normEps, states))

  private def project(row: Int): Unit =
    backend.copy(states, row * dim, lastRow, 0, dim)
    target.multiply(lastRow, 1, dim)(target.weights.output -> logits)

  /** What follows row `row` of the last pass, as the target's output matrix gives it: the `k` largest logits, or all of them. */
  def scores(row: Int, k: Option[Int]): Array[Float] | Top =
    project(row)
    k match
      case Some(few) => backend.top(logits, 1, vocabSize, few.min(vocabSize)).head
      case None =>
        backend.read(logits, 0, distribution)
        distribution

  /** The most likely token after row `row`, where it is at least as likely as `minimum`. */
  def best(row: Int, minimum: Double): Option[Int] =
    project(row)
    backend.top(logits, 1, vocabSize, 1).head.indices.headOption.filter { token =>
      minimum <= 0 || {
        backend.read(logits, 0, distribution)
        SpeculativeGenerator.confidence(distribution, token, minimum).isDefined
      }
    }
