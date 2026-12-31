package scallama.backend

import scallama.model.NemoConfig.StreamCount
import scallama.{loop, sumOf, topIndices}
import scallama.gguf.{Dequant, TensorInfo}
import java.util.Arrays

/** The parts of NemoChonk's pass that differ from the other decoders. Its index keeps one
  * token per block and needs no raw keys for a block that is not finished.
  */
private[scallama] trait NemoOps[B, W, M]:
  def check(headDim: Int, context: Int): Unit = ()
  def router(input: B, n: Int, weight: W, scores: B): Unit
  def prefix(span: Span, choice: BlockChoice, chosen: B): Unit
  def read(state: B, first: Int, n: Int, dim: Int, weights: W, out: B): Unit
  def write(state: B, first: Int, n: Int, dim: Int, mix: W, weights: W, update: B): Unit
  def choose(keys: B, queries: B, weights: B, index: M, span: Span, slot: Int, choice: BlockChoice, chosen: B): Unit
  def squaredRelu(x: B, count: Int): Unit
  def pack(q: B, k: B, v: B, n: Int, shape: DeltaShape, mixed: B): Unit
  def register(up: TensorInfo, down: TensorInfo, bias: W, used: Int, routing: ExpertRouting): LatentExperts[B]

private[scallama] object NemoOps:
  /** The sum of the chosen shares is divided by at least this much. The published GGUF graph of
    * Nano, which ranks by share + bias, has such a floor. The publisher's code, whose rule Flash
    * names, has none.
    */
  def leastSum(space: RouterBiasSpace): Double = space match
    case RouterBiasSpace.Score => 1.0 / 16384
    case RouterBiasSpace.Logit => 0.0

/** The two expert matrices of a layer stay with their backend from load to the last pass. */
private[scallama] trait LatentExperts[B]:
  def apply(x: B, scores: B, rows: Int, out: B): Unit

/** Experts made of an up matrix and a down matrix, with the square of a ReLU between them (Nemotron).
  * `routing` holds the model-width rows the router reads; `x` holds the rows the experts multiply,
  * which may be projected to a narrower latent width.
  */
private[scallama] trait SquaredExperts[B, W]:
  def apply(x: B, routing: B, router: W, rows: Int, out: B): Unit
  final def apply(x: B, router: W, rows: Int, out: B): Unit = apply(x, x, router, rows, out)

private[backend] final class CpuNemo(cpu: CpuBackend) extends NemoOps[Array[Float], CpuBackend.Matrix, DeltaMemory]:
  import CpuBackend.{Matrix, dot}
  private type Row = Array[Float]

  def router(input: Row, n: Int, weight: Matrix, scores: Row): Unit = cpu.matmul(input, n)(weight -> scores)

  def prefix(span: Span, choice: BlockChoice, chosen: Row): Unit =
    require(span.pos0 + span.n <= choice.most)
    loop(span.n)(t => loop(span.pos0 + t + 1)(i => chosen((span.row0 + t) * choice.most + i) = i.toFloat))

  def read(state: Row, first: Int, n: Int, dim: Int, weights: Matrix, out: Row): Unit =
    loop(n * dim) { i =>
      val at = (first + i / dim) * StreamCount * dim + i % dim
      out(i) = sumOf(StreamCount)(s => weights.data(s).toDouble * state(at + s * dim)).toFloat
    }

  /** The three outputs all read the old streams, even when the matrix mixes them. */
  def write(state: Row, first: Int, n: Int, dim: Int, mix: Matrix, weights: Matrix, update: Row): Unit =
    val old = new Array[Float](StreamCount)
    loop(n * dim) { i =>
      val at = (first + i / dim) * StreamCount * dim + i % dim
      loop(StreamCount)(s => old(s) = state(at + s * dim))
      loop(StreamCount)(s => state(at + s * dim) = dot(mix.data, s * StreamCount, old, 0, StreamCount) + weights.data(s) * update(i))
    }

  /** The head weights are signed. Only a head's query-key product goes through ReLU. */
  def choose(keys: Row, queries: Row, weights: Row, index: DeltaMemory, span: Span, slot: Int, choice: BlockChoice, chosen: Row): Unit =
    import choice.{dim, heads, most}
    val cache = index.inputs(slot)
    System.arraycopy(keys, span.row0 * dim, cache, span.pos0 * dim, span.n * dim)
    val scale = 1.0 / Math.sqrt(dim.toDouble * heads)
    loop(span.n) { t =>
      val row = span.row0 + t
      val visible = span.pos0 + t + 1
      if visible <= most then loop(visible)(i => chosen(row * most + i) = i.toFloat)
      else
        val scores = Array.tabulate(visible) { p =>
          sumOf(heads) { h =>
            val at = row * heads + h
            val score = sumOf(dim)(d => queries(at * dim + d).toDouble * cache(p * dim + d))
            weights(at) * scale * Math.max(0.0, score)
          }
        }
        val best = topIndices(scores, most).sorted
        loop(most)(i => chosen(row * most + i) = best(i).toFloat)
    }

  def pack(q: Row, k: Row, v: Row, n: Int, shape: DeltaShape, mixed: Row): Unit =
    val keys = shape.keyDim * shape.updates
    val values = shape.valueDim * shape.updates
    loop(n) { row =>
      val start = row * shape.mixedDim
      Array.copy(q, row * shape.keyDim, mixed, start, shape.keyDim)
      Array.copy(k, row * keys, mixed, start + shape.keyDim, keys)
      Array.copy(v, row * values, mixed, start + shape.keyDim + keys, values)
    }

  def register(up: TensorInfo, down: TensorInfo, bias: Matrix, used: Int, routing: ExpertRouting): LatentExperts[Row] =
    (x, scores, rows, out) => experts(x, scores, rows, up, down, bias, used, routing, out, NemoOps.leastSum(routing.biasSpace))

  private def activate(a: Float): Float =
    // The tanh cap in NemoChonk's squared ReLU applies before squaring.
    inline val cap = 16f
    val value = cap * Math.tanh(Math.max(0f, a) / cap).toFloat
    value * value

  def squaredRelu(x: Row, count: Int): Unit = loop(count)(i => x(i) = activate(x(i)))

  /** Decodes one row at a time from the mapped expert matrices. Only the selected experts
    * are read, and no decoded copy of a whole layer is kept.
    */
  def experts(x: Row, scores: Row, n: Int, up: TensorInfo, down: TensorInfo, bias: Matrix, used: Int, routing: ExpertRouting, out: Row,
      minimum: Double, activate: Float => Float = this.activate): Unit =
    val count = up.shape(0)
    val (width, hidden) = (up.cols, down.cols)
    val routes = Routing.select(scores, n, count, used, routing, Some(IArray.unsafeFromArray(bias.data)), minimum)
    val readUp = Dequant.reader(up)
    val readDown = Dequant.reader(down)
    val scratch = new Array[Float](width.max(hidden))
    val inner = new Array[Float](hidden)
    Arrays.fill(out, 0, n * width, 0f)
    loop(n * used) { i =>
      val expert = routes.experts(i)
      val offset = i / used * width
      loop(hidden) { j =>
        readUp(expert * hidden + j, scratch, 0)
        inner(j) = activate(dot(scratch, 0, x, offset, width))
      }
      loop(width) { j =>
        readDown(expert * width + j, scratch, 0)
        out(offset + j) += routes.weights(i) * dot(scratch, 0, inner, 0, hidden)
      }
    }
