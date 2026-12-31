package scallama.model

import scallama.{loop, sumOf}

/** Recompute a Muse Glimmer DFlash2 block in Double from the fixture's original weights.
  * The equations follow dflash_model.py, dflash2.py and dflash2_sampling.h in
  * ExecuTorch's examples/models/muse-glimmer at 3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574.
  */
private[scallama] object DFlashReference:
  /** Each layer contributes its entire block after both residual additions. For each
    * requested mask, logits follow token ID order and candidates follow decreasing adjusted score.
    */
  final case class Result(states: Vector[Array[Double]], logits: Array[Double], selected: Vector[Vector[(Int, Double)]])

  def apply(f: TinyDFlash, features: Array[Float], pending: Int, length: Int): Result =
    Draft(f).run(features, pending, length)

  private type Row = Array[Double]
  private type Rows = Array[Row]

  private def linear(weights: Array[Float])(x: Row): Row =
    Array.tabulate(weights.length / x.length) { r =>
      sumOf(x.length)(c => x(c) * weights(r * x.length + c))
    }

  private final class Draft(f: TinyDFlash):
    private val half = f.headDim / 2
    private val frequency = Array.tabulate(half)(j => Math.pow(f.base, -2.0 * j / f.headDim))

    private def rms(x: Row, gain: Array[Float]): Row =
      val squares = sumOf(x.length)(i => x(i) * x(i))
      val divisor = Math.sqrt(squares / x.length + f.eps)
      Array.tabulate(x.length)(i => x(i) * gain(i) / divisor)

    def run(features: Array[Float], pending: Int, length: Int): Result =
      val width = f.targetLayers.size * f.dim
      require(features.length % width == 0 && length >= 0 && length < f.blockSize)
      val context = features.grouped(width).map { row =>
        rms(linear(f.draft("fc.weight"))(row.map(_.toDouble)), f.draft("enc.output_norm.weight"))
      }.toArray
      val embedding = f.target("token_embd.weight")
      val block = Array.tabulate(f.blockSize, f.dim) { (r, c) =>
        val id = if r == 0 then pending else f.mask
        embedding(id * f.dim + c).toDouble
      }
      val states = Vector.range(0, f.layers).scanLeft(block) { (input, i) =>
        val attended = sublayer(input, s"blk.$i.attn")(attention(i, context, _))
        sublayer(attended, s"blk.$i.ffn")(feedForward(i, _))
      }.tail
      // A requested mask can attend to later masks, even ones we never score.
      val masks = states.last.slice(1, length + 1).map(x => rms(x, f.draft("output_norm.weight")))
      val logits = masks.map(linear(f.target("output.weight")))
      Result(states.map(_.flatten), logits.flatten, select(masks, logits, pending))

    private def sublayer(input: Rows, name: String)(compute: Rows => Rows): Rows =
      val normalized = input.map(x => rms(x, f.draft(s"${name}_norm.weight")))
      val base = f.draft(s"${name}_conv_base")
      val delta = normalized.map(linear(f.draft(s"${name}_conv_proj.weight")))
      val groups = f.dim / f.group

      // Both stages take their coefficients from the same normalized row. Only the
      // values being multiplied shift back by one row for the second tap.
      def convolve(values: Rows, stage: Int): Rows =
        Array.tabulate(f.blockSize, f.dim) { (r, c) =>
          sumOf(2) { tap =>
            if tap > r then 0.0
            else
              val kernel = 2 * stage + tap
              val coefficient = base(kernel * f.dim + c) + delta(r)(kernel * groups + c / f.group)
              coefficient * values(r - tap)(c)
          }
        }

      val projected = compute(convolve(normalized, stage = 0))
      val update = convolve(projected, stage = 1)
      Array.tabulate(f.blockSize, f.dim)((r, c) => input(r)(c) + update(r)(c))

    private def feedForward(i: Int, input: Rows): Rows =
      val gate = f.draft(s"blk.$i.ffn_gate.weight")
      val up = f.draft(s"blk.$i.ffn_up.weight")
      val down = f.draft(s"blk.$i.ffn_down.weight")
      input.map { x =>
        val g = linear(gate)(x)
        val u = linear(up)(x)
        linear(down)(Array.tabulate(f.ffn)(j => g(j) / (1.0 + Math.exp(-g(j))) * u(j)))
      }

    private def rotate(head: Row, position: Int): Row =
      val out = new Array[Double](f.headDim)
      loop(half) { j =>
        val angle = position * frequency(j)
        val cos = Math.cos(angle)
        val sin = Math.sin(angle)
        out(j) = head(j) * cos - head(j + half) * sin
        out(j + half) = head(j) * sin + head(j + half) * cos
      }
      out

    private def attention(i: Int, context: Rows, block: Rows): Rows =
      def heads(kind: String, rows: Rows, start: Int): Array[Rows] =
        val projection = f.draft(s"blk.$i.attn_$kind.weight")
        val gain = f.draft(s"blk.$i.attn_${kind}_norm.weight")
        Array.tabulate(rows.length) { r =>
          linear(projection)(rows(r)).grouped(f.headDim).map(h => rotate(rms(h, gain), start + r)).toArray
        }

      val all = context ++ block
      val keys = heads("k", all, start = 0)
      val queries = heads("q", block, start = context.length)
      val values = all.map(linear(f.draft(s"blk.$i.attn_v.weight")))
      val output = f.draft(s"blk.$i.attn_output.weight")
      Array.tabulate(f.blockSize) { r =>
        val position = context.length + r
        val visible = all.indices.filter(t => Math.abs(t - position) < f.window).toArray
        val attended = Array.tabulate(f.heads) { h =>
          val kv = h / (f.heads / f.kvHeads)
          val query = queries(r)(h)
          val scores = visible.map { t =>
            val key = keys(t)(kv)
            val product = sumOf(f.headDim)(j => query(j) * key(j))
            product / Math.sqrt(f.headDim)
          }
          val peak = scores.max
          val mass = scores.map(s => Math.exp(s - peak))
          val total = mass.sum
          Array.tabulate(f.headDim) { j =>
            sumOf(visible.length)(k => mass(k) * values(visible(k))(kv * f.headDim + j)) / total
          }
        }
        linear(output)(attended.flatten)
      }

    private def select(masks: Rows, logits: Rows, pending: Int): Vector[Vector[(Int, Double)]] =
      val predecessor = f.draft("selector_predecessor.weight")
      val successor = f.draft("selector_successor.weight")
      val projection = f.draft("selector_hidden.weight")
      masks.indices.foldLeft(Vector.empty[Vector[(Int, Double)]]) { (path, i) =>
        val previous = path.lastOption.fold(pending)(_.head._1)
        val hidden = linear(projection)(masks(i))
        val raw = logits(i)
        val candidates = raw.indices.toVector.sortBy(id => -raw(id)).take(f.topK)
        val adjusted = candidates.map { id =>
          val correction = sumOf(f.rank) { j =>
            predecessor(previous * f.rank + j) * hidden(j) * successor(id * f.rank + j)
          }
          id -> (raw(id) + correction)
        }
        path :+ adjusted.sortBy((id, score) => (-score, id))
      }
