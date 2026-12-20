package scallama.cpu

import java.lang.foreign.{Arena, MemorySegment}
import scala.util.Using
import scallama.Fixtures
import scallama.backend.{CpuBackend, Routes, Routing, Span}
import scallama.backend.CpuBackend.ExpertSet
import scallama.gguf.{Dequant, GgufFile, TensorInfo}
import scallama.model.{Architecture, ModelConfig, ModelStore}
import scallama.tokenizer.Tokenizer

/** Replay a short, causal Qwen3 prompt with the CPU reference. Carry the reference
  * residual into the next layer so each comparison measures that FFN's own error.
  */
object ExpertAccuracy:
  private[cpu] def methods: Seq[BenchProduct] =
    Seq(BenchProduct.Q8, BenchProduct.Q8Per32) ++ BenchProduct.library

  private[cpu] def comparisons: Seq[BenchProduct] =
    Seq(BenchProduct.Float32, BenchProduct.Packed256, BenchProduct.Packed32) ++ methods

  // Only the experts selected by these tokens need to be resident for the accuracy
  // comparison. Keep their original shares and order when renumbering the compact set.
  private def select(set: ExpertSet, ids: Array[Int], arena: Arena): PreparedExperts =
    def take(t: TensorInfo): TensorInfo =
      val bytes = t.data.byteSize() / set.count
      val data = arena.allocate(ids.length * bytes, 64)
      ids.indices.foreach(i => MemorySegment.copy(t.data, ids(i) * bytes, data, i * bytes, bytes))
      t.copy(shape = IArray(ids.length, t.shape(1), t.shape(2)), data = data)
    PreparedExperts(ExpertSet(take(set.gate), take(set.up), take(set.down)), arena)

  private[cpu] def replay(file: GgufFile, depth: Int, products: Seq[BenchProduct], prompt: String)(
      sample: (Int, Int, BenchProduct, Double, Double) => Unit): Unit =
    val config = ModelConfig.fromGguf(file)
    import config.*
    require(architecture == Architecture.Qwen3Moe && depth > 0 && depth <= layers)
    val used = experts.get.used
    val tokens = Tokenizer.fromGguf(file).encode(prompt)
    require(tokens.nonEmpty)
    val n = tokens.length
    val residual = new Array[Float](n * dim)
    tokens.indices.foreach(i => Dequant.row(file.tensor("token_embd.weight"), tokens(i), residual, i * dim))
    require(embeddingScale == 1f && file.tensorOpt("rope_freqs.weight").isEmpty)
    for l <- 0 until depth do Using.resource(CpuBackend()) { cpu =>
      def tensor(name: String) = file.tensor(s"blk.$l.$name.weight")
      def weight(name: String) = cpu.weight(tensor(name))
      val a = attention(l)
      val norm = cpu.alloc(n * dim)
      val q = cpu.alloc(n * heads * a.headDim)
      val k = cpu.alloc(n * a.kvHeads * a.headDim)
      val v = cpu.alloc(k.length)
      cpu.normalizedMatmul(residual, weight("attn_norm"), n, dim, normEps, norm)(
        weight("attn_q") -> q, weight("attn_k") -> k, weight("attn_v") -> v)
      val attended = cpu.alloc(q.length)
      val cache = cpu.kvCache(n, Seq(a.kvHeads * a.headDim))
      val frequencies = Array.tabulate(a.headDim / 2)(i => a.ropeScale * Math.pow(a.ropeBase, -2.0 * i / a.headDim))
      cpu.attend(q, k, v, attended, 0, Seq(cpu.Sequence(cache, Span(0, n, 0), None)), heads, a.kvHeads, a.headDim,
        frequencies, architecture.ropePairing, Some(weight("attn_q_norm")), Some(weight("attn_k_norm")), None, normEps,
        attentionScale, a.window)
      cpu.matmulAdding(attended, n)(weight("attn_output"), dim, residual, norm)
      cpu.rmsNorm(residual, weight("ffn_norm"), n, dim, normEps, norm)
      val router = weight("ffn_gate_inp")
      val set = ExpertSet(tensor("ffn_gate_exps"), tensor("ffn_up_exps"), tensor("ffn_down_exps"))
      val expected = cpu.alloc(n * dim)
      cpu.expertFfn(norm, n, router, set, used, architecture.activation, expected)
      val inputs = tokens.indices.map(r => norm.slice(r * dim, (r + 1) * dim))
      val routes = inputs.map { x =>
        val scores = cpu.alloc(set.count)
        cpu.matmul(x, 1)(router -> scores)
        Routing.select(scores, 1, set.count, used)
      }
      Using.resource(Arena.ofShared()) { arena =>
        val ids = routes.flatMap(_.experts).distinct.toArray
        val compactRoutes = routes.map(p => Routes(p.experts.map(ids.indexOf(_)), p.weights))
        lazy val compact = select(set, ids, arena)
        for product <- products do
          val packed = product == BenchProduct.Packed32 || product == BenchProduct.Packed256
          Using.resource(product.kernel(if packed then compact.original else set, 1, used, 4)) { kernel =>
            for r <- tokens.indices do
              val ref = expected.slice(r * dim, (r + 1) * dim)
              val actual = cpu.alloc(dim)
              if packed then kernel.layer(compact, inputs(r), 1, compactRoutes(r), architecture.activation, actual)
              else kernel.layer(set, inputs(r), 1, routes(r), architecture.activation, actual)
              val squared = actual.indices.map(i => Math.pow(actual(i).toDouble - ref(i), 2)).sum
              sample(l, r, product, Fixtures.relativeError(actual, ref), Math.sqrt(squared / ref.map(f => f.toDouble * f).sum))
          }
      }
      cpu.residual(residual, expected, n, dim, None, normEps)
    }

  private case class Observation(position: Int, product: BenchProduct, peak: Double, l2: Double)

  private def summary(rows: Seq[Observation], products: Seq[BenchProduct]): Unit =
    def percent(values: Seq[Double]): String =
      val v = values.sorted
      val n = v.length
      val median = (v((n - 1) / 2) + v(n / 2)) * 0.5
      f"${median * 100}%.6f/${v(n * 95 / 100) * 100}%.6f/${v.last * 100}%.6f"
    println("subset count product peak_percent(median/p95/max) relative_L2_percent(median/p95/max)")
    for
      (label, subset) <- Seq("all" -> rows, "first" -> rows.filter(_.position == 0), "later" -> rows.filter(_.position > 0))
      if subset.nonEmpty
      product <- products
    do
      val found = subset.filter(_.product == product)
      println(s"$label ${found.length} $product ${percent(found.map(_.peak))} ${percent(found.map(_.l2))}")

  def main(args: Array[String]): Unit =
    val path = ModelStore.resolve("qwen3:30b").fold(msg => throw IllegalArgumentException(msg), identity)
    val prompts = args.drop(1).toList match
      case List("--both") => Seq("A small copper pot", "Why is ice slippery?")
      case Nil => Seq("A small copper pot")
      case words => Seq(words.mkString(" "))
    val results = Vector.newBuilder[Observation]
    val products = comparisons
    Using.resource(GgufFile.open(path)) { file =>
      for prompt <- prompts do
        println(s"prompt=$prompt")
        replay(file, args.headOption.fold(8)(_.toInt), products, prompt) { (l, r, product, peak, rms) =>
          println(f"layer=$l%2d token=$r product=$product peak=$peak%.8g relativeL2=$rms%.8g")
          val _ = results += Observation(r, product, peak, rms)
        }
    }
    summary(results.result(), products)
