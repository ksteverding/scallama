package scallama.model

import java.util.concurrent.{Callable, Executors}
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scallama.backend.{Activation, CpuBackend, RoutedShard, Routing, Span}
import scallama.gguf.{GgufFile, TensorInfo}

/** One sequence of the tiny Llama fixtures. Rank workers only compute local
  * products and attention. The caller waits for them before exchanging rows.
  * It also reads their caches and routes for the test, outside the exchange.
  */
private[model] object TensorParallel:
  enum Split:
    case Hidden, Experts

  type Row = Array[Float]
  final case class Feed(row: Row, chosen: List[Int] = Nil)
  final case class Step(rows: Vector[Row], routes: Vector[List[Int]], messages: Vector[TensorExchange.Message])

  def run(file: GgufFile, tokens: Array[Int], size: Int, split: Split, pairs: Boolean = false): Vector[Step] =
    val config = ModelConfig.fromGguf(file)
    require(Set(1, 2, 4)(size) && config.heads % size == 0 && config.vocabSize % size == 0)
    Using.Manager { use =>
      val nodes = Vector.tabulate(size) { rank =>
        Node(file, config, rank, size, split, use(CpuBackend()), use(RoutedShard()))
      }
      // Close the executor before any of the backends, including on interruption.
      val pool = use(Executors.newFixedThreadPool(size))
      def parallel[A](f: Node => A): Vector[A] =
        val work = nodes.map(node => new Callable[A] { def call(): A = f(node) })
        pool.invokeAll(work.asJava).asScala.iterator.map(_.get()).toVector

      tokens.indices.toVector.map { pos =>
        val exchange = TensorExchange(size, pairs)
        val rows = Vector.newBuilder[Row]
        val routes = Vector.newBuilder[List[Int]]
        val owner = tokens(pos) / (config.vocabSize / size)
        val x = exchange.broadcast(owner, nodes(owner).embedding(tokens(pos)))

        def capture(parts: Vector[Row]): Unit =
          require(parts.tail.forall(_.sameElements(parts.head)), "ranks disagree")
          rows += parts.head.clone(): Unit

        def residual(parts: Vector[Row]): Unit =
          val reduced = exchange.sum(parts)
          for i <- nodes.indices do nodes(i).cpu.add(x(i), reduced(i), config.dim)
          capture(x)

        capture(x)
        for layer <- 0 until config.layers do
          val partial = parallel(node => node.blocks(layer).attend(x(node.rank), pos))
          for plane <- Vector[CpuBackend.Kv => IArray[Row]](_.k, _.v) do
            val copies = Math.max(1, size / config.attention(layer).kvHeads)
            rows += nodes.grouped(copies).flatMap { group =>
              val replicas = group.map(_.cacheRow(plane, layer, pos))
              require(replicas.tail.forall(_.sameElements(replicas.head)), "inconsistent KV replicas")
              replicas.head
            }.toArray
          residual(partial)
          val feed = parallel(node => node.blocks(layer).feed(x(node.rank)))
          require(feed.tail.forall(_.chosen == feed.head.chosen), "ranks chose different experts")
          routes += feed.head.chosen
          residual(feed.map(_.row))
        capture(exchange.gather(parallel(node => node.logits(x(node.rank)))))
        Step(rows.result(), routes.result(), exchange.messages)
      }
    }.get

  private final class Node(file: GgufFile, config: ModelConfig, val rank: Int, size: Int, split: Split,
      val cpu: CpuBackend, routed: RoutedShard):
    import config.{attention, dim, heads, normEps}
    private val shape = attention(0)
    require(attention.forall(_ == shape) && (shape.kvHeads % size == 0 || size % shape.kvHeads == 0))
    private val groups = shape.kvHeads.min(size)
    private val group = rank / (size / groups)
    private val kvHeads = shape.kvHeads / groups
    private val kvWidth = kvHeads * shape.headDim
    private val cache = cpu.kvCache(config.trainedContext, Seq.fill(config.layers)(kvWidth))

    def cacheRow(plane: CpuBackend.Kv => IArray[Row], layer: Int, pos: Int): Row =
      plane(cache)(layer).slice(pos * kvWidth, (pos + 1) * kvWidth)

    private def shard(name: String, axis: Int): TensorInfo =
      TensorShard.slice(file.tensor(name + ".weight"), axis, rank, size)

    private val table = shard("token_embd", 0)
    private val gain = cpu.weight(file.tensor("output_norm.weight"))
    private val output = cpu.weight(shard("output", 0))

    def embedding(id: Int): Row =
      val x = cpu.alloc(dim)
      cpu.lookUp(table, Array(id - rank * table.rows), 1, x)
      x

    def logits(x: Row): Row =
      val scores = cpu.alloc(output.rows)
      cpu.normalizedMatmul(x, gain, 1, dim, normEps, cpu.alloc(dim))(output -> scores)
      scores

    val blocks = Vector.tabulate(config.layers)(Block(_))

    final class Block(layer: Int):
      private val prefix = s"blk.$layer."
      private def whole(name: String) = cpu.weight(file.tensor(prefix + name + ".weight"))
      private def cut(name: String, axis: Int) = cpu.weight(shard(prefix + name, axis))
      private def kv(name: String) = cpu.weight(TensorShard.slice(file.tensor(prefix + name + ".weight"), 0, group, groups))
      private val attnNorm = whole("attn_norm")
      private val q = cut("attn_q", 0)
      private val k = kv("attn_k")
      private val v = kv("attn_v")
      private val o = cut("attn_output", 1)
      private val ffnNorm = whole("ffn_norm")
      private val frequencies = shape.frequencies(None, None)

      def attend(x: Row, pos: Int): Row =
        val queries = cpu.alloc(q.rows)
        val keys = cpu.alloc(kvWidth)
        val values = cpu.alloc(kvWidth)
        val attended = cpu.alloc(q.rows)
        val out = cpu.alloc(dim)
        cpu.normalizedMatmul(x, attnNorm, 1, dim, normEps, cpu.alloc(dim))(q -> queries, k -> keys, v -> values)
        val sequence = cpu.Sequence(cache, Span(0, 1, pos), None)
        cpu.attend(queries, keys, values, attended, layer, Seq(sequence), heads / size, kvHeads, shape.headDim,
          frequencies, config.architecture.ropePairing, None, None, None, normEps, config.queryKeyScale, shape.window)
        cpu.matmul(attended, 1)(o -> out)
        out

      val feed: Row => Feed = config.experts match
        case None =>
          val gate = cut("ffn_gate", 0)
          val up = cut("ffn_up", 0)
          val down = cut("ffn_down", 1)
          x =>
            val a = cpu.alloc(gate.rows)
            val b = cpu.alloc(up.rows)
            val out = cpu.alloc(dim)
            cpu.normalizedMatmul(x, ffnNorm, 1, dim, normEps, cpu.alloc(dim))(gate -> a, up -> b)
            cpu.gatedMatmul(a, b, 1, gate.rows, Activation.Silu)(down -> out)
            Feed(out)
        case Some(experts) =>
          val router = whole("ffn_gate_inp")
          def weight(name: String, hiddenAxis: Int) =
            shard(prefix + "ffn_" + name + "_exps", if split == Split.Experts then 0 else hiddenAxis)
          val local = cpu.experts(weight("gate", 1), weight("up", 1), weight("down", 2))
          val first = if split == Split.Experts then rank * local.count else 0
          x =>
            val normalized = cpu.alloc(dim)
            val scores = cpu.alloc(experts.count)
            val out = cpu.alloc(dim)
            cpu.rmsNorm(x, ffnNorm, 1, dim, normEps, normalized, first = 0)
            cpu.matmul(normalized, 1)(router -> scores)
            val routes = Routing.select(scores, 1, experts.count, experts.used)
            routed(normalized, local, first, routes, out)
            Feed(out, routes.experts.toList)
