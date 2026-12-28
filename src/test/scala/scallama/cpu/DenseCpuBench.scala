package scallama.cpu

import scallama.median
import scala.util.Using
import scallama.gguf.GgufFile
import scallama.model.{DenseDraftCost, DenseHostBench, Input, ModelConfig, ModelStore, Transformer}
import scallama.backend.CpuBackend
import scallama.sampling.Sampler
import scallama.tokenizer.Tokenizer

/** Run the split loader's actual width sweep on a local target without CUDA. */
object DenseCpuBench:
  def main(args: Array[String]): Unit =
    require(args.length == 2 || args.drop(2).toList == List("compare-pages"), "DenseCpuBench MODEL CPU_LAYERS [compare-pages] or DenseCpuBench MODEL draft")
    Using.resource(GgufFile.open(ModelStore.resolve(args(0)).fold(msg => throw IllegalArgumentException(msg), identity))) { file =>
      if args(1) == "draft" then proposer(file) else prefix(file, args)
    }

  private def prefix(file: GgufFile, args: Array[String]): Unit =
    val count = args(1).toInt
    val layers = Vector.tabulate(count)(i => file.tensors.values.filter(t => t.shape.length == 2 && t.name.startsWith(s"blk.$i.")).toVector)
    val room = DenseLayout.Room(scallama.backend.HostMemory.available, layers.flatten.map(_.data.byteSize()).sum)
    val loaded = DenseTrial.load(layers, repeatable = false, None, room,
      if args.length > 2 then Some(DenseLayout.Float32) else DenseLayout.overrideFrom(sys.env.get("SCALLAMA_DENSE_LAYOUT")),
      scallama.cuda.DenseHistory(file, s"benchmark-$count", "cpu"))
    val result = loaded.result
    val products = loaded.products
    println(f"${layers.flatten.map(_.data.byteSize()).sum / 1e9}%.4f GB of host matrices, ${result.rate}, ${result.layout.id}, chunk=${result.chunk}, ${loaded.reason}")
    println(f"Prepare ${loaded.prepareNs / 1e9}%.2f s, prefault ${loaded.touchNs / 1e9}%.2f s, trial/warmup ${loaded.trialNs / 1e9}%.2f s, RSS ${scallama.backend.HostMemory.resident}")
    Using.resource(ExpertTeam(result.rate.workers)) { team =>
      def dispatch() =
        val start = System.nanoTime()
        team.run(_ => ())
        System.nanoTime() - start
      (0 until 32).foreach(_ => dispatch())
      val nanos = (0 until 101).map(_ => dispatch()).sorted.apply(50)
      println(f"Empty team dispatch ${nanos / 1e3}%.1f us, ${layers.map(_.size).sum} matrix dispatches per CPU prefix")
    }
    DenseHostBench.run(file, count, products)
    if args.length == 3 then
      val names = layers.flatten.map(_.name)
      for touch <- Seq(false, true, true, false) do Using.resource(GgufFile.open(file.path)) { fresh =>
        val start = System.nanoTime()
        if touch then names.foreach(name => fresh.tensor(name).data.load())
        println(f"Fresh mapping prefault=$touch ${(System.nanoTime() - start) / 1e6}%.1f ms")
        val mapped = DenseProducts(layers.flatten.map(_.cols).max, result.rate.workers, result.rate.kernel, false, layout = DenseProducts.Layout(result.chunk))
        DenseHostBench.run(fresh, count, mapped, steps = 0)
      }

  private def proposer(file: GgufFile): Unit =
    val config = ModelConfig.fromGguf(file)
    val tokenizer = Tokenizer.fromGguf(file)
    val cache = scallama.cuda.DenseHistory(file, "benchmark-host-draft", "cpu")
    val work = DenseTrial.proposer(file, config, false, DenseLayout.Room(scallama.backend.HostMemory.available, file.byteSize), cache)
    Using.resource(CpuBackend(products = Some(work.products), parallelGateFrom = work.result.activationFrom)) { cpu =>
      val session = Transformer(cpu, file, maxBatch = Transformer.DefaultBatch).newSession(8192)
      val cost = DenseDraftCost(_ => 1, 1, 0)
      val ids = tokenizer.encode(java.nio.file.Files.readString(java.nio.file.Path.of("tools/measure/prompts/short.txt")))
      try
        cost.measure(session, ids.last)
        val first = scallama.argMax(session.eval(Input.tokens(ids)))
        val (_, times) = (0 until 10).foldLeft(first -> Vector.empty[Double]) { case ((id, previous), _) =>
          val begin = System.nanoTime()
          val logits = session.eval(Array(Input.token(id)))
          val best = scallama.argMax(logits)
          Sampler.probability(logits, best)
          best -> (previous :+ (System.nanoTime() - begin) / 1e6)
        }
        println(f"CPU draft ${work.result.layout.id}, ${work.result.rate.workers} workers, ${work.reason}. " +
          f"Load step ${cost.draftNanos / 1e6}%.2f ms, ten greedy steps median ${times.median}%.2f ms.")
      finally session.release()
    }
