package scallama.model

import java.nio.file.{Files, Path}
import scala.util.Using
import scallama.backend.{KvCacheType, KvLayout, Span}
import scallama.cpu.DenseProducts
import scallama.gguf.GgufFile
import scallama.tokenizer.Tokenizer

/** CPU part of the owner's measurement, including real KV and layer dispatch. */
private[scallama] object DenseHostBench:
  def run(file: GgufFile, count: Int, team: DenseProducts, steps: Int = 10): Unit =
    val c = ModelConfig.fromGguf(file)
    val ids = Tokenizer.fromGguf(file).encode(Files.readString(Path.of("tools/measure/prompts/short.txt")))
    val time = new DenseTiming(() => ())
    val threshold = team.activationFrom(c.ffnDim, c.architecture.activation, (n, serial, threaded) =>
      println(f"Activation $n elements, scalar ${serial / 1e3}%.1f us, workers ${threaded / 1e3}%.1f us"))
    println(s"Parallel feed-forward activation from $threshold elements")
    Using.resource(time.processor(KvCacheType.Native, team, threshold)) { cpu =>
      val weights = Weights[cpu.type](cpu, file, c, end = Some(count))
      val stack = Layers[cpu.type](weights, c, ids.length)
      val layout = KvLayout.windowed(512, c.kvWidths.toIndexedSeq, c.attention.toIndexedSeq.map(_.window))(_ => ids.length).keeping(_ < count)
      val cache = if layout.compact then cpu.kvCache(layout) else cpu.pagedKvCache(layout)
      def pass(at: Int, tokens: Array[Int]): Unit =
        val n = tokens.length
        val x = cpu.alloc(n * c.dim)
        cpu.prepareKvAppend(cache, at, at + n)
        for (id, i) <- tokens.zipWithIndex do weights.embed(id, x, i * c.dim)
        val runs = Seq(stack.Run(cache, None, Span(0, n, at), None))
        time.pass(n, at) {
          time.timed("host-other", false) { (0 until count).foreach(stack(_, x, n, runs)) }
        }
      pass(0, ids)
      (0 until steps).foreach(i => pass(ids.length + i, ids.takeRight(1)))
    }
