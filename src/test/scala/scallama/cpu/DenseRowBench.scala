package scallama.cpu

import java.lang.foreign.Arena
import java.nio.file.{Files, Path}
import java.util.concurrent.atomic.AtomicInteger
import scala.annotation.tailrec
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scallama.gguf.{GgmlType, GgufFile, TensorInfo}
import scallama.loop
import scallama.model.ModelStore

/** Time every projection of the real processor prefix. Packing the input, dispatch
  * and output writes are inside each matrix clock. Repacking weights is a load cost.
  */
object DenseRowBench:
  /** Linux reports huge pages and the base page size separately, for a whole VMA. */
  private def pages(name: String, tensor: TensorInfo): Unit =
    val path = Path.of("/proc/self/smaps")
    if Files.isReadable(path) then
      val lines = Files.readAllLines(path).asScala
      val range = """([0-9a-f]+)-([0-9a-f]+) .*""".r
      val at = tensor.data.address()
      val start = lines.indexWhere {
        case range(low, high) => java.lang.Long.parseUnsignedLong(low, 16) <= at && at < java.lang.Long.parseUnsignedLong(high, 16)
        case _ => false
      }
      if start >= 0 then
        val fields = Set("KernelPageSize", "MMUPageSize", "AnonHugePages", "FilePmdMapped")
        val values = lines.view.drop(start + 1).takeWhile(l => !range.matches(l)).filter(l => fields(l.takeWhile(_ != ':')))
        println(s"$name ${tensor.name} VMA: ${values.map(_.trim.replaceAll("""\s+""", " ")).mkString(", ")}")

  private def native(ts: Seq[TensorInfo], workers: Int, team: ExpertTeam, x: Array[Float], out: Array[Float]): TensorInfo => Unit =
    val lib = Path.of(sys.env("SCALLAMA_GGML_CPU"))
    val inputs = ts.map(t => t.cols -> t.tpe).distinct.map { case key @ (cols, kind) =>
      key -> GgmlExpertRows.inputs(lib, cols, workers, mapped = true, half = kind == GgmlType.F16)(cols)
    }.toMap
    t =>
      val input = inputs(t.cols -> t.tpe)
      input.pack(x, 0)
      val next = AtomicInteger()
      team.run { w =>
        @tailrec def claim(): Unit =
          val start = next.getAndAdd(32)
          if start < t.rows then
            loop(start, (start + 32).min(t.rows), 1)(r => out(r) = input.dot(t, r, w))
            claim()
        claim()
      }

  def main(args: Array[String]): Unit =
    require(args.length >= 4, "DenseRowBench MODEL PREFIX_LAYERS float|q8|anonymous|prepared|ggml WORKERS...")
    val method = args(2)
    require(Set("float", "q8", "anonymous", "prepared", "ggml")(method))
    val model = ModelStore.resolve(args(0)).fold(msg => throw IllegalArgumentException(msg), identity)
    Using.Manager { use =>
      val f = use(GgufFile.open(model))
      val names = Seq("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
      val ts = Vector.tabulate(args(1).toInt) { i =>
        val block = f.tensors.valuesIterator.filter(t => t.shape.length == 2 && t.name.startsWith(s"blk.$i.")).toVector
        block.sortBy(t => names.indexOf(t.name.split("\\.")(2)))
      }.flatten
      for ((name, kind), matrices) <- ts.groupBy(t => t.name.split("\\.", 3).last -> t.tpe).toSeq.sortBy(_._1.toString) do
        println(f"$name%-22s $kind%-6s ${matrices.head.rows}%6d x ${matrices.head.cols}%-6d ${matrices.size}%2d matrices ${matrices.map(_.data.byteSize()).sum / 1e9}%.4f GB")
      val unsupported = ts.filterNot(t => t.tpe == GgmlType.F16 || DenseWeights.eligible(t))
      require(ts.size == args(1).toInt * names.size && ts.nonEmpty, "expected seven dense projections per processor layer")
      require(unsupported.isEmpty, s"ggml yardstick needs F16, Q4_K or Q6_K projections: ${unsupported.map(t => t.name -> t.tpe)}")
      ts.foreach(_.data.load())
      val arena = use(Arena.ofShared())
      val copies = if method == "prepared" then DenseWeights.prepare(ts, arena, Runtime.getRuntime.availableProcessors()) else Map.empty[TensorInfo, TensorInfo]
      // Same GGUF bytes and integer dot as q8, with the same backing and alignment as prepared.
      val stored = if method == "anonymous" then ts.map { t =>
        if DenseWeights.eligible(t) then t.copy(data = arena.allocate(t.data.byteSize(), 64).copyFrom(t.data)) else t
      } else ts
      val sample = ts.indices.maxBy(i => ts(i).data.byteSize())
      pages("GGUF", ts(sample))
      if method == "anonymous" || method == "prepared" then pages(method, copies.getOrElse(ts(sample), stored(sample)))
      val width = ts.map(_.cols).max
      val x = Array.tabulate(width)(i => Math.sin(i + 0.25).toFloat)
      val out = new Array[Float](ts.map(_.rows).max)
      for workers <- args.drop(3).map(_.toInt) do Using.Manager { cell =>
        val run = if method == "ggml" then native(ts, workers, cell(ExpertTeam(workers)), x, out)
          else
            val arithmetic = if method == "float" then ExpertArithmetic.Float32 else ExpertArithmetic.Q8
            val k = cell(DenseProducts(width, workers, arithmetic, layout = DenseProducts.Layout(weights = copies)))
            (t: TensorInfo) => k(t, x, 1, out)
        def time() = stored.map { t =>
          val start = System.nanoTime()
          run(t)
          (t.tpe, t.data.byteSize(), System.nanoTime() - start)
        }
        (0 until 2).foreach(_ => time())
        val passes = Vector.fill(5)(time())
        for format <- ts.map(_.tpe.toString).distinct.sorted :+ "all" do
          val rates = passes.map(_.filter(t => format == "all" || t._1.toString == format)).map(t => t.map(_._2).sum.toDouble / t.map(_._3).sum).sorted
          println(f"$workers%2d workers $method%-10s $format%-6s ${rates(2)}%7.2f GB/s")
        if method == "ggml" || method == "prepared" then
          val reference = cell(DenseProducts(width, workers, ExpertArithmetic.Q8))
          for t <- ts.distinctBy(_.tpe) do
            run(t)
            val actual = out.take(t.rows)
            reference(t, x, 1, out)
            val tolerance = if t.tpe == GgmlType.F16 then 0.002 else 1e-4
            require(scallama.Fixtures.relativeError(actual, out.take(t.rows)) < tolerance, t.toString)
      }.get
    }.get
