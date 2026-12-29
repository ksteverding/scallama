package scallama.cpu

import scallama.median
import scallama.backend.{Activation, Routes}
import scallama.backend.CpuBackend.ExpertSet
import scallama.gguf.GgmlType
import java.nio.file.{Files, Path}
import scala.jdk.CollectionConverters.*
import scala.util.{Try, Using}
import java.util.Arrays

/** Rates are bytes of the original GGUF per nanosecond (decimal GB/s). They include the
  * products, the activation and either the weighted reduction or the copy of the individual results.
  */
private[scallama] object ExpertTrial:
  /** @param bandwidth bandwidth of a row that has all its slots
    * @param start     nanoseconds a job takes in addition to its slots: waking the workers,
    *                  and the waits for the last of them
    */
  final case class Rate(kernel: ExpertArithmetic, workers: Int, bandwidth: Double, start: Double = 0.0):
    require(workers > 0 && bandwidth.isFinite && bandwidth > 0 && start.isFinite && start >= 0)
    def workspace(set: ExpertSet, used: Int): ExpertKernel =
      ExpertKernel(set, RowsPerJob, used, workers, arithmetic = kernel)

  /** The most rows whose slots form one job: as many as a decode pass of a few requests has. */
  private val RowsPerJob = 8

  // A miss must not reduce a wide expert's inputs to eight bits. The processor
  // has no 16-bit integer product, so only Float32 teams are timed.
  def automatic(wideInputs: Boolean): Option[ExpertArithmetic] =
    Option.when(wideInputs)(ExpertArithmetic.Float32)

  val FloatMargin = 0.10

  def choose(rates: Seq[Rate], forced: Option[ExpertArithmetic]): Rate =
    val best = rates.filter(r => forced.forall(_ == r.kernel)).maxBy(_.bandwidth)
    rates.filter(_.kernel == ExpertArithmetic.Float32).maxByOption(_.bandwidth)
      .filter(r => forced.isEmpty && r.bandwidth >= best.bandwidth * (1 - FloatMargin)).getOrElse(best)

  def mx(set: ExpertSet): Boolean = Seq(set.gate, set.up, set.down).forall(_.tpe == GgmlType.MXFP4)

  def canQuantize(set: ExpertSet): Boolean =
    if mx(set) then set.dim % 32 == 0 && set.hidden % 32 == 0
    else set.dim % 256 == 0 && set.hidden % 256 == 0 && Seq(set.gate, set.up, set.down).forall(QuantizedInput.supported)

  private final case class Sample(set: ExpertSet, picks: Routes):
    val tensors = set.matrices
    val bytes = tensors.map(_.data.byteSize() / set.count).sum * picks.experts.length
    val row = if set.ungated then new Array[Int](picks.experts.length) else Array.emptyIntArray

    // Resolve file faults before comparing workers. Only the actual sample is touched.
    def touch(): Unit = for t <- tensors if t.data.isMapped; e <- picks.experts do
      val bytes = t.data.byteSize() / set.count
      t.data.asSlice(e * bytes, bytes).load()

  private final class TrialRow(shape: ExpertSet, used: Int):
    private val dim = shape.dim
    private val x = Array.tabulate(dim)(i => (Math.sin(i + 1) / Math.sqrt(dim)).toFloat)
    private val out = new Array[Float](if shape.ungated then Math.multiplyExact(dim, used) else dim)
    def run(kernel: ExpertKernel, sample: Sample): Unit =
      if sample.set.ungated then kernel.products(sample.set, x, 1, sample.picks.experts, sample.row, out, 0)
      else
        Arrays.fill(out, 0f)
        kernel.layer(sample.set, x, 1, sample.picks, if sample.set.bias.isDefined then Activation.GptOss else Activation.Silu, out)

  private def warm(pass: => Unit): Unit =
    val start = System.nanoTime()
    Iterator.continually(pass).dropWhile(_ => System.nanoTime() - start < WarmNanos).next()

  /** A kept rate can skip all timing. Still exercise the live workspace and its workers
    * before the first request, as a start that runs the trials does.
    */
  def warmWorkspace(kernel: ExpertKernel, set: ExpertSet, used: Int): Unit =
    val sample = Sample(set, Routes(Array.range(0, used), Array.fill(used)(1f / used)))
    val row = TrialRow(set, used)
    warm(row.run(kernel, sample))

  /** One shared workspace shape and weight format. Every timed pass uses a different set
    * of experts. The warmup row is outside the timed sample wherever the model permits.
    */
  def measure(layers: IndexedSeq[ExpertSet], used: Int, forced: Option[ExpertArithmetic]): Rate =
    val shape = layers.head
    val cpus = Runtime.getRuntime.availableProcessors()
    val workers = (1 +: (1 to 4).map(part => ((cpus.toLong * part + 3) / 4).toInt)).distinct
    val integer = canQuantize(shape)
    val kernels = ExpertArithmetic.values.toSeq.filter(k => forced.forall(_ == k)).filter {
      case ExpertArithmetic.Float32 => true
      case ExpertArithmetic.Q8      => integer
      case ExpertArithmetic.Q8Per32 => integer && (mx(shape) || forced.contains(ExpertArithmetic.Q8Per32))
    }
    require(kernels.nonEmpty, "integer experts require whole K or MXFP4 row blocks")
    val candidates = for w <- workers; k <- kernels yield (w, k)
    val shares = Array.fill(used)(1f / used)
    def sample(i: Int): Sample =
      val first = (i / layers.size).toLong * used
      Sample(layers(i % layers.size), Routes(Array.tabulate(used)(j => ((first + j) % shape.count).toInt), shares))
    val available = layers.size * Math.ceilDiv(shape.count, used)
    val visits = 1 + Samples * candidates.size
    // Cycle through at least two last-level caches. If no cache size is reported, use
    // different experts for every timed visit, up to what the checkpoint contains.
    val needed = cacheBytes.fold(visits.toLong)(b => 1 + Math.ceilDiv(2 * b, sample(0).bytes))
    val size = needed.max(1 + Samples).min(visits).min(available).toInt
    val samples = Vector.tabulate(size)(sample)
    samples.foreach(_.touch())
    val row = TrialRow(shape, used)
    for arithmetic <- kernels do
      Using.resource(ExpertKernel(shape, 1, used, workers.last, arithmetic = arithmetic)) { kernel =>
        warm(row.run(kernel, samples.head))
      }
    val cold = if samples.size > 1 then samples.tail else samples
    val rates = candidates.zipWithIndex.map { case ((w, arithmetic), at) =>
      Using.resource(ExpertKernel(shape, 1, used, w, arithmetic = arithmetic)) { kernel =>
        row.run(kernel, samples.head)
        val speeds = Vector.tabulate(Samples) { i =>
          val s = cold((at * Samples + i) % cold.size)
          val start = System.nanoTime()
          row.run(kernel, s)
          s.bytes.toDouble / (System.nanoTime() - start).max(1L)
        }
        Rate(arithmetic, w, speeds.median)
      }
    }
    val best = choose(rates, forced)
    // A row with one expert that is not on the card, on the same team: what it takes beyond its share of a whole row.
    val alone = Using.resource(ExpertKernel(shape, 1, used, best.workers, arithmetic = best.kernel)) { kernel =>
      val times = Vector.tabulate(3 * Samples) { i =>
        val s = cold(i % cold.size)
        val single = Sample(s.set, Routes(s.picks.experts.slice(i % used, i % used + 1), Array(1f)))
        val start = System.nanoTime()
        row.run(kernel, single)
        (System.nanoTime() - start).toDouble
      }
      times.median
    }
    val whole = sample(0).bytes / best.bandwidth
    best.copy(start = if used == 1 then 0.0 else ((used * alone - whole) / (used - 1)).max(0.0))

  private lazy val cacheBytes: Option[Long] = Try {
    val root = Path.of("/sys/devices/system/cpu/cpu0/cache")
    Using.resource(Files.list(root)) { files =>
      files.iterator().asScala.filter(Files.isDirectory(_)).filter { entry =>
        Set("Data", "Unified").contains(Files.readString(entry.resolve("type")).trim)
      }.flatMap { entry =>
        Files.readString(entry.resolve("size")).trim match
          case s"${n}K" => n.toLongOption.map(_ * 1024)
          case s"${n}M" => n.toLongOption.map(_ * 1024 * 1024)
          case raw => raw.toLongOption
      }.maxOption
    }
  }.toOption.flatten

  // Both worker trials warm up the products before timing. Three samples let the median
  // discard one slow pass. The sample count and warmup time are chosen, not measured.
  private[cpu] inline val Samples = 3
  private[cpu] inline val WarmNanos = 250_000_000L
