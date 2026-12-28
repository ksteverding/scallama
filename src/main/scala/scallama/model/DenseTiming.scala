package scallama.model

import scala.collection.mutable
import java.nio.file.{Files, Path}
import scala.util.Try
import scallama.backend.{CpuBackend, KvCacheType, Span}
import scallama.cpu.DenseProducts

/** Measures exclusive wall time on the engine thread. A staged copy launched before CPU work
  * is charged only for its exposed wait, the part that the CPU work does not hide. Fences
  * disturb timings, so throughput comparisons run with this diagnostic off.
  */
private[scallama] final class DenseTiming(sync: () => Unit, log: String => Unit = Console.err.println, clock: () => Long = System.nanoTime):
  private val times = mutable.LinkedHashMap.empty[String, Long].withDefaultValue(0L)
  private val stat = Path.of("/proc/self/stat")
  private def faults = Option.when(Files.isReadable(stat))(Try {
    val line = Files.readString(stat)
    val fields = line.substring(line.lastIndexOf(')') + 2).split(" ")
    fields(7).toLong -> fields(9).toLong
  }.toOption).flatten
  def timed[A](key: String, fence: Boolean)(run: => A): A =
    val before = times.values.sum
    val start = clock()
    val result = run
    if fence then sync()
    val elapsed = clock() - start
    times(key) += elapsed - (times.values.sum - before)
    result

  def pass[A](rows: Int, position: Int)(run: => A): A =
    times.clear()
    sync()
    val before = faults
    val result = timed("other", true)(run)
    val ms = times.map((k, v) => f"$k=${v / 1e6}%.2f").mkString(" ")
    val paging = for b <- before; a <- faults yield s" minor-faults=${a._1 - b._1} major-faults=${a._2 - b._2}"
    log(f"Dense pass rows=$rows position=$position ms=${times.values.sum / 1e6}%.2f $ms" + paging.getOrElse(""))
    result

  def processor(format: KvCacheType, team: DenseProducts, gateFrom: Int = Int.MaxValue): CpuBackend =
    new Profiled(format, team, gateFrom)
  private class Profiled(format: KvCacheType, team: DenseProducts, gateFrom: Int) extends CpuBackend(format, products = Some(team), parallelGateFrom = gateFrom):
    override def matmul(x: Buf, n: Int)(products: (Weight, Buf)*): Unit =
      timed("host-products", false)(super.matmul(x, n)(products*))
    override def attention(q: Buf, cache: KvCache, layer: Int, span: Span, heads: Int, kvHeads: Int, headDim: Int, scale: Float, window: Int, out: Buf, sinks: Option[Weight], cap: Option[Float]): Unit =
      timed("host-attention", false)(super.attention(q, cache, layer, span, heads, kvHeads, headDim, scale, window, out, sinks, cap))

private[scallama] object DenseTiming:
  inline def apply[A](timing: Option[DenseTiming], key: String, fence: Boolean = false)(inline run: A): A =
    timing match
      case Some(t) => t.timed(key, fence)(run)
      case None => run
