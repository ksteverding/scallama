package scallama.cuda

import scallama.backend.{HostMemory, TrialConditions}
import java.nio.ByteBuffer
import java.nio.charset.StandardCharsets.US_ASCII
import java.nio.file.{Files, Path}
import java.util.Arrays
import scallama.gguf.GgufFile
import java.security.MessageDigest
import scallama.cpu.{ExpertArithmetic, ExpertTrial}
import scala.io.Source
import scala.util.{Try, Using}

/** Independent atomic records for use counts of pools of equal-size experts, and for CPU
  * trials. Use counts belong to the weights. A CPU measurement also belongs to a device,
  * the JVM and the processor allocation.
  */
private[cuda] final class ExpertHistory(kept: FileStore, model: String, machine: String, observe: () => TrialConditions = () => TrialConditions()):
  private def layout(layers: Seq[DevExperts]): String = layers.map { s =>
    s"${s.id} ${s.used} ${s.gate} ${s.up} ${s.down} ${s.slotBytes}"
  }.mkString("\n")

  def useCounts(layers: Seq[DevExperts]): ExpertHistory.Counts =
    ExpertHistory.Counts(kept, FileStore.key("expert-heat-v1", model, layout(layers)), layers.map(_.count).sum, ExpertTier.period(layers))

  def rate(layers: Seq[DevExperts], required: Option[ExpertArithmetic] = None)(measure: => ExpertTrial.Rate): ExpertTrial.Rate =
    val key = FileStore.key("expert-cpu-v2", model, machine, layout(layers))
    val record = ExpertHistory.Record(kept, "expert-cpu", key, 24)
    val cached = record.read().flatMap { in =>
      val arithmetic = in.getInt()
      val workers = in.getInt()
      val bandwidth = in.getDouble()
      val start = in.getDouble()
      for
        kernel <- ExpertArithmetic.values.find(_.ordinal == arithmetic)
        if required.forall(_ == kernel)
        if workers > 0 && workers <= Runtime.getRuntime.availableProcessors()
        if bandwidth > 0 && bandwidth.isFinite && start >= 0 && start.isFinite
        if kernel == ExpertArithmetic.Float32 || ExpertTrial.canQuantize(layers.head.onHost)
      yield ExpertTrial.Rate(kernel, workers, bandwidth, start)
    }
    cached.getOrElse {
      val TrialConditions.Result(r, disturbed) = TrialConditions.assessed(observe)(measure)(_ => false)
      if disturbed.isEmpty then
        record.write(_.putInt(r.kernel.ordinal).putInt(r.workers).putDouble(r.bandwidth).putDouble(r.start): Unit)
        r
      else r.copy(workers = 1)
    }

private[cuda] object ExpertHistory:
  /** Checks the identity stored inside the file as well as the file name. It checks the complete
    * payload before accepting any of it, and limits the allocation to the current model's
    * dimensions.
    */
  private[cuda] final class Record(kept: FileStore, kind: String, key: String, bytes: Int):
    private val size = key.length + bytes
    def read(): Option[ByteBuffer] = kept.sizedBytes(kind, key, size + 32).flatMap { all =>
      val data = ByteBuffer.wrap(all)
      val header = new Array[Byte](key.length)
      data.get(header)
      val hash = MessageDigest.getInstance("SHA-256")
      hash.update(all, 0, size)
      Option.when(new String(header, US_ASCII) == key && Arrays.equals(all, size, all.length, hash.digest(), 0, 32))(data)
    }

    def write(fill: ByteBuffer => Unit): Unit =
      val data = ByteBuffer.allocate(size + 32).put(key.getBytes(US_ASCII))
      fill(data)
      val hash = MessageDigest.getInstance("SHA-256")
      hash.update(data.array(), 0, size)
      kept.keep(kind, key, data.put(hash.digest()).array())

  final case class Snapshot(scores: Array[Double], phase: Int)

  final class Counts(kept: FileStore, key: String, n: Int, period: Int):
    private val record = Record(kept, "expert-heat", key, 4 + Math.multiplyExact(n, 8))
    def read(): Option[Snapshot] = record.read().flatMap { in =>
      val phase = in.getInt()
      val scores = Array.fill(n)(in.getDouble())
      Option.when(phase >= 0 && phase < period && scores.forall(v => v.isFinite && v >= 0))(Snapshot(scores, phase))
    }

    def save(scores: Array[Double], phase: Int): Unit =
      require(scores.length == n)
      record.write { data =>
        data.putInt(phase)
        scores.foreach(v => data.putDouble(v): Unit)
      }

  def forFiles(kept: FileStore, files: Seq[GgufFile | Path], device: String, quota: => String = HostMemory.cpuQuota): Option[ExpertHistory] =
    // Older backend callers pass paths alone. Only an open mapping can vouch for the weights
    // that were registered; a caller that passes only paths measures on each load.
    val ids = files.collect { case file: GgufFile => file.mappedIdentity }.flatten
    Option.when(ids.nonEmpty && ids.size == files.size)(ExpertHistory(kept, FileStore.key(ids*), FileStore.key(device, processor(quota)), () => TrialConditions.host))

  private lazy val build = Using.resource(Source.fromResource("scallama/processor-build.txt"))(_.mkString.trim)
  private[cuda] def processor(quota: String, engine: String = build): String =
    def fields(file: String, names: Set[String]) = Try(Files.readString(Path.of(file)).linesIterator.filter { line =>
      names(line.takeWhile(_ != ':').trim)
    }.toVector.distinct.mkString("\n")).getOrElse("")
    FileStore.key(engine, sys.props("os.arch"), sys.props("java.vm.version"), Runtime.getRuntime.availableProcessors().toString,
      jdk.incubator.vector.FloatVector.SPECIES_PREFERRED.vectorBitSize().toString,
      fields("/proc/cpuinfo", Set("vendor_id", "model name", "cpu family", "model", "stepping", "flags", "CPU part", "Features")),
      fields("/proc/self/status", Set("Cpus_allowed_list", "Mems_allowed_list")), quota)
