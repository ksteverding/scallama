package scallama.cuda

import scallama.VectorModule
import scallama.backend.{HostMemory, TrialReading}
import scallama.cpu.{DenseLayout, DenseTimes, DenseTrial, ExpertTrial}
import scallama.gguf.GgufFile
import scallama.model.DensePair

/** The key includes the kernel build, the affinity, the cgroup quota and the identity of the
  * mapped checkpoint. An interrupted writer cannot replace a previous complete record.
  */
private[scallama] final class DenseHistory private[cuda] (kept: Kept, key: String, again: Boolean = false) extends DenseTrial.History:
  def routes(result: DenseTrial.Result, context: Int, slabs: Boolean, layers: Int, rows: Int): DenseRoutes =
    val policy = s"${result.layout}/${result.rate.workers}/${result.chunk}/$context/$slabs"
    DenseRoutes(kept, Kept.key("checked", key, policy), layers, rows, again)

  def pair(policy: String, read: () => TrialReading, inputs: TrialReading.Result[?])(measure: => DensePair.Times): DensePair.Times =
    val record = ExpertHistory.Record(kept, "dense-pair", Kept.key(key, policy), 16)
    Option.unless(again)(record.read()).flatten.map(in => DensePair.Times(in.getLong(), in.getLong()))
      .filter(t => t.batch > 0 && t.singles > 0).getOrElse {
        val result = TrialReading.assessed(() => read().withoutClocks)(measure)(_ => false).basedOn(inputs)
        if result.keep then record.write(out => out.putLong(result.value.batch).putLong(result.value.singles): Unit)
        else result.reason.foreach(why => Console.err.println(s"Dense two-request timing was not saved because $why."))
        result.value
      }

  private val entryBytes = 16 + 8 * DenseTrial.Batch
  private def record(choices: Seq[DenseLayout], count: Int) = ExpertHistory.Record(kept, "dense-cpu",
    Kept.key(key, choices.map(_.id).mkString(","), count.toString), 4 + count * entryBytes)

  private def readOne(in: java.nio.ByteBuffer, choices: Seq[DenseLayout]): Option[DenseTrial.Result] =
    val id = in.getInt()
    val workers = in.getInt()
    val chunk = in.getInt()
    val activation = in.getInt()
    val widths = (1 to DenseTrial.Batch).map(n => n -> in.getDouble()).toMap
    for
      layout <- choices.find(_.ordinal == id)
      if workers > 0 && workers <= Runtime.getRuntime.availableProcessors() && DenseTrial.acceptsChunk(chunk) && activation > 0
      if widths.values.forall(t => t.isFinite && t > 0)
    yield DenseTrial.Result(layout, ExpertTrial.Rate(layout.arithmetic, workers, 1 / widths(1)), chunk,
      DenseTimes(widths(1), widths(2), widths(DenseTrial.Batch), DenseTrial.Batch, Some(widths(DenseTrial.Burst)), widths), activation)

  def read(choices: Seq[DenseLayout], count: Int): Option[Seq[DenseTrial.Result]] =
    Option.unless(again)(record(choices, count).read()).flatten.flatMap { in =>
      val finished = in.getInt()
      Option.when(finished > 0 && finished <= count)(Vector.fill(finished)(readOne(in, choices)).flatten)
        .filter(_.map(_.layout).distinct.size == finished)
    }

  def save(choices: Seq[DenseLayout], results: Seq[DenseTrial.Result], capacity: Int): Unit = record(choices, capacity).write { out =>
    out.putInt(results.size)
    results.foreach { r =>
      out.putInt(r.layout.ordinal).putInt(r.rate.workers).putInt(r.chunk).putInt(r.activationFrom)
      (1 to DenseTrial.Batch).foreach(n => out.putDouble(r.times(n)): Unit)
    }
    // The checksum follows the fixed-capacity payload, including unused entries.
    out.position(out.position() + (capacity - results.size) * entryBytes): Unit
  }

private[scallama] object DenseHistory:
  def apply(file: GgufFile, placement: String, device: String, again: Boolean = false): Option[DenseHistory] =
    // The key names the processor's vector species, which is part of the module. Ask for it
    // before the key is made, not after the load has already read weights.
    VectorModule.demand(VectorModule.Place.ProcessorLayers, "this model")
    file.mappedIdentity.map { id =>
      new DenseHistory(Kept.byDefault, Kept.key("dense-layout-v4", id, placement, device, ExpertHistory.processor(HostMemory.cpuQuota)), again)
    }
