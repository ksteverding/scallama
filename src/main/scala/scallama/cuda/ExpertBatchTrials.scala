package scallama.cuda

import scala.collection.mutable
import scallama.backend.{Measuring, Routes}
import scallama.gguf.GgmlType

/** A dense trial times one matrix against a batch. Here one grouped launch reads many matrices,
  * each against only the rows routed to that expert. Time the whole group, including the
  * permutation, activation and mix.
  */
private final class ExpertBatchTrials(driver: Driver, memory: DeviceMemory, trials: Trials, kept: Option[Remembered], throttled: Boolean, wide: Boolean = false,
    halves: DevExperts => Boolean = _ => false, fewSlots: GgmlType => Boolean = _ => true):
  import ExpertBatchTrials.*

  /** Whether the experts' formats have tiles for a few expert slots (`Kernels.fewGrouped`): Q8_0
    * with 8-bit inputs has only the 64-slot tile of `groupedK`.
    */
  private def few(set: DevExperts): Boolean = Seq(set.gate, set.up, set.down).forall(t => fewSlots(t.tpe))

  private val plans = mutable.LinkedHashMap.empty[Shape, Plan]

  def choice(set: DevExperts, average: Double): Option[Method] =
    plans.get(Shape.of(set)).map { plan =>
      val i = Loads.indexWhere(average <= _)
      if i < 0 then plan.choices.last else plan.choices(i)
    }

  def describe: Seq[String] = plans.iterator.flatMap { (shape, plan) =>
    val choices = Loads.zip(plan.choices).map((load, method) => s"at $load use ${method.label}")
    val summary = s"grouped ${shape.label}, mean rows per expert: ${choices.mkString(", ")}"
    summary +: Loads.zip(plan.trials).map { (load, trial) =>
      val costs = trial.map(t => f"${t.way.label}: ${t.seconds * 1e6}%.1f µs")
      s"        $load rows per expert: ${costs.mkString(", ")}"
    }
  }.toSeq

  /** The key of the saved plan for `set`, with `count` of its experts in the trial. */
  def keptAs(set: DevExperts, count: Int): String =
    s"expert batches 2 ${Shape.of(set).label} sample=$count throttled=$throttled" + (if wide then " i16" else "") + (if halves(set) then " f16" else "")

  /** @param upload brings experts to where they go and returns when they are there */
  def calibrate(sets: Seq[DevExperts], measuring: Measuring, blasFrom: Int => Boolean, upload: Seq[ExpertUploads.Item] => Unit)(run: (Sample, Method) => Unit): Unit =
    for set <- sets.distinctBy(Shape.of) do
      val shape = Shape.of(set)
      val count = sampleCount(set)
      val key = keptAs(set, count)
      val saved = kept.filterNot(_ => measuring == Measuring.Anew).flatMap(_(key)).flatMap(read(_, wide, halves(set), few(set)))
      val report = measuring == Measuring.ForReport
      val results =
        if saved.isDefined && !report then None
        else
          Trials.accepted(key)(CudaError.unlessShort(measure(set, count, blasFrom, upload, run)).flatten).flatten
      // A report still runs the stored plan. Fill a missing plan, or replace a stored one, only
      // when the caller explicitly requests tuning.
      val choices = saved.orElse(results.map { rows =>
        val best = rows.map(row => Trials.preferred(row).way)
        kept.foreach(_(key) = best.map(_.label).mkString(","))
        best
      })
      choices.foreach { methods =>
        plans(shape) = Plan(methods, if report then results.getOrElse(Vector.empty) else Vector.empty)
      }

  def sampleCount(set: DevExperts): Int =
    // Limits the memory for the sampled weights and the operands of the trial. Where fewer than
    // four experts fit, because the layer is large or the card nearly full, nothing is measured
    // and the default choices stay. The limit covers the largest test batch: its inputs, its
    // outputs, its gated activations and both the quantized and the FP16 operands.
    val perExpert = set.slotBytes + Loads.last * (24L * set.hidden + 32L * set.dim)
    val limit = (128L << 20).min(memory.free / 4)
    set.count.toLong.min(trials.stretch / set.slotBytes).min(limit / perExpert).toInt

  private def measure(set: DevExperts, count: Int, blasFrom: Int => Boolean, upload: Seq[ExpertUploads.Item] => Unit, run: (Sample, Method) => Unit): Option[Vector[Vector[Timing]]] =
    Option.when(count >= 4) {
      memory.trialScratch {
        driver.temporary { alloc =>
          val bytes = count * set.slotBytes
          val weights = alloc(bytes)
          val places = (0 until count).map(e => e -> (weights + e * set.slotBytes)).toMap
          upload(places.map((e, at) => ExpertUploads.Item(set, e, at)).toSeq)
          val away = trials.elsewhere(bytes, alloc)
          val used = set.used.min(count / 2)
          val rows = Math.ceilDiv(Loads.last * count, used)
          val x = trials.input(rows, set.dim, alloc)
          val out = alloc(rows.toLong * set.dim * 4)
          Loads.map { load =>
            val n = Math.ceilDiv(count * load, used)
            val sample = Sample(set, places, x, out, n, used, uneven = halves(set))
            if load == Loads.head then trials.warm(run(sample, Method.Group(if wide then Kernels.MaxTileRows else ExpertTiles.KInputs)))
            val ways = methods(load, blasFrom(n), wide, halves(set), few(set))
            trials.compare(ways, _ => trials.away(away))(method => run(sample, method))
          }
        }
      }
    }

private object ExpertBatchTrials:
  private type Timing = Trials.Timing[Method]
  private final case class Plan(choices: Vector[Method], trials: Vector[Vector[Timing]])

  private val Loads = Vector(8, 16, 32, 64, 128)

  enum Method:
    case Group(rows: Int)
    /** Tiles for float16 inputs, from narrow to wide. The rows of an expert use the first tile that holds them all. */
    case Half(tiles: Seq[Int])
    /** No tiles: what the host does then, which is cuBLAS for an expert of more than eight rows. */
    case Blas
    def label: String = this match
      case Group(n) => s"$n slots"
      case Half(tiles) => s"${tiles.mkString("+")} halves"
      case Blas     => "cuBLAS"

  /** @param few whether the formats have tiles for fewer than 64 expert slots: Q8_0 with 8-bit
    *            inputs has none. Its one tile is then compared, for every number of rows per expert,
    *            with the way without tiles: row kernels for up to eight rows, cuBLAS for more
    */
  private def methods(load: Int, blas: Boolean, wide: Boolean, halves: Boolean, few: Boolean): Vector[Method] =
    val groups = if wide then Vector(8, 16, 32) else if few then Vector(8, 16, 32, ExpertTiles.KInputs) else Vector(ExpertTiles.KInputs)
    val integer = if load <= 32 && few then groups.map(Method.Group(_))
      else groups.filter(_ >= 32).map(Method.Group(_)) ++ Option.when(blas)(Method.Blas)
    if halves then integer ++ KernelRows.HalfPlans.map(Method.Half(_)) else integer

  private final case class Shape(gate: GgmlType, up: GgmlType, down: GgmlType, dim: Int, hidden: Int, count: Int, used: Int, bias: Boolean):
    def label: String = s"$gate/$up/$down $dim x $hidden $used of $count bias=$bias"

  private object Shape:
    def of(s: DevExperts): Shape = Shape(s.gate.tpe, s.up.tpe, s.down.tpe, s.dim, s.hidden, s.count, s.used, s.bias.isDefined)

  def read(text: String, wide: Boolean = false, halves: Boolean = false, few: Boolean = true): Option[Vector[Method]] =
    val cells = text.split(",", -1)
    val plan = Loads.zip(cells).flatMap { (load, cell) => methods(load, blas = true, wide, halves, few).find(_.label == cell) }
    Option.when(cells.length == Loads.length && plan.length == Loads.length)(plan)

  /** Made-up expert choices for `n` rows with `used` experts each. The first expert gets the most
    * rows, and every other one e^(-8 / count) times the rows of the one before it. 1,024 rows
    * then use about 200 of 256 experts, as the rows of a Qwen4 prompt do. With few experts the
    * numbers fall more slowly, because the first expert would otherwise get the same row twice.
    */
  private[cuda] def falling(count: Int, n: Int, used: Int): Array[Int] =
    val fall   = Math.min(8.0, count.toDouble / used)
    val slots  = n * used
    val before = Array.tabulate(count + 1)(e => (slots * Math.expm1(-fall * e / count) / Math.expm1(-fall)).round.toInt)
    // Each expert's slots go across the rows in turn, one row after another.
    val ids = new Array[Int](slots)
    for e <- 0 until count; i <- before(e) until before(e + 1) do ids(i % n * used + i / n) = e
    ids

  /** @param uneven whether the experts have as different shares of the rows as in a prompt */
  final class Sample(val set: DevExperts, val places: Map[Int, DevPtr], val x: DevPtr, val out: DevPtr, val n: Int, val used: Int, uneven: Boolean = false):
    private val slots = n * used
    private val ids = if uneven then falling(places.size, n, used) else
      // Half the rows choose among only half the experts. Even at a multiple of the tile width,
      // there will be partially filled tiles.
      val split = n / 2 * used
      Array.tabulate(slots)(i => if i < split then i % (places.size / 2) else (i - split) % places.size)
    val picks = Routes(ids, Array.fill(slots)(1f / used))
    val active: Array[Int] = Array.tabulate(slots)(identity)
