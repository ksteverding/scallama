package scallama.cpu

import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import java.nio.channels.FileChannel
import java.nio.channels.FileChannel.MapMode
import java.nio.file.{Files, Path, StandardOpenOption}
import java.util.function.IntConsumer
import scala.annotation.tailrec
import scala.util.{Random, Try, Using}
import scallama.backend.{Activation, Routes}
import scallama.backend.CpuBackend.ExpertSet
import scallama.gguf.{GgufFile, TensorInfo}
import scallama.model.{ModelConfig, ModelStore}
import scallama.sumOf

/** CPU-only benchmark. All trials use complete routing waves, including barriers.
  * The sum-of-longs workers stripe the very same experts and consume the tail bytes too.
  */
object CpuExpertBench:
  private case class Wave(set: ExpertSet, picks: Routes, prepared: Option[PreparedExperts] = None):
    val tensors = Array(set.gate, set.up, set.down)
    val stored = prepared.flatMap(_.packed).getOrElse(set)
    val readTensors = Array(stored.gate, stored.up, stored.down)
    val sizes = readTensors.map(_.data.byteSize() / set.count)
    val bytes = tensors.map(t => t.tpe.byteSize(t.elems) / set.count).sum * picks.experts.length

    def copyTo(region: MemorySegment, origin: Long): Wave =
      def copy(t: TensorInfo): TensorInfo =
        val stride = t.data.byteSize() / set.count
        val dst = region.asSlice(t.data.address() - origin, t.data.byteSize())
        picks.experts.foreach { e =>
          val offset = e * stride
          MemorySegment.copy(t.data, offset, dst, offset, stride)
        }
        t.copy(data = dst)
      Wave(set.copy(gate = copy(set.gate), up = copy(set.up), down = copy(set.down)), picks)

  private def schedule(file: GgufFile): Array[Wave] =
    val key = """blk\.(\d+)\.ffn_gate_exps\.weight""".r
    val layers = file.tensors.keysIterator.collect { case key(i) => i.toInt }.toVector.sorted
    require(layers.nonEmpty, "model has no routed expert layers")
    val rng = Random(0x235b)
    val config = ModelConfig.fromGguf(file)
    rng.shuffle(layers).map { i =>
      def tensor(kind: String) = file.tensor(s"blk.$i.ffn_${kind}_exps.weight")
      val bias = file.tensorOpt(s"blk.$i.ffn_gate_inp.bias").map { router =>
        def matrix(t: TensorInfo) = scallama.backend.CpuBackend.Matrix.mapped(t)
        scallama.backend.ExpertBias(matrix(router), matrix(file.tensor(s"blk.$i.ffn_gate_exps.bias")),
          matrix(file.tensor(s"blk.$i.ffn_up_exps.bias")), matrix(file.tensor(s"blk.$i.ffn_down_exps.bias")))
      }
      val set = ExpertSet(tensor("gate"), tensor("up"), tensor("down"), bias)
      val used = config.experts.get.used
      Wave(set, Routes(rng.shuffle((0 until set.count).toVector).take(used).toArray, Array.fill(used)(1f / used)))
    }.toArray

  // Keep the expert IDs and leave unselected pages untouched. The virtual slices have the
  // same distance between consecutive experts as a fully prepared layer on the target.
  private def recoded(waves: Array[Wave], arena: Arena, huge: Boolean, prepare: Boolean): Array[Wave] =
    def size(t: TensorInfo) = t.elems / 256 * ExpertPacking.stride(t.tpe)
    val eligible = waves.filter(_.tensors.forall(QuantizedInput.supported))
    val sorted = eligible.flatMap(_.tensors).sortBy(_.data.address())
    val offsets = sorted.scanLeft(0L)((a, t) => (a + size(t) + 63) & ~63L)
    val file = sys.env.get("SCALLAMA_BENCH_PACKED").map(Path.of(_)).filter(_ => !huge)
    if sorted.isEmpty then println("all layers use Float32 fallback")
    val region = if sorted.isEmpty then MemorySegment.NULL else file match
      case None => AnonymousWeights.map(offsets.last, arena, huge)
      case Some(path) =>
        val options = if prepare then Seq(StandardOpenOption.READ, StandardOpenOption.WRITE) else Seq(StandardOpenOption.READ)
        Using.resource(FileChannel.open(path, options*)) { ch =>
          require(ch.size() == (if prepare then 0L else offsets.last), "incorrect size for prepared benchmark file")
          ch.map(if prepare then MapMode.READ_WRITE else MapMode.READ_ONLY, 0L, offsets.last, arena)
        }
    val storage = sorted.zip(offsets).map((t, off) => t.name -> region.asSlice(off, size(t))).toMap
    val start = System.nanoTime()
    val result = waves.map { w =>
      def matrix(t: TensorInfo): TensorInfo =
        require(QuantizedInput.supported(t), s"cannot recode ${t.tpe}")
        val data = storage(t.name)
        val n = t.elems / (256L * w.set.count)
        val bytes = n * ExpertPacking.stride(t.tpe)
        if file.isEmpty || prepare then w.picks.experts.foreach(e => ExpertPacking.blocks(t, e * n, n, data.asSlice(e * bytes, bytes)))
        t.copy(data = data)
      if w.tensors.forall(QuantizedInput.supported) then
        val packed = ExpertSet(matrix(w.set.gate), matrix(w.set.up), matrix(w.set.down))
        w.copy(prepared = Some(new PreparedExperts(w.set, Some(packed))))
      else w
    }
    val seconds = (System.nanoTime() - start) / 1e9
    val bytes = eligible.iterator.map(w => w.tensors.map(size).sum / w.set.count * w.picks.experts.length).sum
    if file.isEmpty || prepare then println(f"recode selected bytes=$bytes full bytes=${sorted.map(size).sum} time=$seconds%.3f s")
    if file.isEmpty then println(AnonymousWeights.backing(region))
    result

  private class ReadWave(wave: Wave, threads: Int, sums: Array[Long]) extends IntConsumer:
    @tailrec private def longs(s: MemorySegment, at: Long, end: Long, sum: Long): Long =
      if at < end then longs(s, at + 8, end, sum + s.get(ValueLayout.JAVA_LONG_UNALIGNED, at))
      else sum

    def accept(worker: Int): Unit =
      @tailrec def slices(part: Int, sum: Long): Long =
        if part == wave.picks.experts.length * 3 then sum
        else
          val k = part % 3
          val size = wave.sizes(k)
          val base = wave.picks.experts(part / 3) * size
          val s = wave.readTensors(k).data
          val words = size / 8
          val start = base + words * worker / threads * 8
          val end = base + words * (worker + 1) / threads * 8
          val body = longs(s, start, end, sum)
          val total = if worker != threads - 1 || size % 8 == 0 then body
            else (0 until (size % 8).toInt).foldLeft(body)((v, j) => v + s.get(ValueLayout.JAVA_BYTE, end + j))
          slices(part + 1, total)
      sums(worker * 16) = slices(0, 0L)

  private case class Rate(ns: Double, bytes: Long, experts: Int, checksum: Double):
    def gbps: Double = bytes / ns
    def report(mode: String, threads: Int, label: String): Unit =
      println(f"$mode%-10s $threads%3d $label%-6s ${experts * 1e9 / ns}%10.2f ${gbps}%8.3f ${ns / experts}%12.0f $checksum%.7g")

  private def measure(waves: Array[Wave])(run: Int => Double): Rate =
    def sample(duration: Long): (Double, Double) =
      val start = System.nanoTime()
      @tailrec def repeat(round: Int, acc: Double): (Double, Double) =
        val sink = acc + sumOf(waves.length)(run(_))
        val elapsed = System.nanoTime() - start
        if elapsed < duration then repeat(round + 1, sink)
        else
          require(sink.isFinite, s"invalid checksum $sink")
          (elapsed.toDouble / round, sink / round)
      repeat(1, 0.0)
    sample(1500000000L): Unit // fault pages and warm the JIT before timing
    val (median, checksum) = Array.fill(3)(sample(250000000L)).sortBy(_._1).apply(1)
    Rate(median, waves.iterator.map(_.bytes).sum, waves.iterator.map(_.picks.experts.length).sum, checksum)

  private def bench(mode: String, waves: Array[Wave], threads: Seq[Int], act: Activation, arithmetic: BenchProduct): Unit =
    val first = waves.head
    val rng = Random(40)
    val x = Array.fill(first.set.dim)(rng.nextGaussian().toFloat)
    val out = new Array[Float](x.length)
    // The hot working set is exactly the first wave, even when it exceeds the LLC.
    val hot = Array(first)
    println(s"$mode arithmetic=$arithmetic cold bytes=${waves.iterator.map(_.bytes).sum}, hot bytes=${first.bytes}, ${waves.length} layers")
    val storedBytes = waves.iterator.map(w => w.sizes.sum * w.picks.experts.length).sum
    println(s"stored weight bytes per cold sweep=$storedBytes, repeated=${first.sizes.sum * first.picks.experts.length}")
    println("mapping threads case    experts/s     GB/s    ns/expert checksum")
    for n <- threads do
      if arithmetic == BenchProduct.Read || arithmetic == BenchProduct.PackedRead then Using.resource(ExpertTeam(n)) { reader =>
        val sums = new Array[Long](n * 16)
        val jobs = waves.map(w => ReadWave(w, n, sums))
        def read(i: Int): Double =
          reader.run(jobs(i))
          sums.sum.toDouble
        measure(waves)(read).report(mode, n, "cold")
        measure(hot)(_ => read(0)).report(mode, n, "hot")
      }
      else Using.resource(arithmetic.kernel(first.set, 1, first.picks.experts.length, n)) { kernel =>
        def compute(w: Wave): Double =
          java.util.Arrays.fill(out, 0f)
          w.prepared match
            case Some(prepared) => kernel.layer(prepared, x, 1, w.picks, act, out)
            case None => kernel.layer(w.set, x, 1, w.picks, act, out)
          out(0).toDouble
        measure(waves)(i => compute(waves(i))).report(mode, n, "cold")
        measure(hot)(_ => compute(first)).report(mode, n, "hot")
      }

  def main(arguments: Array[String]): Unit =
    // The script requests one mapping per fork to give both the same fresh JIT state.
    val (modes, args) = arguments.headOption match
      case Some("--file")      => (Set("file"), arguments.tail)
      case Some("--anonymous") => (Set("anonymous"), arguments.tail)
      case _                   => (Set("file", "anonymous"), arguments)
    val prepare = args.headOption.contains("--prepare")
    val (arithmetic, modelArgs) = args.headOption match
      case Some("--prepare") => (BenchProduct.Packed32, args.tail)
      case Some("--q8") => (BenchProduct.Q8, args.tail)
      case Some("--q8-32") => (BenchProduct.Q8Per32, args.tail)
      case Some("--packed") => (BenchProduct.Packed256, args.tail)
      case Some("--packed32") => (BenchProduct.Packed32, args.tail)
      case Some("--packed-read") => (BenchProduct.PackedRead, args.tail)
      case Some("--read") => (BenchProduct.Read, args.tail)
      case Some("--ggml") => (BenchProduct.library.get, args.tail)
      case Some("--float") => (BenchProduct.Float32, args.tail)
      case _ => (BenchProduct.Float32, args)
    require(modelArgs.nonEmpty, "cpu_experts.sh MODEL [THREADS...]")
    val threads = if modelArgs.length == 1 then Seq(1, 2, 4, 8, 12) else modelArgs.tail.map(_.toInt).toSeq
    require(threads.forall(_ > 0))
    val path = ModelStore.resolve(modelArgs.head).fold(msg => throw IllegalArgumentException(msg), identity)
    Using.resource(GgufFile.open(path)) { file =>
      val waves = schedule(file)
      val act = ModelConfig.fromGguf(file).architecture.activation
      val first = waves.head
      println(s"${modelArgs.head} JDK ${Runtime.version()} processors=${Runtime.getRuntime.availableProcessors()} preferred=${ExpertRows.floats} integer=${jdk.incubator.vector.ShortVector.SPECIES_256} / ${jdk.incubator.vector.IntVector.SPECIES_256}")
      val avx = Try(java.lang.management.ManagementFactory.getPlatformMXBean(classOf[com.sun.management.HotSpotDiagnosticMXBean])
        .getVMOption("UseAVX").getValue).toOption.getOrElse("unavailable")
      val affinity = Try(Files.readString(Path.of("/proc/self/status")).linesIterator.find(_.startsWith("Cpus_allowed_list:")))
        .toOption.flatten.getOrElse("CPU affinity unavailable")
      println(s"UseAVX=$avx $affinity")
      println(s"first layer ${first.set.gate}, ${first.set.up}, ${first.set.down}, activation=$act")
      for (name, index) <- Seq("gate", "up", "down").zipWithIndex do
        val counts = waves.groupMapReduce(_.tensors(index).tpe)(_ => 1)(_ + _).toSeq.sortBy(_._1.id)
        println(s"$name layer formats: ${counts.map((kind, count) => s"$count $kind").mkString(", ")}")
      if !Set(BenchProduct.Float32, BenchProduct.Read, BenchProduct.PackedRead).contains(arithmetic) then
        val eligible = waves.count(w => ExpertTrial.canQuantize(w.set) && (!Set(BenchProduct.Packed256, BenchProduct.Packed32)(arithmetic) || !ExpertTrial.mx(w.set)))
        println(s"packed layers=$eligible/${waves.length}, Float32 fallback=${waves.length - eligible}")
      val repack = arithmetic == BenchProduct.Packed256 || arithmetic == BenchProduct.Packed32 || arithmetic == BenchProduct.PackedRead
      if repack && (!modes("anonymous") || AnonymousWeights.supported) then Using.resource(Arena.ofShared()) { arena =>
        val copied = recoded(waves, arena, modes == Set("anonymous"), prepare)
        if !prepare then bench("recoded", copied, threads, act, arithmetic)
      }
      if !repack && modes("file") then bench("file", waves, threads, act, arithmetic)
      if !repack && modes("anonymous") && AnonymousWeights.supported then Using.resource(Arena.ofShared()) { arena =>
        // Preserve gaps, tensor alignment and random access order. Only touch the
        // sampled experts, so comparing a 142 GB file does not require a second 142 GB.
        val tensors = waves.iterator.flatMap(_.tensors).map(_.data).toVector
        val origin = tensors.map(_.address()).min & ~0x1fffffL
        val end = tensors.map(s => s.address() + s.byteSize()).max
        val region = AnonymousWeights.map(end - origin, arena)
        val copied = waves.map(_.copyTo(region, origin))
        println(AnonymousWeights.backing(region))
        bench("anonymous", copied, threads, act, arithmetic)
      }
      else if modes("anonymous") && !AnonymousWeights.supported then println("anonymous comparison requires a Linux x86-64 or AArch64 mmap ABI")
    }
