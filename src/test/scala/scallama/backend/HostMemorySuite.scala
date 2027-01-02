package scallama.backend

import scallama.assertWaited
import java.nio.file.{Files, Path}
import scallama.Fixtures
import scala.util.Using

class HostMemorySuite extends munit.FunSuite:
  private def smallHeap(scenario: String, options: String*): Unit =
    val builder = Fixtures.testJvm("scallama.backend.HostMemorySuite", scenario)
    builder.command().add(1, "-XX:+UseSerialGC")
    builder.command().add(1, "-XX:-DisableExplicitGC")
    // Insert after testJvm's heap setting so the smaller limit takes precedence.
    builder.command().add(builder.command().indexOf("-cp"), "-Xmx32m")
    options.foreach(option => builder.command().add(builder.command().indexOf("-cp"), option))
    val child = builder.start()
    try
      assertWaited(child.waitFor(60, java.util.concurrent.TimeUnit.SECONDS), s"$scenario timed out")
      assertEquals(child.exitValue(), 0, String(child.getInputStream.readAllBytes()))
    finally if child.isAlive then child.destroyForcibly(): Unit

  test("a device that shares the host's memory counts what the host has available, less what it keeps, as free") {
    val gb = 1L << 30
    val reported = MemoryUse(free = 57 * gb, total = 121 * gb)
    assertEquals(reported.sharingHost(Some(117 * gb), 12 * gb), MemoryUse(105 * gb, 121 * gb))
    assertEquals(reported.sharingHost(Some(10 * gb), 12 * gb), MemoryUse(0L, 121 * gb))
    assertEquals(reported.sharingHost(Some(200 * gb), 12 * gb), MemoryUse(121 * gb, 121 * gb))
    assertEquals(reported.sharingHost(None, 12 * gb), reported)
  }

  test("G20-005 routed experts continue on a small heap") { smallHeap("experts") }

  test("decoded experts of a backend that was dropped without a close do not stay in the heap") { smallHeap("dropped", "-Xmn2m") }

  test("G20-011 KV growth takes the first layout that fits") { smallHeap("growth") }

  test("KV growth passes over a layout the heap refuses, and throws the heap's error only when none is made") {
    Using.resource(CpuBackend()) { cpu =>
      def layout(rows: Int) = KvLayout.dense(rows, Seq(1))
      val cache = cpu.kvCache(layout(1))
      cpu.kvStore(cache, 0, Span(0, 1, 0), Array(3f), Array(7f))
      def allocate(wanted: KvLayout) =
        if wanted.positions > 4 then throw OutOfMemoryError("refused by the heap") else cpu.kvCache(wanted)
      val grown = CpuPlainKv.grow(cache, Seq(layout(8), layout(4)), 1, allocate, cpu.kvCacheBytes)
      assertEquals(grown.layout.map(_.positions), Some(4))
      assertEquals((grown.cache.k(0)(0), grown.cache.v(0)(0)), (3f, 7f))
      // munit's intercept lets an OutOfMemoryError through as fatal.
      val refused =
        try
          CpuPlainKv.grow(grown.cache, Seq(layout(16), layout(8)), 1, allocate, cpu.kvCacheBytes)
          None
        catch case short: OutOfMemoryError => Some(short.getMessage)
      assertEquals(refused, Some("refused by the heap"))
      assertEquals((grown.cache.k(0)(0), grown.cache.v(0)(0)), (3f, 7f))
    }
  }

  test("G20-013 retaining a closed session releases its CPU planes") { smallHeap("close") }

  test("G20-020 a KV cut that runs out of scratch leaves its planes intact") { smallHeap("cut", "-Xmn2m") }

  test("G20-022 an invalid weight slice is rejected before allocation") { smallHeap("slice") }

  private val folder = FunFixture[Path](_ => Files.createTempDirectory("scallama-memory"),
    dir => Using.resource(Files.walk(dir))(_.sorted(java.util.Comparator.reverseOrder()).forEach(Files.delete(_))))

  private def write(path: Path, value: String): Unit =
    Files.createDirectories(path.getParent)
    Files.writeString(path, value): Unit

  private def machine(dir: Path, group: String, kind: String, root: String = "/"): (HostMemory, Path) =
    val proc = dir.resolve("proc")
    val mount = dir.resolve("memory groups")
    write(proc.resolve("meminfo"), "MemTotal: 100 kB\nMemAvailable: 60 kB\n")
    write(proc.resolve("self/cgroup"), group)
    val at = mount.toString.replace(" ", "\\040")
    write(proc.resolve("self/mountinfo"), s"1 0 0:1 $root $at rw - $kind\n")
    (HostMemory(proc), mount)

  folder.test("v2 takes the smaller host and ancestor limits, using each ancestor's current usage") { dir =>
    val (host, mount) = machine(dir, "0::/tenant/job/worker", "cgroup2 cgroup rw", root = "/tenant")
    write(mount.resolve("memory.max"), "90000")
    write(mount.resolve("memory.current"), "88000")
    write(mount.resolve("job/memory.max"), "32000")
    write(mount.resolve("job/memory.current"), "15000")
    write(mount.resolve("job/worker/memory.max"), "max")
    assertEquals(host.total, Some(32000L))
    assertEquals(host.available, Some(2000L))
    write(mount.resolve("memory.current"), "91000")
    assertEquals(host.available, Some(0L))
    write(mount.resolve("memory.max"), "max")
    assertEquals(host.available, Some(17000L))
    write(mount.resolve("job/memory.max"), "200000")
    assertEquals(host.total, Some(102400L))
    assertEquals(host.available, Some(61440L))
  }

  folder.test("v1 resolves the memory controller and charges a limited parent for its other children") { dir =>
    val (host, mount) = machine(dir, "2:cpu:/elsewhere\n3:memory,other:/jobs/server", "cgroup memory rw,memory,other")
    write(mount.resolve("jobs/memory.limit_in_bytes"), "50000")
    write(mount.resolve("jobs/memory.usage_in_bytes"), "47000")
    write(mount.resolve("jobs/server/memory.limit_in_bytes"), "9223372036854771712")
    write(mount.resolve("jobs/server/memory.usage_in_bytes"), "1000")
    assertEquals(host.total, Some(50000L))
    assertEquals(host.available, Some(3000L))
  }

  folder.test("a container can see its cgroup as the mount root and an unlimited group leaves the host figures") { dir =>
    val (host, mount) = machine(dir, "0::/", "cgroup2 cgroup rw", root = "/docker/container")
    write(mount.resolve("memory.max"), "4096")
    write(mount.resolve("memory.current"), "1024")
    assertEquals(host.available, Some(3072L))
    write(mount.resolve("memory.max"), "max")
    assertEquals(host.available, Some(61440L))
    assertEquals(host.total, Some(102400L))
  }

  // A rented RTX 4090, 7 December 2026: right after the models were downloaded, the container's
  // usage was nearly all file cache, and every parking test was refused a 32 MB pinned block.
  folder.test("a container's file cache that the kernel can drop counts as available, as in MemAvailable") { dir =>
    val (host, mount) = machine(dir, "0::/", "cgroup2 cgroup rw", root = "/docker/container")
    write(mount.resolve("memory.max"), "50000")
    write(mount.resolve("memory.current"), "49000")
    write(mount.resolve("memory.stat"), "anon 9000\nfile 40000\nactive_file 10000\ninactive_file 30000\n")
    assertEquals(host.available, Some(31000L))
    assertEquals(host.besidesCache, Some(41000L), "with the pages that were read more than once")
    write(mount.resolve("memory.stat"), "inactive_file 90000\n")
    assertEquals(host.available, Some(50000L), "never more than the limit")
    Files.delete(mount.resolve("memory.stat"))
    assertEquals(host.available, Some(1000L), "without memory.stat, the usage alone")
    val (old, v1) = machine(dir.resolve("v1"), "4:memory:/jobs\n", "cgroup memory rw,memory")
    write(v1.resolve("jobs/memory.limit_in_bytes"), "50000")
    write(v1.resolve("jobs/memory.usage_in_bytes"), "49000")
    write(v1.resolve("jobs/memory.stat"), "cache 40000\ninactive_file 1000\ntotal_inactive_file 30000\ntotal_active_file 5000\n")
    assertEquals((old.available, old.besidesCache), (Some(31000L), Some(36000L)))
  }

  folder.test("fractional CPU quotas include limited ancestors and v1 quota periods") { dir =>
    val (unified, mount) = machine(dir, "0::/jobs/server", "cgroup2 cgroup rw")
    write(mount.resolve("cpu.max"), "max 100000")
    write(mount.resolve("jobs/cpu.max"), "20000 100000")
    assertEquals(unified.cpuQuota, "20000 100000")
    write(mount.resolve("jobs/cpu.max"), "100000 100000")
    assertEquals(unified.cpuQuota, "100000 100000")
    val (legacy, cpu) = machine(dir, "8:cpu,cpuacct:/jobs/server", "cgroup cpu rw,cpu,cpuacct")
    write(cpu.resolve("jobs/cpu.cfs_quota_us"), "20000")
    write(cpu.resolve("jobs/cpu.cfs_period_us"), "100000")
    assertEquals(legacy.cpuQuota, "20000 100000")
  }

  test("host KV growth retries a tight heap while preserving its RAM and heap reserve") {
    var used = 900L
    val heap = HeapMemory(() => 1000 - used, () => used = 500, () => 0L).snapshot(1000)
    assert(!HostMemory.fitsKv(450, Some(498L), heap))
    assert(HostMemory.fitsKv(90, None, heap))
    assertEquals(used, 900L)
    assert(HostMemory.fitsKv(450, Some(500L), heap))
    assert(!HostMemory.fitsKv(451, None, heap))
  }

  test("short snapshots share one collection per second and each step reads current usage") {
    var now = 0L
    var used = 900L
    var collections = 0
    var readings = 0
    val reader = HeapMemory(() => { readings += 1; 1000 - used }, () => collections += 1, () => now)
    def fits(bytes: Long) = HostMemory.fitsKv(bytes, None, reader.snapshot(1000))
    assert(!fits(200))
    now = 999999999L
    (1 to 20).foreach(_ => assert(!fits(200)))
    assertEquals(collections, 1)
    assertEquals(readings, 22) // one per step plus the fresh reading after the first collection
    used = 500
    assert(fits(450))
    now += 1
    assert(!fits(451))
    assertEquals(collections, 2)
  }

object HostMemorySuite:
  def main(args: Array[String]): Unit = args.toList match
    case "experts" :: Nil => visitExperts()
    case "dropped" :: Nil => dropBackend()
    case "growth" :: Nil  => growCache()
    case "close" :: Nil   => closeSession()
    case "cut" :: Nil     => cutCache()
    case "slice" :: Nil   => sliceWeight()
    case _ => throw IllegalArgumentException(args.mkString(" "))

  private def visitExperts(): Unit = Using.resource(CpuBackend())(visit)

  /** Sixty-four synthetic F32 experts of 768 KiB each are visited in turn, then the first again. */
  private def visit(cpu: CpuBackend): Unit =
    import java.lang.foreign.{Arena, ValueLayout}
    import scallama.gguf.{GgmlType, TensorInfo}
    Using.resource(Arena.ofShared()) { arena =>
      val (count, width) = (64, 256)
      // Off-heap weights, like a GGUF mapping. Each expert passes just its own component.
      val data = arena.allocate(4L * count * width * width, 64)
      for e <- 0 until count do data.setAtIndex(ValueLayout.JAVA_FLOAT, (e.toLong * width + e) * width + e, 1f)
      val tensor = TensorInfo("experts", IArray(count, width, width), GgmlType.F32, data)
      val set = cpu.experts(tensor, tensor, tensor, 1)
      val routes = Array.tabulate(count * width)(i => if i / width == i % width then 1f else 0f)
      val router = cpu.weight(Fixtures.f32Tensor("router", count, width, routes))
      val out = cpu.alloc(width)
      for e <- (0 until count) :+ 0 do
        val input = cpu.alloc(width)
        input(e) = 1f
        cpu.expertFfn(input, 1, router, set, 1, Activation.Linear, out)
        require(out.sameElements(input), s"wrong result for expert $e")
    }

  /** A backend that nobody closes and nobody holds leaves its decoded experts to the collector:
    * a quarter of this heap of them, kept, would leave no room for an array of 23 MiB in 32.
    */
  private def dropBackend(): Unit =
    visit(CpuBackend())
    require(new Array[Byte](23 << 20).length == 23 << 20)

  private def growCache(): Unit = Using.resource(CpuBackend()) { cpu =>
    def layout(rows: Int) = KvLayout.dense(rows, Seq(1))
    val cache = cpu.kvCache(layout(1))
    cpu.kvStore(cache, 0, Span(0, 1, 0), Array(3f), Array(7f))
    val large = layout(16 << 20) // one plane alone needs 64 MiB
    val grown = cpu.grownKv(cache, Seq(large, layout(4), layout(2)), 1)
    require(grown.layout.map(_.positions).contains(4))
    val unchanged = cpu.grownKv(grown.cache, Seq(large), 1)
    require(unchanged.layout.isEmpty && unchanged.cache.layout.positions == 4)
    require(unchanged.cache.k(0)(0) == 3f && unchanged.cache.v(0)(0) == 7f)
  }

  private def cutCache(): Unit = Using.resource(CpuBackend()) { cpu =>
    // Four live 6.5 MiB planes fit the heap. A fifth of the same size cannot fit.
    val ringRows = 13 << 17
    val used = ringRows + 2
    val layout = KvLayout.windowed(used, Vector(1, 1), Vector(Int.MaxValue, ringRows))(_ => 1)
    val cache = cpu.kvCache(layout)
    cache.k(0)(2) = 3f
    cache.v(0)(2) = 7f
    cache.k(1)(1) = 11f
    cache.v(1)(1) = 13f
    val cut = try
      cpu.cutKv(cache, keep = 1, drop = 1, used = used)
      true
    catch case _: OutOfMemoryError => false

    def hasMark(plane: Array[Float], row: Int, mark: Float): Boolean =
      plane.indices.forall(i => plane(i) == (if i == row then mark else 0f))
    val denseRow = if cut then 1 else 2
    val ringRow = if cut then 0 else 1
    require(hasMark(cache.k(0), denseRow, 3f) && hasMark(cache.v(0), denseRow, 7f),
      s"cut returned $cut, full-context keys at rows 1 and 2 are ${cache.k(0)(1)} and ${cache.k(0)(2)}")
    require(hasMark(cache.k(1), ringRow, 11f) && hasMark(cache.v(1), ringRow, 13f), s"cut returned $cut, wrapped planes disagree")
  }

  private def sliceWeight(): Unit =
    import scallama.MadeUpGguf
    val matrix = MadeUpGguf.Tensor("matrix", Seq(3, 3), f32 = Seq(9f, 8f, 7f, 1.0001f, 2f, 3f, 4f, 5f, 6f))
    Using.resource(CpuBackend()) { cpu =>
      MadeUpGguf.withFile(Nil, Seq(matrix)) { file =>
        val weights = WeightLoader[cpu.type](cpu, file)
        val tensor = file.tensor("matrix")
        val valid = weights.half(tensor, firstRow = 1, rows = 2, transposed = true)
        require(valid.rows == 3 && valid.cols == 2 && valid.data.toList == List(1f, 4f, 2f, 5f, 3f, 6f))
        val rejected = try
          val _ = weights.half(tensor, firstRow = 1, rows = 16 << 20)
          false
        catch case _: IllegalArgumentException => true
        require(rejected, "accepted a slice extending beyond the tensor")
      }
    }

  private def closeSession(): Unit =
    import java.lang.ref.{Reference, WeakReference}
    import scallama.model.{Input, RecurrentModelFile, Transformer}
    class Observed extends CpuBackend():
      var planes = List.empty[(String, WeakReference[Array[Float]])]
      def watch(kind: String, arrays: IArray[Array[Float]]): Unit =
        arrays.iterator.filter(_.nonEmpty).foreach(a => planes ::= (kind -> new WeakReference(a)))
      override def kvCache(layout: KvLayout): KvCache =
        val cache = super.kvCache(layout)
        watch("keys", cache.k)
        watch("values", cache.v)
        cache
      override def memory(layers: Int, size: MemorySize): Memory =
        val state = super.memory(layers, size)
        watch("matrix", state.maps)
        watch("history", state.inputs)
        state
    Using.resource(new Observed) { cpu =>
      RecurrentModelFile.file(delta = true) { file =>
        val session = Transformer(cpu, file, maxBatch = 2).newSession(8)
        val _ = session.eval(Input.tokens(Array(1)))
        require(cpu.planes.map(_._1).toSet == Set("keys", "values", "matrix", "history"))
        session.close()
        System.gc()
        val retained = cpu.planes.collect { case (kind, ref) if !ref.refersTo(null) => kind }
        Reference.reachabilityFence(session)
        require(retained.isEmpty, s"closed session retains: ${retained.distinct.mkString(", ")}")
      }
    }
