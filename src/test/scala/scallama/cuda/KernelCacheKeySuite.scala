package scallama.cuda

import java.nio.file.Path
import scallama.backend.KvPages

class KernelCacheKeySuite extends munit.FunSuite:
  test("startup installs each distinct reader on the calling thread") {
    import KernelCache.{Input, Prepared}
    val driver = Thread.currentThread()
    val linear = Input("attention.cu")
    val paged = Input(linear.file, DenseEntries.PagedRows)
    val installed = scala.collection.mutable.ArrayBuffer.empty[String]
    val modules = KernelCache.start(Seq(linear, paged, linear), scallama.backend.Preparing.Silent) { input =>
      assert(Thread.currentThread() ne driver)
      Prepared(input.file, input.defines.getOrElse("PAGED_ROWS", "linear"), None, () => fail("no driver"))
    } { prepared =>
      assert(Thread.currentThread() eq driver)
      installed += prepared.name
      prepared.name
    }
    assertEquals(modules, Map(linear -> "linear", paged -> "1"))
    assertEquals(installed.sorted.toList, List("1", "linear"))
  }

  private val timed = Seq("kernels.cu", "tensor.cu", "rows_stacked.cu", "attention.cu", "attention_q8.cu", "kv_q8.cu", "experts.cu")
  private val trialTarget = CompileTarget(8, 6)

  test("reuse decoder measurements across edits outside the timed kernels") {
    import KernelCache.Input
    def key(changed: String, wide: Boolean = false) =
      val files = timed ++ Seq("recurrent.cu", "streams.cu", "encoder.cu")
      val inputs = files.map(f => Input(f, Option.when(wide && f == "kernels.cu")("WIDE_INPUT" -> "1").toMap))
      KernelCache.trialSources(inputs.map(_ -> true).toMap, trialTarget, "13.1", None)(name => if name == changed then name + " edited" else name)
    val ordinary = key("")
    for file <- timed do assertNotEquals(key(file), ordinary, file)
    assertNotEquals(key("", wide = true), ordinary)
    for file <- List("recurrent.cu", "streams.cu", "encoder.cu") do
      assertEquals(key(file), ordinary, file)
    // Check the compiler options independently of keptName, including the target and code form.
    val parts = timed.sorted.flatMap(f => Seq(f, Kept.key(Seq(f, "(8,6)", "13.1", "device code") ++ Nvrtc.Options*)))
    assertEquals(ordinary, Kept.key(parts*))
    val old = Kept.key(timed.take(5) ++ Nvrtc.Options*)
    assertNotEquals(ordinary, old)
  }

  test("the timing key follows the module builds, even for lazy kernels and multiple expert formats") {
    import KernelCache.Input
    def key(inputs: Seq[Input], lazyQ8: Boolean = false, device: Boolean = true, target: CompileTarget = trialTarget, headers: Option[Path] = None) =
      KernelCache.trialSources(inputs.map(_ -> device).toMap, target, "13.1", headers, Option.when(lazyQ8)(device))(identity)
    val base = Seq(Input("kernels.cu"), Input("attention.cu"))
    val readers = Seq(Input("kv_q8.cu"), Input("attention_q8.cu"))
    assertEquals(key(base, lazyQ8 = true), key(base ++ readers))
    assertNotEquals(key(base), key(base ++ readers))
    assertEquals(key(base), key(base :+ Input("attention.cu", DenseEntries.PagedRows)))
    assertNotEquals(key(base), key(base, device = false))
    val fallback = Map(base.head -> true, base.last -> false)
    assertNotEquals(key(base), KernelCache.trialSources(fallback, trialTarget, "13.1", None)(identity))
    assertNotEquals(key(base), key(base, target = CompileTarget(9, 0)))
    assertNotEquals(key(base), key(base, headers = Some(Path.of("include"))))
    def expert(format: String) = Input("experts.cu", Map("EXPERT_WEIGHTS" -> format))
    val mixed = base ++ Seq(expert("Q4K"), expert("Q5K"))
    assertEquals(key(mixed), key(mixed.reverse))
    assertNotEquals(key(mixed), key(base :+ expert("Q4K")))
    assertNotEquals(key(base :+ expert("Q5K")), key(base :+ expert("Q4K")))
    for group <- KernelRows.Added.values do
      val extra = Map(group.define -> "1")
      assertEquals(key(base), key(base.updated(0, Input("kernels.cu", extra))))
      assertNotEquals(key(mixed), key(mixed.updated(2, Input("experts.cu", extra ++ mixed(2).defines))))
  }

  test("the extra Q4_0 expert entry leaves other tensor products unchanged") {
    import KernelCache.Input
    def key(flags: Map[String, String]) = KernelCache.trialSources(Map(Input("tensor.cu", flags) -> true), trialTarget, "13.1", None)(identity)
    assertEquals(key(Map("Q4_0_EXPERTS" -> "1")), key(Map.empty))
  }

  test("measurement keys include the complete expanded CUDA and paged Q8 sources") {
    for file <- timed do
      val source = KernelCache.sourceOf(file)
      assert(source.nonEmpty, file)
      def key(text: String) = KernelCache.trialSources(Map(KernelCache.Input(file) -> true), trialTarget, "13.1", None)(_ => text)
      assertNotEquals(key(source), key("/* new heading */\n" + source), file)
    def paged(suffix: String) = KernelCache.pagedQ8Sources(None)(f => if f == "kv_q8.cu" then f + suffix else f)
    assertNotEquals(paged(""), paged(" // gather"))
    assertNotEquals(paged(""), paged(" changed"))
  }

  test("the kernels of the formats that only some models have leave the others as they are") {
    // So measurements are kept for both builds under one key (`trialSources`).
    val directive = """(?m)^\h*#\h*(if|ifdef|ifndef|elif|else|endif)\b(.*)$""".r
    for file <- List("kernels.cu", "tensor.cu") do
      val found = directive.findAllMatchIn(KernelCache.sourceOf(file)).map(m => (m.group(1), m.group(2).trim)).toVector
      val extra = Option.when(file == "tensor.cu")("Q4_0_EXPERTS")
      for define <- KernelRows.Added.values.map(_.define) ++ extra do
        val places = found.indices.filter(i => found(i)._2.contains(define))
        assert(places.nonEmpty, s"$file, $define")
        for i <- places do assertEquals((found(i), found(i + 1)._1), (("ifdef", define), "endif"), s"$file, directive $i")
  }

  test("each compiler input changes the kernel cache key") {
    val includes = Some(Path.of("/toolkits/cuda-13.1/include"))
    val flags = Seq("A" -> "1", "B" -> "2")
    val defines = flags.toMap
    def kept(source: String = "source", target: CompileTarget = CompileTarget(8, 6), version: String = "13.1",
             device: Boolean = true, macros: Map[String, String] = defines, headers: Option[Path] = includes): String =
      KernelCache.keptName(source, target, version, device, macros, headers)

    val original = kept()
    val changed = Seq(
      "source" -> kept(source = "changed source"),
      "target" -> kept(target = CompileTarget(8, 9)),
      "NVRTC version" -> kept(version = "13.0"),
      "device code" -> kept(device = false),
      "header directory" -> kept(headers = Some(Path.of("/toolkits/cuda-13.0/include"))),
      "no header directory" -> kept(headers = None),
    )
    for (input, key) <- changed do assertNotEquals(key, original, input)
    for (name, value) <- defines do
      assertNotEquals(kept(macros = defines.updated(name, value + "0")), original, s"changed define $name")
      assertNotEquals(kept(macros = defines - name), original, s"removed define $name")
    assertEquals(kept(macros = flags.reverse.toMap), original)
  }

  test("the Q8 KV kernel source includes both resource headers inline") {
    val source = KernelCache.sourceOf("kv_q8.cu")
    assert(!source.contains("#include \""), "resolved source contains a local include")
    assert(source.contains("float kv_q8_scale("), "missing kv_q8_online.cuh")
    assert(source.contains("void pack_kv_q8("), "missing kv_q8_pack.cuh")
  }

  test("CUDA kernel constants and once shapes agree with Scala") {
    def define(source: String, name: String): Int =
      val declaration = raw"""(?m)^\h*#define\h+$name\h+(\d+)\h*$$""".r
      declaration.findFirstMatchIn(source).map(_.group(1).toInt).getOrElse(fail(s"missing integer define $name"))

    val once = KernelCache.sourceOf("attention_paged.cu")
    assertEquals(define(once, "ONCE_WARPS"), Kernels.OnceWarps, "ONCE_WARPS")
    val pageRows = """(?m)^\h*constexpr\h+unsigned\h+KV_PAGE_ROWS\h*=\h*(\d+)\h*;""".r
      .findFirstMatchIn(once).map(_.group(1).toInt).getOrElse(fail("missing KV_PAGE_ROWS"))
    assertEquals(pageRows, KvPages.BlockSize, "KV_PAGE_ROWS")

    val joined = once.replaceAll("""\\\R""", "")
    val shapeList = """(?m)^\h*#define\h+ONCE_SHAPES\(F\)\h*(.*)$""".r
      .findFirstMatchIn(joined).map(_.group(1)).getOrElse(fail("missing ONCE_SHAPES"))
    val shape = """F\(\h*(\d+)\h*,\h*(\d+)\h*\)""".r
    assertEquals(shape.replaceAllIn(shapeList, "").trim, "", "unrecognized ONCE_SHAPES entry")
    val shapes = shape.findAllMatchIn(shapeList).map(m => Kernels.OnceShape(m.group(1).toInt, m.group(2).toInt)).toVector
    assertEquals(shapes.toSet, Kernels.OnceShapes, "ONCE_SHAPES")
    assertEquals(shapes.size, Kernels.OnceShapes.size, "ONCE_SHAPES has duplicate entries")

    val chunk = define(KernelCache.sourceOf("attention.cu"), "CHUNK")
    // FusedChunk is private. With two slices available, the second fits at 2 * FusedChunk.
    assertEquals(Attention.fusedSlices(wide = false, blocks = 1, reach = 2 * chunk - 1, multiprocessors = 1), 1, "below two CHUNKs")
    assertEquals(Attention.fusedSlices(wide = false, blocks = 1, reach = 2 * chunk, multiprocessors = 1), 2, "at two CHUNKs")

    assertEquals(define(KernelCache.sourceOf("kernels.cu"), "NMAX"), Kernels.MaxRowsPerPass, "NMAX")
    assertEquals(define(KernelCache.sourceOf("recurrent.cu"), "LANES"), Kernels.DeltaLanes, "LANES")
    assertEquals(Kernels.PoolDefines("POOL_QUERIES").toInt, CudaKvOut.PoolQueries, "POOL_QUERIES")
    val q8Prepared = """__shared__\s+float\s+prepared\[(\d+)\]""".r
      .findAllMatchIn(KernelCache.sourceOf("kv_q8.cu")).map(_.group(1).toInt).toVector
    assertEquals(q8Prepared, Vector.fill(3)(Kernels.Q8FusedMostWidth), "kv_q8.cu prepared buffer width")
    assert(Kernels.q8FusedHead(Kernels.Warp) && Kernels.q8FusedHead(Kernels.Q8FusedMostWidth))
    assert(!Kernels.q8FusedHead(0) && !Kernels.q8FusedHead(48) && !Kernels.q8FusedHead(Kernels.Q8FusedMostWidth + Kernels.Warp))
  }
