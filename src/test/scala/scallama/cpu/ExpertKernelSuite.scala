package scallama.cpu

import scallama.assertWaited
import java.lang.classfile.{ClassFile, ClassTransform}
import java.lang.classfile.instruction.InvokeInstruction
import java.lang.constant.{ClassDesc, MethodTypeDesc}
import java.lang.constant.ConstantDescs.CD_void
import java.lang.foreign.{Arena, FunctionDescriptor, Linker, SymbolLookup}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_BYTE, JAVA_FLOAT, JAVA_LONG}
import java.lang.reflect.InvocationTargetException
import java.nio.file.Path
import scala.concurrent.duration.Duration
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scallama.{ExpertFixture, Fixtures}
import scallama.backend.{Activation, CpuBackend, Routes, Routing}
import scallama.backend.CpuBackend.ExpertSet
import scallama.gguf.{Dequant, GgmlType, GgufFile, TensorInfo}
import scallama.model.{ModelStore, SlidingWindowFixture}

class ExpertKernelSuite extends munit.FunSuite:
  // Replaying all 48 real layers takes about a minute alone and several beside other suites.
  override val munitTimeout = Duration(10, "min")

  // A private copy lets a test instrument the kernel without modifying the class the other tests use.
  private def kernelProbe(transform: ClassTransform): ClassLoader =
    val kernel = classOf[ExpertKernel].getName
    new ClassLoader(classOf[ExpertKernelSuite].getClassLoader):
      override protected def loadClass(name: String, resolve: Boolean): Class[?] = synchronized {
        if name != kernel && !name.startsWith(kernel + "$") then super.loadClass(name, resolve)
        else
          val existing = findLoadedClass(name)
          val loaded = if existing != null then existing else
            val bytes = Using.resource(getResourceAsStream(name.replace('.', '/') + ".class"))(_.readAllBytes())
            val code = if name != kernel then bytes else
              val format = ClassFile.of()
              format.transformClass(format.parse(bytes), transform)
            defineClass(name, code, 0, code.length)
          if resolve then resolveClass(loaded)
          loaded
      }

  private def compare(set: ExpertSet, router: TensorInfo, act: Activation): Unit =
    val used = 2
    val distinct = Array.tabulate(2)(i => Fixtures.randomVector(set.dim, 31 + i, 0.2f))
    Using.resource(CpuBackend()) { cpu =>
      val weight = cpu.weight(router)
      for (threads, simd) <- Seq((1, true), (4, true), (2, false)) do
        Using.resource(ExpertKernel(set, 4, used, threads, simd)) { kernel =>
          for n <- Seq(1, 4, 1) do
            val x = Array.tabulate(n * set.dim)(i => distinct(i / set.dim % 2)(i % set.dim))
            val expected = cpu.alloc(x.length)
            cpu.expertFfn(x, n, weight, set, used, act, expected)
            val scores = cpu.alloc(n * set.count)
            cpu.matmul(x, n)(weight -> scores)
            val picks = Routing.select(scores, n, set.count, used)
            val out = new Array[Float](x.length)
            kernel.layer(set, x, n, picks, act, out)
            val error = Fixtures.relativeError(out, expected)
            assert(error < 1e-5, clues(error, set, threads, n, simd))
            if n == 1 then
              val sum = new Array[Float](set.dim)
              picks.experts.indices.foreach(i => kernel.add(set, picks.experts(i), picks.weights(i), x, act, sum))
              assert(Fixtures.relativeError(sum, expected) < 1e-5)
            // In-place residual addition has to finish reading x before changing it.
            val residual = x.clone()
            kernel.layer(set, residual, n, picks, act, residual)
            assert(Fixtures.relativeError(residual, x.zip(expected).map(_ + _)) < 1e-5)
        }
    }

  test("the suite runs in a test JVM of its own (build.sbt, Test / testGrouping)") {
    assertEquals(sys.props.get("scallama.test.group"), Some(getClass.getName))
  }

  test("a dispatch with several worker failures keeps the later ones as suppressed exceptions") {
    val team = ExpertTeam(2)
    try
      val failure = intercept[RuntimeException] {
        team.run { i =>
          if i == 0 then throw new IllegalStateException("first worker")
          else throw new IllegalArgumentException("second worker")
        }
      }
      assertEquals(failure.getMessage, "first worker")
      assertEquals(failure.getSuppressed.map(_.getMessage).toList, List("second worker"))
    finally team.close()
  }

  test("the same failure instance from two workers does not mask a later one") {
    val team = ExpertTeam(3)
    try
      val shared = new IllegalStateException("shared worker")
      val failure = intercept[IllegalStateException] {
        team.run { i =>
          if i == 0 || i == 1 then throw shared
          else throw new IllegalArgumentException("third worker")
        }
      }
      assert(failure eq shared)
      assertEquals(failure.getSuppressed.map(_.getMessage).toList, List("third worker"))
    finally team.close()
  }

  test("idle expert workers wait for dispatch and closing an interrupted owner joins every expert worker and restores interruption") {
    val team = ExpertTeam(2)
    val workers = new Array[Thread](2)
    team.run(i => workers(i) = Thread.currentThread())
    assert(workers.forall(_.getState == Thread.State.WAITING))
    Thread.currentThread().interrupt()
    try
      team.close()
      assert(Thread.currentThread().isInterrupted)
      assert(workers.forall(!_.isAlive))
    finally Thread.interrupted(): Unit
  }

  test("dispatch and close complete after an idle expert worker is interrupted") {
    val team = ExpertTeam(1)
    var worker: Thread = null
    team.run(_ => worker = Thread.currentThread())
    worker.setUncaughtExceptionHandler((_, _) => ())
    worker.interrupt()
    val _ = worker.join(java.time.Duration.ofMillis(250))

    var completed = false
    var rejected = false
    // Bound the check even if dispatch holds the team lock forever.
    val dispatch = Thread.ofPlatform().daemon(true).start(() =>
      try team.run(_ => completed = true)
      catch
        case _: InterruptedException | _: IllegalStateException | _: IllegalArgumentException => rejected = true
      finally team.close()
    )
    assertWaited(dispatch.join(java.time.Duration.ofSeconds(5)), "expert dispatch or close stalled after the idle interrupt")
    assert(completed || rejected)
  }

  test("failure to allocate the single-route scratch leaves no expert workers") {
    val transform = ClassTransform.transformingMethodBodies(_.methodName().equalsString("<init>"),
      (code, element) =>
        element match
          case call: InvokeInstruction if call.owner().asInternalName() == "scallama/backend/Routes$" &&
              call.name().equalsString("apply") =>
            val error = ClassDesc.of(classOf[OutOfMemoryError].getName)
            val _ = code.new_(error).dup().invokespecial(error, "<init>", MethodTypeDesc.of(CD_void)).athrow()
          case _ => ()
        val _ = code.`with`(element)
    )
    val kernel = kernelProbe(transform).loadClass(classOf[ExpertKernel].getName)
    val constructor = kernel.getConstructor(classOf[ExpertSet], Integer.TYPE, Integer.TYPE, Integer.TYPE,
      java.lang.Boolean.TYPE, classOf[ExpertArithmetic])
    val tensor = ExpertFixture.quantized("expert", IArray(1, 1, 1), GgmlType.F32, 1)
    val group = new ThreadGroup("expert-constructor-fixture")
    var failure = Option.empty[Throwable]
    val owner = Thread.ofPlatform().group(group).daemon(true).start(() =>
      try constructor.newInstance(ExpertSet(tensor, tensor, tensor), Int.box(1), Int.box(1), Int.box(1),
        Boolean.box(true), ExpertArithmetic.Float32).asInstanceOf[AutoCloseable].close()
      catch case wrapped: InvocationTargetException => failure = Some(wrapped.getCause)
    )
    assertWaited(owner.join(java.time.Duration.ofSeconds(5)))
    val survivors = Thread.getAllStackTraces().keySet().asScala.filter(_.getThreadGroup == group).toList
    try
      assert(failure.exists(_.isInstanceOf[OutOfMemoryError]), clues(failure))
      assertEquals(survivors.map(_.getName), List.empty[String])
    finally
      survivors.foreach { worker =>
        worker.setUncaughtExceptionHandler((_, _) => ())
        worker.interrupt()
        val _ = worker.join(java.time.Duration.ofSeconds(1))
      }
  }

  test("a float expert gives the same result alone and with a shared route after warm-up") {
    assume(Set(4, 8, 16)(ExpertRows.lanes), "requires vector expert rows")
    Using.resource(Arena.ofShared()) { arena =>
      val width = 32
      def matrix(name: String, columns: Seq[Int]): TensorInfo =
        val t = ExpertFixture.quantized(name, IArray(1, width, width), GgmlType.Q8_0, 1, arena)
        t.data.fill(0)
        // Only the first output row is nonzero.
        t.data.set(ExpertPacking.i16, 0, java.lang.Float.floatToFloat16(1f))
        columns.foreach(i => t.data.set(JAVA_BYTE, 2L + i, 1.toByte))
        t
      val set = ExpertSet(matrix("gate", 0 until 4), matrix("up", Seq(3)), matrix("down", Seq(0)))
      val input = new Array[Float](width)
      input(0) = Math.scalb(1f, 24)
      input(1) = 1f
      input(2) = -input(0)
      input(3) = 1f
      val pair = input ++ input
      val routes = Routes(Array(0, 0), Array(1f, 1f))
      Using.resource(ExpertKernel(set, 2, 1, 1)) { kernel =>
        val cold = new Array[Float](width)
        kernel.add(set, 0, 1f, input, Activation.Linear, cold)
        val warm = new Array[Float](width)
        for _ <- 0 until 2048 do kernel.add(set, 0, 1f, input, Activation.Linear, warm)
        val single = new Array[Float](width)
        val shared = new Array[Float](pair.length)
        kernel.add(set, 0, 1f, input, Activation.Linear, single)
        kernel.layer(set, pair, 2, routes, Activation.Linear, shared)
        assertEquals(single(0), shared(0))
        assertEquals(single(0), cold(0))
      }
    }
  }

  for tpe <- GgmlType.values do
    test(s"$tpe routed products match the CPU reference, including grouped rows") {
      Using.resource(Arena.ofShared()) { arena =>
        val count = 5
        val dim = if tpe.blockElems == 1 then 37 else 2 * tpe.blockElems
        val hidden = if tpe.blockElems == 1 then 19 else tpe.blockElems
        def matrix(name: String, rows: Int, cols: Int, seed: Int, kind: GgmlType = tpe) =
          ExpertFixture.quantized(name, IArray(count, rows, cols), kind, seed, arena)
        val down = if tpe == GgmlType.Q4_K then GgmlType.Q6_K else tpe
        val set = ExpertSet(matrix("gate", hidden, dim, 17), matrix("up", hidden, dim, 18), matrix("down", dim, hidden, 19, down))
        compare(set, Fixtures.f32Tensor("router", count, dim, Fixtures.randomVector(count * dim, 4)), Activation.Silu)
      }
    }

  test("the routed layer of the mapped sliding-window fixture with GELU") {
    SlidingWindowFixture.modelFile(27, routedFirst = true) { file =>
      def tensor(name: String) = file.tensor(s"blk.0.ffn_$name.weight")
      compare(ExpertSet(tensor("gate_exps"), tensor("up_exps"), tensor("down_exps")), tensor("gate_inp"), Activation.Gelu)
    }
  }

  test("real Q4_K_M experts and their learned router when qwen3:30b is installed") {
    val path = ModelStore.resolve("qwen3:30b").toOption
    assume(path.nonEmpty)
    Using.resource(GgufFile.open(path.get)) { file =>
      def tensor(name: String) = file.tensor(s"blk.0.ffn_$name.weight")
      compare(ExpertSet(tensor("gate_exps"), tensor("up_exps"), tensor("down_exps")), tensor("gate_inp"), Activation.Silu)
    }
  }

  test("integer dot uses the signed Q8_K block scale, each sub-block scale and every lane") {
    Using.resource(Arena.ofShared()) { arena =>
      val cols = 768
      val input = Fixtures.randomVector(cols + 7, 41)
      // A tied extremum and half-integer codes in a block with exactly representable scale.
      input(7) = 127f
      input(8) = -127f
      input(9) = 1.5f
      input(10) = 2.5f
      val implementations = Seq[QuantizedInput](Q8VectorRow(cols)) ++
        sys.env.get("SCALLAMA_GGML_CPU").filter(_.nonEmpty).map(p => GgmlExpertRows.inputs(Path.of(p), cols, 1)(cols))
      for pass <- 0 to 1 do
        if pass == 1 then java.util.Arrays.fill(input, 7 + 256, 7 + 512, 0f)
        val reference = input.slice(7, 7 + cols).grouped(256).flatMap { block =>
          val largest = block.maxBy(v => Math.abs(v))
          if largest == 0 then block else
            val inv = -127f / largest
            block.map(v => Math.rint((v * inv).toDouble).toFloat * (1f / inv))
        }.toArray
        for impl <- implementations do
          impl.pack(input, 7)
          for kind <- Seq(GgmlType.Q4_K, GgmlType.Q6_K) do
            val matrix = ExpertFixture.quantized("rows", IArray(1, 19, cols), kind, 83, arena)
            val weights = Dequant.all(matrix)
            val want = Array.tabulate(19)(r => CpuBackend.dot(weights, r * cols, reference, 0, cols))
            val actual = Array.tabulate(19)(r => impl.dot(matrix, r, 0))
            assert(Fixtures.relativeError(actual, want) < 1e-5, clues(kind, impl, actual.toSeq, want.toSeq))
    }
  }

  test("Q8_K packed bytes match the installed ggml quantizer") {
    val path = sys.env.get("SCALLAMA_GGML_CPU").filter(_.nonEmpty).map(Path.of(_).toRealPath())
    assume(path.nonEmpty)
    Using.resource(Arena.ofConfined()) { arena =>
      // Check the backend ISA and ABI before calling its converter.
      val inputs = GgmlExpertRows.inputs(path.get, 768, 1)
      intercept[IllegalArgumentException](inputs(767))
      intercept[IllegalArgumentException](inputs(1024))
      intercept[IllegalArgumentException](GgmlExpertRows.inputs(path.get, 768, 1, mx = true)(255))
      val lookup = SymbolLookup.libraryLookup(path.get, arena)
      val quantize = Linker.nativeLinker().downcallHandle(lookup.find("quantize_row_q8_K").orElseThrow(),
        FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, JAVA_LONG))
      val x = Fixtures.randomVector(768, 22, 0.2f)
      x(0) = 127f
      x(1) = -127f
      x(2) = 1.5f
      x(3) = -2.5f
      java.util.Arrays.fill(x, 256, 512, 0f)
      val src = arena.allocateFrom(JAVA_FLOAT, x*)
      val expected = arena.allocate(3 * 292, 64)
      val actual = arena.allocate(expected.byteSize(), 64)
      quantize.invokeExact(src, expected, x.length.toLong): Unit
      GgmlExpertRows.pack(actual, x, 0, x.length)
      assertEquals(actual.mismatch(expected), -1L)
    }
  }

  test("Q8 products agree across shared slots, whole experts, stripes and aliased outputs") {
    Using.resource(Arena.ofShared()) { arena =>
      val width = 256
      def matrix(kind: GgmlType, seed: Int) = ExpertFixture.quantized("expert", IArray(3, width, width), kind, seed, arena)
      val set = ExpertSet(matrix(GgmlType.Q4_K, 31), matrix(GgmlType.Q6_K, 32), matrix(GgmlType.Q4_K, 33))
      val row = Fixtures.randomVector(width, 14, 0.1f)
      val x = row ++ row.map(-_)
      val picks = Routes(Array(0, 1, 1, 2), Array(0.25f, 0.75f, 0.4f, 0.6f))
      val exact = x.clone()
      Using.resource(ExpertKernel(set, 2, 2, 2))(_.layer(set, x, 2, picks, Activation.Gelu, exact))
      for product <- ExpertAccuracy.methods do Using.resource(product.kernel(set, 2, 2, 2)) { kernel =>
        val grouped = x.clone()
        kernel.layer(set, grouped, 2, picks, Activation.Gelu, grouped)
        assert(Fixtures.relativeError(grouped, exact) < 0.05)
        for r <- 0 to 1 do
          val single = x.slice(r * width, (r + 1) * width)
          val one = Routes(picks.experts.slice(2 * r, 2 * r + 2), picks.weights.slice(2 * r, 2 * r + 2))
          kernel.layer(set, single, 1, one, Activation.Gelu, single)
          assertEquals(single.toSeq, grouped.slice(r * width, (r + 1) * width).toSeq)
          val source = x.slice(r * width, (r + 1) * width)
          val added = source.clone()
          for (e, share) <- one.experts.zip(one.weights) do kernel.add(set, e, share, source, Activation.Gelu, added)
          assertEquals(added.toSeq, single.toSeq)
        val other = set.copy(down = matrix(GgmlType.Q8_0, 34))
        val expected = new Array[Float](x.length)
        val actual = new Array[Float](x.length)
        Using.resource(ExpertKernel(other, 2, 2, 2))(_.layer(other, x, 2, picks, Activation.Gelu, expected))
        kernel.layer(other, x, 2, picks, Activation.Gelu, actual)
        assert(Fixtures.relativeError(actual, expected) < 1e-5)
      }
    }
  }

  for (prompt, count, maxPeak) <- Seq(("A small copper pot", 192, 0.125), ("Why is ice slippery?", 240, 0.24)) do
    test(s"Q8 output on reference activations of the installed Qwen3 prompt '$prompt'") {
      val path = ModelStore.resolve("qwen3:30b").toOption
      assume(path.nonEmpty)
      Using.resource(GgufFile.open(path.get)) { file =>
        val samples = scala.collection.mutable.ArrayBuffer.empty[(BenchProduct, Double)]
        ExpertAccuracy.replay(file, 48, ExpertAccuracy.comparisons, prompt) { (l, r, product, peak, rms) =>
          assert(peak.isFinite && rms.isFinite, clues(l, r, product, peak, rms))
          val (laterPeak, maxL2) = product match
            case BenchProduct.Float32 => (1e-5, 1e-5)
            case BenchProduct.Q8Per32 | BenchProduct.Packed32 => (0.017, if count == 192 then 0.085 else 0.047)
            case _ => (0.04, if count == 192 then 0.135 else 0.22)
          assert((r == 0 || peak < laterPeak) && rms < maxL2, clues(l, r, product, peak, rms))
          samples += product -> peak
        }
        for (product, rows) <- samples.groupMap(_._1)(_._2) do
          val ordered = rows.sorted
          assertEquals(ordered.length, count)
          val median = ordered(count / 2)
          val p95 = ordered(count * 95 / 100)
          if product == BenchProduct.Float32 then assert(ordered.last < 1e-5, clues(product, ordered.last))
          else if product == BenchProduct.Q8Per32 || product == BenchProduct.Packed32 then
            val limit = if count == 192 then 0.036 else 0.032
            assert(median < 0.007 && p95 < 0.017 && ordered.last < limit, clues(product, median, p95, ordered.last))
          else assert(median < 0.02 && p95 < 0.05 && ordered.last < maxPeak, clues(product, median, p95, ordered.last))
      }
    }
