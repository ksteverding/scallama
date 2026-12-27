package scallama.cpu

import java.lang.foreign.Arena
import java.nio.channels.FileChannel
import java.nio.file.{Files, StandardOpenOption}
import scala.util.Using
import scallama.{ExpertFixture, Fixtures}
import scallama.gguf.GgmlType
import scallama.backend.{Activation, CpuBackend}

class DenseProductsSuite extends munit.FunSuite:
  test("parallel activation preserves the scalar result at uneven worker boundaries") {
    def activated(x: Double, act: Activation): Double = act match
      case Activation.Linear => x
      case Activation.Relu => x.max(0.0)
      case Activation.Silu => x / (1 + Math.exp(-x))
      case Activation.Gelu => x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x))) / 2
      case Activation.GeluErf =>
        // Integrate the normal density from zero to x independently of the engine's erf approximation.
        val step = x / 4096
        val sum = (0 until 4096).iterator.map { i =>
          val z = (i + 0.5) * step
          Math.exp(-z * z / 2)
        }.sum
        x * (0.5 + step * sum / Math.sqrt(2 * Math.PI))
      case Activation.GptOss =>
        val bounded = x.min(7.0)
        bounded / (1 + Math.exp(-1.702 * bounded))
      case Activation.Situ(beta, _) => beta * Math.tanh(x / beta) / (1 + Math.exp(-x))

    def linear(x: Float, act: Activation): Float = act match
      case Activation.GptOss => x.max(-7f).min(7f) + 1f
      case Activation.Situ(_, limit) => (limit * Math.tanh(x.toDouble / limit)).toFloat
      case _ => x

    val gates = Array(9f, 0.5f, 1f, 3f, 2f, 8f, -9f, -2f)
    val team = DenseProducts(32, 3, ExpertArithmetic.Float32)
    try
      for n <- Seq(7, 25601); act <- Activation.values :+ Activation.Situ(2f, 3f) do
        val scalar = Array.tabulate(n)(i => gates(i % gates.length))
        val actual = scalar.clone()
        val up = Array.tabulate(n)(i => ((17 * i + 6) % 43 - 21) / 2f)
        val values = gates.map(g => activated(g, act).toFloat)
        val expected = Array.tabulate(n)(i => values(i % values.length) * linear(up(i), act))
        team.gated(scalar, up, n, act, parallel = false)
        team.gated(actual, up, n, act, parallel = true)
        assert(java.util.Arrays.equals(actual, scalar), clues(n, act))
        val error = Fixtures.relativeError(actual, expected)
        assert(error < 1e-6, clues(n, act, error))
    finally team.close()
  }
  test("a packed row is read once for the entire batch") {
    val visits = scala.collection.mutable.ArrayBuffer.empty[(Int, Int)]
    DenseProducts.shared(3, 7, 11)(r => visits += r -> -1: Unit)((r, i) => visits += r -> i: Unit)
    assertEquals(visits.toVector, (for r <- 3 until 7; i <- -1 until 11 yield r -> i).toVector)
  }

  for tpe <- GgmlType.values do
    test(s"$tpe singleton and shared products agree with the reference, including odd output counts") {
      Using.resource(Arena.ofShared()) { scope =>
        val cols = if tpe.blockElems == 1 then 35 else tpe.blockElems * 2
        val outputs = 67
        val t = ExpertFixture.quantized("w", IArray(outputs, cols), tpe, 13, scope)
        val ref = CpuBackend()
        val weight = ref.weight(t)
        for arithmetic <- Seq(ExpertArithmetic.Float32, ExpertArithmetic.Q8) do
          Using.resource(DenseProducts(cols, 3, arithmetic)) { products =>
            for n <- Seq(1, 2, 3, 7, 8, 9, 1) do
              val x = Fixtures.randomVector(n * cols, n + 1)
              val actual = Array.fill(n * outputs + 1)(Float.NaN)
              val expected = ref.alloc(n * outputs)
              ref.matmul(x, n)(weight -> expected)
              products(t, x, n, actual)
              val approximate = n == 1 && arithmetic == ExpertArithmetic.Q8 && cols % 256 == 0 && QuantizedInput.supported(t)
              assert(Fixtures.relativeError(actual.init, expected) < (if approximate then 0.02 else 2e-5))
              assert(actual.last.isNaN)
          }
      }
    }

  test("closing releases the activation buffers cached for prepared singletons") {
    Using.resource(Arena.ofShared()) { scope =>
      val cols = 8192
      val t = ExpertFixture.quantized("w", IArray(8, cols), GgmlType.Q4_K, 41, scope)
      val copies = DenseWeights.prepare(Seq(t), scope, 2)
      val products = DenseProducts(cols, 2, ExpertArithmetic.Q8, layout = DenseProducts.Layout(8, copies))
      try
        products(t, Fixtures.randomVector(cols, 5), 1, new Array[Float](t.rows))
        assert(products.cachedActivationBuffers > 0)
      finally products.close()
      assertEquals(products.cachedActivationBuffers, 0)
    }
  }

  test("the load trial times real mapped formats at singleton and verification widths") {
    Using.resource(Arena.ofShared()) { scope =>
      val samples = Vector.tabulate(3)(i => Vector(GgmlType.Q4_K, GgmlType.Q6_K).map { t =>
        ExpertFixture.quantized("projection", IArray(64, 256), t, 31 + i, scope)
      })
      for exact <- Seq(true, false) do
        val result = DenseTrial.measure(samples, exact)
        assert(result.rate.workers > 0 && result.rate.workers <= Runtime.getRuntime.availableProcessors())
        if exact then assertEquals(result.rate.kernel, ExpertArithmetic.Float32)
        assert(Seq(1, 2, DenseTrial.Batch).forall(n => result.times(n).isFinite && result.times(n) > 0))
    }
  }

  test("the loader keeps prepared Q4_K and Q6_K rows live until the team closes") {
    val path = Files.createTempFile("dense-products", ".bin")
    try
      val cols = 256
      val x = Fixtures.randomVector(cols, 17)
      val reference = Q8VectorRow(cols)
      reference.pack(x, 0)
      val (loaded, cases) = Using.resource(Arena.ofShared()) { source =>
        val tensors = Using.resource(FileChannel.open(path, StandardOpenOption.READ, StandardOpenOption.WRITE)) { file =>
          Vector(GgmlType.Q4_K, GgmlType.Q6_K).map { tpe =>
            val t = ExpertFixture.quantized(tpe.toString, IArray(8, cols), tpe, 13, source)
            val mapped = file.map(FileChannel.MapMode.READ_WRITE, file.size(), t.data.byteSize(), source)
            mapped.copyFrom(t.data)
            t.copy(data = mapped)
          }
        }
        val expected = tensors.map(t => t -> Array.tabulate(t.rows)(r => reference.dot(t, r, 0)))
        val history = new DenseTrial.History:
          def read(eligible: Seq[DenseLayout], capacity: Int) =
            assertEquals(eligible, Seq(DenseLayout.Prepared))
            Some(Seq(DenseTrial.Result(DenseLayout.Prepared, ExpertTrial.Rate(ExpertArithmetic.Q8, 1, 1.0),
              8, DenseTimes(1, 2, 8, 32), Int.MaxValue)))
          def save(eligible: Seq[DenseLayout], results: Seq[DenseTrial.Result], capacity: Int): Unit = fail("repeated the trial")
        val loaded = DenseTrial.load(Vector(tensors), false, None, DenseLayout.Room(Some(1L << 30), 0),
          forced = Some(DenseLayout.Prepared), history = Some(history))
        loaded -> expected
      }
      val scope = Using.resource(loaded.products) { team =>
        assertEquals(loaded.result.layout, DenseLayout.Prepared)
        // Only the team's private layout exposes the scope that owns the prepared rows.
        val field = classOf[DenseProducts].getDeclaredFields.find(_.getType == classOf[DenseProducts.Layout])
          .getOrElse(fail("could not inspect the loaded team's layout"))
        field.setAccessible(true)
        val layout = field.get(team).asInstanceOf[DenseProducts.Layout]
        val owner = layout.arena.getOrElse(fail("prepared team has no arena")).scope()
        assert(owner.isAlive)
        for (tensor, expected) <- cases do
          assertEquals(layout.weights(tensor).data.scope(), owner)
          val actual = Array.fill(tensor.rows)(Float.NaN)
          team(tensor, x, 1, actual)
          assert(Fixtures.relativeError(actual, expected) < 1e-5, clues(tensor.tpe))
        owner
      }
      assert(!scope.isAlive)
    finally Files.delete(path)
  }

  test("a hopeless width stops at the deadline plus at most the in-flight worker claim") {
    import DenseWidthTrial.*
    val clock = new java.util.concurrent.atomic.AtomicLong()
    def trial(stripe: Long, budget: Double) =
      bounded((0 until 3).iterator, budget, clock.get) { (_, running) =>
        (0 until 20).iterator.takeWhile(_ => running()).foreach(_ => clock.addAndGet(stripe))
      }
    val baseline = trial(2, Double.PositiveInfinity).get
    for stripe <- Seq(60L, 61L) do
      clock.set(0)
      val limit = Multiple * baseline
      assertEquals(trial(stripe, limit), None)
      assertEquals(clock.get(), Math.ceil(limit / stripe).toLong * stripe)
      assert(clock.get() < limit + stripe)
    Using.resource(Arena.ofShared()) { scope =>
      val t = ExpertFixture.quantized("w", IArray(64, 256), GgmlType.Q4_K, 53, scope)
      val out = Array.fill(8 * t.rows)(Float.NaN)
      Using.resource(DenseProducts(256, 1, ExpertArithmetic.Float32, layout = DenseProducts.Layout(chunk = 8))) { team =>
        clock.set(0)
        val sampled = bounded(Iterator.single(t), 30, clock.get) { (matrix, running) =>
          team.multiply(matrix, new Array[Float](8 * 256), 8, out, () => { clock.addAndGet(10); running() })
        }
        assertEquals(sampled, None)
        assertEquals(clock.get(), 30L)
        assertEquals(out.count(_.isFinite), 2 * 8 * 8)
      }
    }
    assert(!DenseLayout.tryWidths(232.6, 147.8, 5726 / 10.7))
    assert(DenseLayout.tryWidths(392.2, 382.9, 19501 / 7.4))
  }

  test("integer bursts unpack each K block once and match independent Q8 dots at every width") {
    Using.resource(Arena.ofShared()) { scope =>
      val cols = 768
      val outputs = 35
      val x = Fixtures.randomVector(cols * 8, 17)
      java.util.Arrays.fill(x, cols, 2 * cols, 0f)
      for tpe <- Seq(GgmlType.Q4_K, GgmlType.Q6_K) do
        val w = ExpertFixture.quantized("matrix", IArray(outputs, cols), tpe, 53, scope)
        for repeat <- Seq(false, true) do
          Using.resource(DenseProducts(cols, 2, ExpertArithmetic.Float32, repeat, Set.empty, (2 to 8).toSet)) { team =>
            for n <- Seq(8, 2, 7, 3, 6, 4, 5) do
              val out = Array.fill(n * outputs + 1)(Float.NaN)
              team(w, x, n, out)
              if repeat then
                Using.resource(DenseProducts(cols, 1, ExpertArithmetic.Float32, repeatable = true)) { reference =>
                  val expected = new Array[Float](n * outputs)
                  reference(w, x, n, expected)
                  assertEquals(out.init.toVector, expected.toVector)
                }
              else
                val reference = Q8VectorRow(cols)
                for i <- 0 until n do
                  reference.pack(x, i * cols)
                  for r <- 0 until outputs do assertEquals(out(i * outputs + r), reference.dot(w, r, 0))
              assert(out.last.isNaN)
          }
    }
  }

  test("every fused width agrees row by row with independent singletons on mixed stored formats") {
    Using.resource(Arena.ofShared()) { scope =>
      val cols = 1024
      val outputs = 69
      val ts = Seq(GgmlType.Q4_K, GgmlType.Q6_K, GgmlType.Q8_0).map(t =>
        ExpertFixture.quantized("projection", IArray(outputs, cols), t, 27, scope))
      val copies = DenseWeights.prepare(ts, scope, 3)
      assertEquals(copies.values.map(_.data.byteSize()).sum, DenseWeights.bytes(ts))
      val x = Fixtures.randomVector(8 * cols, 65)
      java.util.Arrays.fill(x, 3 * cols, 4 * cols, 0f)
      for arithmetic <- Seq(ExpertArithmetic.Float32, ExpertArithmetic.Q8); integer <- Seq(false, true) do
        val widths = (2 to 8).toSet
        Using.resource(DenseProducts(cols, 3, arithmetic, fused = if integer then Set.empty else widths,
          integers = if integer then widths else Set.empty, layout = DenseProducts.Layout(8, copies))) { team =>
          for t <- ts; n <- Seq(8, 2, 6, 4, 7, 3, 5) do
            val actual = Array.fill(outputs * n + 1)(Float.NaN)
            team(t, x, n, actual)
            for i <- 0 until n do
              val single = new Array[Float](outputs)
              team(t, x.slice(i * cols, (i + 1) * cols), 1, single)
              val sameArithmetic = t.tpe == GgmlType.Q8_0 || integer == (arithmetic == ExpertArithmetic.Q8)
              val tol = if sameArithmetic then 2e-5 else 0.02
              val error = Fixtures.relativeError(actual.slice(i * outputs, (i + 1) * outputs), single)
              assert(error <= tol, clues(t.tpe, n, i, arithmetic, integer, error))
            assert(actual.last.isNaN)
        }
    }
  }

  test("four prepared Q4_K products retain the full signed lane sum") {
    Using.resource(Arena.ofShared()) { scope =>
      // d = 1, dmin = 0, scales = 63, levels = 15. Each lane reaches
      // 16 * 15 * 127 in magnitude before it is widened and scaled.
      val t = ExpertFixture.quantized("projection", IArray(1, 256), GgmlType.Q4_K, 1, scope)
      val block = t.data.asByteBuffer().order(java.nio.ByteOrder.LITTLE_ENDIAN)
      val _ = t.data.fill((-1).toByte)
      val _ = block.putShort(0, 0x3c00.toShort).putShort(2, 0.toShort)
      val layout = DenseProducts.Layout(8, DenseWeights.prepare(Seq(t), scope, 1), Set(4))
      val x = Seq(127f, -127f, 0f, 127f).flatMap(v => Array.fill(256)(v)).toArray
      val expected = 256 * 127f * 15 * 63
      val out = new Array[Float](4)
      Using.resource(DenseProducts(256, 1, ExpertArithmetic.Q8, layout = layout))(_(t, x, 4, out))
      assertEquals(out.toSeq, Seq(expected, -expected, 0f, expected))
    }
  }

  // HotSpot's first compiler has a limit of its own, and a method it gives up on may never be
  // optimized: the loop then runs with an object for every vector. One very long row makes
  // it compile the running loop with a profile, which is the largest compile it does.
  test("HotSpot's first compiler takes the four-input loop") {
    val builder = Fixtures.testJvm("scallama.cpu.LongRow")
    builder.command().addAll(1, java.util.List.of("-Xbatch", "-XX:+PrintCompilation", "--add-modules=jdk.incubator.vector"))
    val process = builder.start()
    val lines = scala.io.Source.fromInputStream(process.getInputStream).getLines().toVector
    assertEquals(process.waitFor(), 0, clues(lines.takeRight(20)))
    val compiles = lines.filter(_.contains("DensePackedRow$::fourInputs @"))
    assert(compiles.exists(_.matches(".*%[ b]+3 .*")), clues(compiles))
    assert(!compiles.exists(_.contains("COMPILE SKIPPED")), clues(compiles))
  }

  // The prepared row keeps its sums in SIMD lanes and reduces once a row; the mapped
  // singleton reduces every block. Both are the same integer products, so every width
  // of the prepared layout is one arithmetic bit for bit, and the mapped row is close.
  test("every prepared verification width is one arithmetic, and matches the mapped singleton") {
    Using.resource(Arena.ofShared()) { scope =>
      val cols = 768
      val outputs = 67
      val widths = (2 to DenseTrial.Batch).toSet
      val ts = Seq(GgmlType.Q4_K, GgmlType.Q6_K).map(t =>
        ExpertFixture.quantized("projection", IArray(outputs, cols), t, 89, scope))
      val x = Fixtures.randomVector(DenseTrial.Batch * cols, 23)
      java.util.Arrays.fill(x, 3 * cols, 4 * cols, 0f)
      val layout = DenseProducts.Layout(8, DenseWeights.prepare(ts, scope, 3), widths)
      Using.resource(DenseProducts(cols, 3, ExpertArithmetic.Q8, layout = layout)) { team =>
        Using.resource(DenseProducts(cols, 1, ExpertArithmetic.Q8)) { mapped =>
          for t <- ts do
            val reference = x.grouped(cols).flatMap { row =>
              val one = new Array[Float](outputs)
              mapped(t, row, 1, one)
              one
            }.toArray
            val single = x.grouped(cols).flatMap { row =>
              val one = new Array[Float](outputs)
              team(t, row, 1, one)
              one
            }.toArray
            assert(Fixtures.relativeError(single, reference) < 1e-5, clues(t.tpe))
            for n <- DenseTrial.Batch to 1 by -1 do
              val actual = Array.fill(n * outputs + 1)(Float.NaN)
              team(t, x, n, actual)
              assert(java.util.Arrays.equals(actual, 0, n * outputs, single, 0, n * outputs), clues(t.tpe, n))
              assert(actual.last.isNaN)
        }
      }
    }
  }

  test("whole-prefix trials reject outliers and can choose a small sustained improvement over float") {
    import DenseLayout.*
    val passes = Map(Float32 -> Seq(100.0, 108, 115, 102, 100), Q8 -> Seq(108.0, 116, 120, 80, 111),
      Prepared -> Seq(96.0, 104, 140, 98, 96))
    assertEquals(choose(passes), Prepared)
    assertEquals(choose(passes.view.mapValues(_.reverse).toMap), Prepared)
    assertEquals(choose(passes.updated(Float32, Seq(90, 92, 200, 89, 89))), Float32)
    assertEquals(choose(Map(Float32 -> Seq(100), Prepared -> Seq(100))), Float32)
  }

  test("a close mixed price can buy much faster prompt rows, while a clear mixed winner stands") {
    import DenseLayout.*
    def curve(one: Double, perPromptRow: Double) = DenseTimes(one, one * 2, 32 * perPromptRow, 32, Some(8 * perPromptRow))
    val mixed = Map(Q8 -> curve(100, 80), Prepared -> curve(110, 35))
    assertEquals(plain(mixed), Prepared)
    assertEquals(plain(mixed.updated(Prepared, curve(130, 35))), Q8)
    assertEquals(plain(mixed.updated(Prepared, curve(100, 80))), Q8)
  }

  test("a forced preparation falls back under host pressure and isolates the saved choice") {
    val unit = 1L << 20
    assert(!DenseLayout.Room(None, 0).fits(1))
    assert(!DenseLayout.Room(Some(1000 * unit), 644 * unit).fits(101 * unit))
    assert(DenseLayout.Room(Some(1000 * unit), 644 * unit).fits(100 * unit))
    assert(!DenseLayout.Room(Some(5000 * unit), 4001 * unit).fits(500 * unit))
    Using.resource(Arena.ofShared()) { scope =>
      val row = ExpertFixture.quantized("blk.0.ffn_down.weight", IArray(13, 256), GgmlType.Q4_K, 23, scope)
      val choices = scala.collection.mutable.ArrayBuffer.empty[Seq[DenseLayout]]
      val history = new DenseTrial.History:
        def read(eligible: Seq[DenseLayout], count: Int) =
          choices += eligible
          Some(eligible.map { l =>
            val one = if l == DenseLayout.Q8 then 0.1 else 0.2
            DenseTrial.Result(l, ExpertTrial.Rate(l.arithmetic, 1, 1 / one), 32, DenseTimes(one, 0.2, 0.8, 32), Int.MaxValue)
          })
        def save(eligible: Seq[DenseLayout], results: Seq[DenseTrial.Result], capacity: Int): Unit = fail("repeated the trial")
      val loaded = DenseTrial.load(Vector(Seq(row)), false, None, DenseLayout.Room(Some(100 * unit), 0), Some(DenseLayout.Prepared), Some(history))
      try
        assertEquals(choices.toList, List(Seq(DenseLayout.Float32, DenseLayout.Q8)))
        assertEquals(loaded.result.layout, DenseLayout.Q8)
        assert(loaded.reason.contains("prepared unavailable") && loaded.reason.contains("margin") && loaded.reason.contains("saved"))
      finally loaded.products.close()
    }
  }

  test("each production layout keeps the singleton reduction through a tile and its tail") {
    Using.resource(Arena.ofShared()) { scope =>
      val cols = 256
      val ts = Seq(GgmlType.Q4_K, GgmlType.Q6_K, GgmlType.F16, GgmlType.Q8_0).map(t =>
        ExpertFixture.quantized("w", IArray(17, cols), t, 32, scope))
      // Exercise a partial tile at a nonzero start under either tile size.
      val n = 39
      val x = Fixtures.randomVector(n * cols, 9)
      for option <- DenseLayout.values do
        val prepared = option == DenseLayout.Prepared
        val layout = DenseProducts.Layout(8, if prepared then DenseWeights.prepare(ts, scope, 2) else Map.empty,
          if prepared then (2 to 32).toSet else Set.empty, tile = if prepared then 32 else 8)
        Using.resource(DenseProducts(cols, 2, option.arithmetic, integers = if option == DenseLayout.Q8 then DenseProducts.bursts else Set.empty, layout = layout)) { team =>
          for t <- ts do
            val actual = new Array[Float](n * t.rows)
            team(t, x, n, actual)
            val expected = x.grouped(cols).flatMap { row =>
              val out = new Array[Float](t.rows)
              team(t, row, 1, out)
              out
            }.toArray
            assert(java.util.Arrays.equals(actual, expected), clues(option, t.tpe))
        }
    }
  }

  test("a short tiled product fails before publishing even the first complete tile") {
    Using.resources(Arena.ofShared(), DenseProducts(256, 2, ExpertArithmetic.Float32, layout = DenseProducts.Layout(tile = 8))) { (scope, team) =>
      val t = ExpertFixture.quantized("w", IArray(17, 256), GgmlType.Q4_K, 31, scope)
      val n = 9
      for (cols, rows) <- Seq(n * t.cols - 1 -> (n * t.rows), n * t.cols -> (n * t.rows - 1)) do
        val destination = Array.fill(rows)(Float.NaN)
        val _ = intercept[IllegalArgumentException](team(t, new Array[Float](cols), n, destination))
        assert(destination.forall(_.isNaN))
    }
  }

  test("an in-place product reads the original input through the last singleton tile") {
    Using.resources(Arena.ofShared(), DenseProducts(256, 2, ExpertArithmetic.Float32, layout = DenseProducts.Layout(tile = 8))) { (scope, team) =>
      val t = ExpertFixture.quantized("w", IArray(273, 256), GgmlType.Q4_K, 54, scope)
      for n <- Seq(1, 9, 17) do
        val storage = Fixtures.randomVector(n * t.rows, 33)
        val expected = new Array[Float](storage.length)
        team(t, storage, n, expected)
        team(t, storage, n, storage)
        assertEquals(java.util.Arrays.mismatch(storage, expected), -1, clues(n))
    }
  }

/** One product of one long row with four inputs, in a JVM of its own. */
object LongRow:
  def main(args: Array[String]): Unit =
    val cols = 256 * 4096
    Using.resource(Arena.ofShared()) { scope =>
      val t = ExpertFixture.quantized("projection", IArray(1, cols), GgmlType.Q4_K, 7, scope)
      val layout = DenseProducts.Layout(1, DenseWeights.prepare(Seq(t), scope, 1), Set(4))
      Using.resource(DenseProducts(cols, 1, ExpertArithmetic.Q8, layout = layout))(_(t, Fixtures.randomVector(4 * cols, 3), 4, new Array[Float](4)))
    }
