package scallama.cpu

import java.lang.foreign.Arena
import java.nio.file.Path
import scala.util.Using
import scallama.{ExpertFixture, Fixtures}
import scallama.backend.{Activation, ExpertBias, Routes}
import scallama.backend.CpuBackend.{ExpertSet, Matrix}
import scallama.gguf.{Dequant, GgmlType}

class Mxfp4ExpertSuite extends munit.FunSuite:
  private val mx = GgmlType.MXFP4
  test("MXFP4 integer dots preserve finite products when the two scales overflow or underflow together") {
    for (exponent, codes, input) <- Seq((254, 0, 508f), (0, 0x77, Math.scalb(127f, -24))) do
      val bytes = Array(exponent.toByte) ++ Array.fill(16)(codes.toByte)
      val tensor = scallama.gguf.TensorInfo("mx", IArray(1, 32), mx, java.lang.foreign.MemorySegment.ofArray(bytes))
      val want = Dequant.all(tensor).iterator.map(_.toDouble * input).sum.toFloat
      for group <- Seq(32, 256) do
        val packed = MxBlock.Input(32, group)
        packed.pack(Array.fill(32)(input), 0)
        assertEquals(packed.dot(tensor, 0, 0), want, clues(exponent, group))
  }

  test("float and both integer dots consume the same MXFP4 bytes including the final short input group") {
    Using.resource(Arena.ofConfined()) { arena =>
      for cols <- Seq(32, 160, 288, 2880) do
        val t = ExpertFixture.quantized("rows", IArray(11, cols), mx, 786, arena)
        val ws = Dequant.all(t)
        val x = Array.tabulate(cols)(i => ((i * 19 % 255) - 127).toFloat)
        // Every activation group has an exactly representable scale of one or minus one.
        for i <- x.indices by 32 do x(i) = if i % 64 == 0 then 127f else -127f
        val rows = ExpertRows(cols, vectorized = true)
        val exact = (0 until 11).map(r => scallama.sumOf(cols)(i => ws(r * cols + i).toDouble * x(i)).toFloat)
        for r <- 0 until 11 do assertEquals(rows.single(t, r, cols, x, 0), exact(r))
        val controls = sys.env.get("SCALLAMA_GGML_CPU").toSeq.map(p => GgmlExpertRows.inputs(Path.of(p), cols, 1, mx = true)(cols))
        for in <- Seq(MxBlock.Input(cols, 32), MxBlock.Input(cols, 256)) ++ controls do
          in.pack(x, 0)
          for r <- 0 until 11 do assertEqualsDouble(in.dot(t, r, 0), exact(r), 2e-5)
          in.pack(new Array[Float](cols), 0)
          assertEquals(in.dot(t, 10, 0), 0f)
    }
  }
  for tpe <- Seq(GgmlType.IQ4_NL, GgmlType.IQ4_XS, GgmlType.NVFP4, GgmlType.Q5_K) do
    test(s"a row of $tpe decoded in vectors is the row the reference decodes, bit for bit") {
      Using.resource(Arena.ofConfined()) { arena =>
        val (count, rows, cols) = (3, 5, 768)
        val t = ExpertFixture.quantized("experts", IArray(count, rows, cols), tpe, 787, arena)
        val vectors = ExpertRows(cols, vectorized = true)
        // A unit input picks out one weight, a negative zero as zero.
        for r <- Seq(0, 4, 5, 14) do
          val expected = new Array[Float](cols)
          Dequant.range(t, r.toLong * cols, cols, expected, 0)
          vectors.read(t, r, cols)
          val got = Array.tabulate(cols)(c => vectors.dot(Array.tabulate(cols)(i => if i == c then 1f else 0f), 0, cols))
          assertEquals(got.toSeq, expected.toSeq.map(_ + 0f), clues(r))
      }
    }

  test("a mixed route retains the original shares and bias at both CPU precisions") {
    Using.resource(Arena.ofShared()) { arena =>
      val (count, dim, hidden) = (4, 96, 160)
      def tensor(r: Int, c: Int, seed: Int) = ExpertFixture.quantized("mx", IArray(count, r, c), mx, seed, arena)
      def b(r: Int, c: Int, seed: Int) = Matrix(Fixtures.randomVector(r * c, seed, 4), r, c)
      val set = ExpertSet(tensor(hidden, dim, 5), tensor(hidden, dim, 6), tensor(dim, hidden, 7),
        Some(ExpertBias(b(1, count, 1), b(count, hidden, 2), b(count, hidden, 3), b(count, dim, 4))))
      assert(ExpertTrial.canQuantize(set))
      val x = Fixtures.randomVector(3 * dim, 8)
      val route = Routes(Array(3, 0, 2, 3, 1, 2), Array(0.7f, 0.3f, 0.51f, 0.49f, 0.4f, 0.6f))
      val split = ExpertSplit(route, 3, e => e % 2 == 0)
      def run(arithmetic: ExpertArithmetic, vector: Boolean): Array[Float] =
        Using.resource(ExpertKernel(set, 3, 2, 2, vectorized = vector, arithmetic = arithmetic)) { k =>
          val all = new Array[Float](3 * dim)
          k.layer(set, x, 3, route, Activation.GptOss, all)
          val a = split.compute(k, set, x, Activation.GptOss)
          val b = ExpertSplit(route, 3, e => e % 2 == 1).compute(k, set, x, Activation.GptOss)
          assert(Fixtures.relativeError(a.indices.map(i => a(i) + b(i)).toArray, all) < 1e-6)
          all
        }
      val ref = run(ExpertArithmetic.Float32, false)
      for form <- ExpertArithmetic.values do
        val got = run(form, true)
        assert(Fixtures.relativeError(got, ref) < (if form == ExpertArithmetic.Float32 then 1e-5 else 0.025), clues(form))
    }
  }

  test("ggml and the three Scala forms on biased FFNs from the 20b checkpoint") {
    val path = scallama.model.ModelStore.resolve("gpt-oss:20b").toOption
    assume(path.isDefined && BenchProduct.library.isDefined, "requires the 20b GGUF and SCALLAMA_GGML_CPU")
    Using.resource(scallama.gguf.GgufFile.open(path.get)) { file =>
      for layer <- Seq(0, 11, 23) do
        def weight(name: String) = file.tensor(s"blk.$layer.ffn_$name")
        val biases = ExpertBias(weight("gate_inp.bias"), weight("gate_exps.bias"),
          weight("up_exps.bias"), weight("down_exps.bias")).map(Matrix.mapped)
        val set = ExpertSet(weight("gate_exps.weight"), weight("up_exps.weight"), weight("down_exps.weight"), Some(biases))
        val x = Fixtures.randomVector(set.dim, layer + 623)
        val picks = Routes(Array(1, 12, 5, 31), Array(0.50f, 0.28f, 0.16f, 0.06f))
        def run(form: BenchProduct): Array[Float] =
          Using.resource(form.kernel(set, 1, 4, 4)) { kernel =>
            val out = new Array[Float](set.dim)
            kernel.layer(set, x, 1, picks, Activation.GptOss, out)
            out
          }
        val ref = run(BenchProduct.Float32)
        for form <- Seq(BenchProduct.Q8, BenchProduct.Q8Per32, BenchProduct.library.get) do
          val err = Fixtures.relativeError(run(form), ref)
          println(f"layer $layer%2d $form max error / max Float32 magnitude $err%.6f")
          assert(err < 0.05, clues(form, layer, err))
    }
  }
