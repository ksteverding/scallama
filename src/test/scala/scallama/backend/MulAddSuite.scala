package scallama.backend

import scallama.assertWaited
import java.lang.foreign.Arena
import java.util.concurrent.TimeUnit
import scala.concurrent.duration.Duration
import scala.util.Using
import scallama.{ExpertFixture, Fixtures, MulAdd}
import scallama.cpu.{DenseProducts, ExpertArithmetic}
import scallama.gguf.GgmlType

/** `MulAdd` reads the processor's fused multiply-add from `/proc/cpuinfo` and the JVM, and
  * where there is none the processor's attention and products multiply, then add. A child JVM
  * started with `-XX:-UseFMA` takes that path on any processor; its results are compared
  * with this JVM's.
  */
class MulAddSuite extends munit.FunSuite:
  override val munitTimeout = Duration(2, "min")

  private def cpuinfo(flags: String) =
    s"processor\t: 0\nvendor_id\t: GenuineIntel\nflags\t\t: $flags\nvmx flags\t: ept vpid fma\nbugs\t\t: spectre_v1\n"

  test("x86-64 has a fused multiply-add where the cpuinfo flags name fma") {
    assert(MulAdd.fused("amd64", Some(cpuinfo("fpu sse2 avx f16c fma avx2")), None))
    assert(!MulAdd.fused("amd64", Some(cpuinfo("fpu sse2 avx aes pclmulqdq")), None), "Sandy Bridge")
    // Bulldozer's four-operand form is not what the JVM uses; the vmx line is not the processor's.
    assert(!MulAdd.fused("amd64", Some(cpuinfo("fpu sse2 avx fma4 xop")), None), "Bulldozer")
  }

  test("aarch64, an unreadable cpuinfo and an unknown processor count as having it, unless the JVM does not use it") {
    assert(MulAdd.fused("aarch64", None, Some(true)))
    assert(MulAdd.fused("amd64", None, None))
    assert(MulAdd.fused("amd64", Some("processor\t: 0\n"), None))
    assert(MulAdd.fused("riscv64", None, None))
    assert(!MulAdd.fused("amd64", Some(cpuinfo("avx fma avx2")), Some(false)))
  }

  test("attention and products that multiply then add agree with the fused ones within float rounding") {
    val builder = Fixtures.testJvm("scallama.backend.MulAddSuite")
    Seq("--add-modules=jdk.incubator.vector", "-XX:-UseFMA").foreach(option => builder.command().add(1, option))
    val child = builder.redirectErrorStream(false).redirectError(ProcessBuilder.Redirect.INHERIT).start()
    try
      // The output is larger than a pipe holds: read it before waiting.
      val text = String(child.getInputStream.readAllBytes())
      assertWaited(child.waitFor(60, TimeUnit.SECONDS), "the probe without FMA did not finish")
      assertEquals(child.exitValue(), 0, text)
      val lines = text.linesIterator.toVector
      assertEquals(lines.head, "fused false", "the child JVM must take the multiply-then-add path")
      val separate = lines.tail.map { line =>
        val fields = line.split(' ')
        fields.head -> fields.tail.map(bits => java.lang.Float.intBitsToFloat(Integer.parseUnsignedInt(bits, 16)))
      }.toMap
      val fused = MulAddSuite.outputs()
      assertEquals(separate.keySet, fused.map(_._1).toSet)
      for (name, expected) <- fused do
        val actual = separate(name)
        if name.startsWith("exp") then
          // The range reduction loses the low bits of n·ln 2 without the fused form: a few
          // units in the last place of the weight.
          for i <- expected.indices do
            assert(Math.abs(actual(i) - expected(i)) <= 5e-6 * expected(i) + Math.scalb(1.0, -149), clues(name, i, actual(i), expected(i)))
        else assert(Fixtures.relativeError(actual, expected) <= 2e-5, clues(name, Fixtures.relativeError(actual, expected)))
      // On a processor with FMA, the two paths are not the same arithmetic.
      if MulAdd.Fused then
        assert(fused.exists((name, expected) => !java.util.Arrays.equals(separate(name), expected)), "no output changed")
    finally if child.isAlive then child.destroyForcibly(): Unit
  }

object MulAddSuite:
  /** The processor's attention steps and dense products on fixed inputs, by name. */
  def outputs(): Seq[(String, Array[Float])] =
    val deltas = ((0 to 104 * 16).map(i => -i / 16f) ++ (0 to 150).map(n => (-(n + 0.5) * Math.log(2)).toFloat)).toArray
    val pages = deltas.grouped(64).flatMap { page =>
      val weights = page.padTo(64, 0f)
      AttentionVectors.weights(weights, 0, 64, 0f)
      weights.take(page.length)
    }.toArray
    val dim = 64
    val keys = Fixtures.randomVector(13 * dim, 3)
    val queries = Fixtures.randomVector(8 * dim, 4)
    val scores = new Array[Float](8 * KvPages.BlockSize)
    AttentionVectors.singleScores(keys, dim, queries, 0, 13, new Array[Float](13 * 8), scores)
    val (rows, inner, cols) = (8, 40, 64)
    val a = Fixtures.randomVector(rows * inner, 5)
    val b = Fixtures.randomVector(inner * cols, 6)
    val product = new Array[Float](rows * cols)
    AttentionVectors.product(a, 0, inner, b, cols, 0, inner, cols, rows, product, 0)
    val scalar = new Array[Float](3 * 5)
    CpuAttention.scalar(a, 0, inner, b, cols, 0, inner, 5, 3, scalar, 0)
    Seq("exp-lanes" -> pages, "exp" -> deltas.map(AttentionExp(_)), "scores" -> scores, "product" -> product,
      "scalar" -> scalar) ++ products()

  private def products(): Seq[(String, Array[Float])] = Using.resource(Arena.ofShared()) { scope =>
    val (cols, outputs) = (1024, 35)
    val x = Fixtures.randomVector(8 * cols, 7)
    for
      tpe <- Seq(GgmlType.Q4_K, GgmlType.Q6_K, GgmlType.Q8_0, GgmlType.MXFP4, GgmlType.F32)
      t = ExpertFixture.quantized("w", IArray(outputs, cols), tpe, 11, scope)
      arithmetic <- Seq(ExpertArithmetic.Float32, ExpertArithmetic.Q8)
      integer <- Seq(false, true)
      n <- Seq(1, 3, 8)
    yield
      val out = new Array[Float](n * outputs)
      Using.resource(DenseProducts(cols, 2, arithmetic, integers = if integer then (2 to 8).toSet else Set.empty))(_(t, x, n, out))
      s"$tpe-$arithmetic-${if integer then "integer" else "float"}-$n" -> out
  }

  def main(args: Array[String]): Unit =
    println(s"fused ${MulAdd.Fused}")
    for (name, values) <- outputs() do
      println((name +: values.map(v => Integer.toHexString(java.lang.Float.floatToRawIntBits(v)))).mkString(" "))
