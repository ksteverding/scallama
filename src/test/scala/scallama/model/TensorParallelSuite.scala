package scallama.model

import scala.util.Using
import scallama.MadeUpGguf
import scallama.MadeUpGguf.Meta
import scallama.backend.CpuBackend
import scallama.gguf.GgufFile

class TensorParallelSuite extends munit.FunSuite:
  import MixtralFixture.{dim, vocab}
  import TensorParallel.{Row, Split, Step}

  private val tokens = Array(1, 4, 7, 11, 9, 2, 3, 5)
  private val layers = 3

  /** Keep the projection widths. Twice as many heads tests TP4 without KV replication.
    * In the dense case use the first expert of each independently seeded layer.
    */
  private def fixture(mixture: Boolean, heads: Int)(check: GgufFile => Unit): Unit =
    val (meta, base, _) = MixtralFixture.build(7)
    val header = meta.filter((k, _) => mixture || !k.contains("expert")).toMap ++ Map(
      "llama.block_count" -> Meta.Num(layers),
      "llama.attention.head_count" -> Meta.Num(heads),
      "llama.attention.head_count_kv" -> Meta.Num(heads / 2),
      "llama.rope.dimension_count" -> Meta.Num(dim / heads),
    )
    val blocks = (0 until layers).flatMap { layer =>
      val (_, weights, _) = MixtralFixture.build(17 + layer)
      for
        t <- weights if t.name.startsWith("blk.") && (mixture || !t.name.contains("gate_inp"))
        name = t.name.replace("blk.0.", s"blk.$layer.")
      yield
        if !mixture && t.name.contains("_exps") then
          t.copy(name = name.replace("_exps", ""), dims = t.dims.tail, f32 = t.f32.take(t.dims.tail.product))
        else t.copy(name = name)
    }
    val tensors = (base.filterNot(_.name.startsWith("blk.")) ++ blocks).zipWithIndex.map { (t, i) =>
      if t.name.endsWith("norm.weight") then t.copy(f32 = Seq.tabulate(dim)(j => 0.85f + ((i + j) % 13) * 0.02f))
      else t
    }
    MadeUpGguf.withFile(header.toSeq, tensors)(check)

  private def messages(step: Step, size: Int, pairs: Boolean): Unit =
    val sends = step.messages
    val rounds = if pairs then Integer.numberOfTrailingZeros(size) else 2 * (size - 1)
    val count = layers * 2 * size * rounds
    def check(op: String, count: Int, bytes: Int): Unit =
      assertEquals(sends.filter(_.op == op).map(_.bytes), Vector.fill(count)(bytes))
    check("broadcast", size - 1, dim * 4)
    check("sum", count, if pairs then dim * 4 else dim * 4 / size)
    check("gather", size * (size - 1), vocab * 4 / size)
    assertEquals(sends.length, size - 1 + count + size * (size - 1))
    val reduction = Vector.tabulate(rounds)(phase => Vector.fill(size)("sum" -> phase)).flatten
    val body = Vector.fill(2 * layers)(reduction).flatten
    assertEquals(sends.slice(size - 1, size - 1 + count).map(m => m.op -> m.phase), body)
    assert(sends.take(size - 1).forall(_.op == "broadcast"))

  private def bits(row: Row): List[Int] = row.map(java.lang.Float.floatToRawIntBits).toList

  private def compare(file: GgufFile, name: String, split: Split, pairs: Boolean = false): Unit =
    val expected = Vector.newBuilder[LayerTrace.Record]
    Using.resource(CpuBackend()) { cpu =>
      LayerCapture.run(cpu, file, tokens)(record => expected += record: Unit)
    }
    val records = expected.result()
    val one = TensorParallel.run(file, tokens, 1, split, pairs)
    for size <- Seq(1, 2, 4) do
      val steps = if size == 1 then one else TensorParallel.run(file, tokens, size, split, pairs)
      assertEquals(steps.length, tokens.length)
      steps.foreach(messages(_, size, pairs))
      assertEquals(steps.map(_.routes), one.map(_.routes))
      if split == Split.Experts then
        val perRank = MixtralFixture.experts / size
        val owners = steps.flatMap(_.routes).map(_.map(_ / perRank).distinct.length)
        assertEquals(owners.toSet, if size == 1 then Set(1) else Set(1, 2))
      val rows = steps.flatMap(_.rows)
      assertEquals(rows.length, records.length)
      val errors = rows.zip(records).map { (row, record) =>
        val LayerTrace.Record(at, wanted) = record
        assertEquals(row.length, wanted.length, at)
        assert(row.forall(_.isFinite), at.toString)
        if size == 1 then assertEquals(bits(row), bits(wanted), at)
        if at.state == "logits" then assertEquals(row.indices.maxBy(row(_)), wanted.indices.maxBy(wanted(_)), at)
        val error = row.indices.map(i => Math.abs(row(i).toDouble - wanted(i))).max
        assert(error < 1e-5, s"$at TP$size error $error")
        at.layer -> error
      }
      def worst(layer: Int) = errors.collect { case (`layer`, error) => error }.max
      val bounds = (0 until layers).map(worst).mkString(", ")
      println(s"$name TP$size max absolute error by layer [$bounds], endpoints ${worst(-1)}")

  test("dense GQA with one or more KV heads per rank"):
    fixture(mixture = false, heads = 8)(compare(_, "dense", Split.Hidden))

  test("split each expert and replicate two KV groups across four ranks"):
    fixture(mixture = true, heads = 4)(compare(_, "mixture", Split.Hidden))

  test("whole experts use the same global routing weights even when a rank has no work"):
    fixture(mixture = true, heads = 4)(compare(_, "whole experts", Split.Experts))

  test("paired reductions keep the same CPU reference for dense and routed blocks"):
    fixture(mixture = false, heads = 8)(compare(_, "paired dense", Split.Hidden, pairs = true))
    fixture(mixture = true, heads = 4): file =>
      compare(file, "paired mixture", Split.Hidden, pairs = true)
      compare(file, "paired whole experts", Split.Experts, pairs = true)
