package scallama.cuda

import java.lang.foreign.{MemorySegment, ValueLayout}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger}
import scala.collection.mutable
import scala.util.Using
import scallama.gguf.{GgmlType, TensorInfo}

class DenseOverlapSuite extends munit.FunSuite:
  import DenseOverlap.*

  test("only the common interval runs at the concurrent rates") {
    val solo = Rates(10, 5)
    val both = Rates(8, 4)
    assertEquals(together(80, 40, solo, both), 10.0)
    assertEquals(together(180, 40, solo, both), 20.0)
    assertEquals(together(80, 90, solo, both), 20.0)
    assertEquals(together(0, 90, solo, both), 18.0)
  }

  test("a single staging slot can hide multiple transfers, including its restore") {
    val solo = Rates(10, 5)
    val layers = Vector.fill(20)(Layer(100, 100, 1))
    val selected = choose(layers, 100, solo, solo, 1)
    assert(selected.layers.size > 1 && selected.layers.size < layers.size)
    assertEquals(selected.layers, selected.layers.distinct.sorted)
    assert(selected.nanos < 190 && selected.nanos >= 2000 / 15.0)
    // Shared DRAM capped at the original 10 bytes/ns, or a very expensive restore.
    assertEquals(choose(layers, 100, solo, Rates(7, 3), 1), Plan(Vector.empty, 200))
    assertEquals(choose(layers, 2000, solo, solo, 1), Plan(Vector.empty, 200))
    assert(choose(layers, 100, solo, Rates(7, 3), 1, force = true).layers.nonEmpty)
  }

  test("heterogeneous layer choices equal exhaustive schedules") {
    val solo = Rates(5, 2)
    val both = Rates(4.8, 1.9)
    val layers = Vector(13L, 21L, 8L, 5L, 9L, 10L).map(b => Layer(b, b + 1, b / 80.0))
    def time(stages: Seq[Int]) =
      val (end, cost) = stages.foldLeft(0 -> 0.0) { case ((from, paid), i) =>
        val overlap = together(layers.slice(from, i).map(_.weights).sum, layers(i).copy, solo, both)
        (i + 1, paid + overlap + layers(i).cardNanos + (if i + 1 == layers.size then 0 else 0.1))
      }
      cost + together(layers.drop(end).map(_.weights).sum, if stages.isEmpty then 0 else 4, solo, both)
    val optimum = layers.indices.toSet.subsets().map(ids => time(ids.toVector.sorted)).min
    assertEqualsDouble(choose(layers, 4, solo, both, 0.1).nanos, optimum, 1e-9)
  }

  test("a predicted win is withdrawn when completed tokens cost more") {
    for mixedTime <- Seq(70L, 130L) do
      val check = Check()
      (0 until scallama.model.DensePlacement.ProbePasses).foreach { i =>
        val ms = if check.mixed then mixedTime else 100L
        check.record(if i < 2 then 1000L else ms)
      }
      assert(check.complete)
      assertEquals(check.times, (100L, mixedTime))
      assertEquals(check.mixed, mixedTime < 100L)
  }

  test("an NVFP4 matrix of a staged layer has its factor in front of its blocks") {
    val matrix = scallama.ExpertFixture.quantized("nv", IArray(2, 64), GgmlType.NVFP4, 5)
    val after = TensorInfo("f", IArray(1), GgmlType.F32, MemorySegment.ofArray(Array[Byte](1, 2, 3, 4)))
    var seen = Array.emptyByteArray
    val io = new DenseTransfer.Channel:
      def pin(bytes: Long) = MemorySegment.ofArray(new Array[Byte](bytes.toInt))
      def free(page: MemorySegment): Unit = ()
      def follow(): Unit = ()
      def upload(page: MemorySegment, alone: Boolean): Unit = seen = page.toArray(ValueLayout.JAVA_BYTE)
      def depend(): Unit = ()
      def finish(): Unit = ()
      def close(): Unit = ()
    Using.resource(new DenseTransfer(io, Vector(Seq(matrix, after)))) { source =>
      source.keep(Set(0))
      source.start(0)
    }
    val factor = MemorySegment.ofArray(Array(matrix.factors.get(0))).toArray(ValueLayout.JAVA_BYTE)
    assertEquals(seen.take(76).toSeq, (factor ++ matrix.data.toArray(ValueLayout.JAVA_BYTE)).toSeq)
    assertEquals(seen.slice(DenseBudget.aligned(72).toInt, DenseBudget.aligned(72).toInt + 4).toSeq, Seq[Byte](1, 2, 3, 4))
  }

  test("pinned source layout, stream dependencies, failed uploads and cleanup share one slot") {
    val events = mutable.ArrayBuffer.empty[String]
    val failCopy = AtomicBoolean(false)
    val independent = AtomicInteger()
    val data = Array[Byte](3, 4, 5, 6)
    def tensor(tag: String, bytes: Array[Byte]) = TensorInfo(tag, IArray(1), GgmlType.F32, MemorySegment.ofArray(bytes))
    val layers = Vector(Seq(tensor("a", data), tensor("b", data.reverse)), Seq(tensor("c", data)))
    val io = new DenseTransfer.Channel:
      def pin(bytes: Long) = MemorySegment.ofArray(new Array[Byte](bytes.toInt))
      def free(page: MemorySegment): Unit = events += "free": Unit
      def follow(): Unit = events += "follow": Unit
      def upload(page: MemorySegment, alone: Boolean): Unit =
        if alone then independent.incrementAndGet(): Unit
        else
          events += "upload"
          assertEquals(page.get(ValueLayout.JAVA_BYTE, 0), 3.toByte)
          assertEquals(page.get(ValueLayout.JAVA_BYTE, DenseBudget.aligned(4)), 6.toByte)
          if failCopy.get() then throw IllegalStateException("copy failed")
      def depend(): Unit = events += "depend": Unit
      def finish(): Unit = if independent.get() == 0 then events += "finish": Unit
      def close(): Unit = events += "close": Unit
    Using.resource(new DenseTransfer(io, layers)) { source =>
      source.keep(Set(0))
      data(0) = 55
      source.start(0)
      assertEquals(events.toList, List("follow", "upload", "depend"))
      failCopy.set(true)
      intercept[IllegalStateException](source.start(0))
      assertEquals(events.takeRight(3).toList, List("follow", "upload", "finish"))
      val quiet = () => scallama.backend.TrialConditions()
      val (solo, both) = source.rates(0, 16, quiet)(Thread.onSpinWait()).value
      assert(Seq(solo, both.cpu, both.link).forall(r => r.isFinite && r > 0))
      var clock = 900
      def reading() =
        clock += 15
        scallama.backend.TrialConditions(sm = Some(clock))
      assert(!source.rates(0, 16, reading)(Thread.onSpinWait()).keep)
      intercept[IllegalArgumentException](source.rates(0, 16, quiet)(throw IllegalArgumentException("CPU failed")))
      source.keep(Set(1))
      assert(!source.has(0) && source.has(1))
    }
    assertEquals(events.count(_ == "free"), 2)
    assertEquals(events.last, "close")
  }
