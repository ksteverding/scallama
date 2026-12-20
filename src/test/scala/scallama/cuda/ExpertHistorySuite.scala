package scallama.cuda

import java.lang.foreign.Arena
import java.nio.file.{Files, Path}
import scala.util.Using
import scala.jdk.CollectionConverters.*
import scallama.ExpertFixture
import scallama.cpu.{ExpertArithmetic, ExpertTrial}
import scallama.gguf.{GgmlType, GgufFile}

class ExpertHistorySuite extends munit.FunSuite:
  private def fixture(testing: (Path, Kept, Vector[DevExperts]) => Unit): Unit =
    val dir = Files.createTempDirectory("expert-history")
    try Using.resource(Arena.ofShared()) { arena =>
      def tensor(i: Int) = ExpertFixture.quantized("matrix", IArray(3, 256, 256), GgmlType.Q4_K, i, arena)
      val sets = Vector.tabulate(2)(l => DevExperts(l, tensor(l), tensor(l + 1), tensor(l + 2), 1))
      testing(dir, Kept(Some(dir)), sets)
    }
    finally Using.resource(Files.walk(dir))(_.iterator().asScala.toVector.reverse.foreach(Files.delete))

  test("restored counts are aged in real units and seed the hottest experts at the new capacity") {
    fixture { (_, kept, sets) =>
      val counts = ExpertHistory(kept, "model", "cpu").heat(sets)
      def tier(capacity: Int) = ExpertTier(sets, capacity, DevPtr(512L), Some(counts))
      val first = tier(2)
      assertEquals(first.seed, Vector(0, 3))
      first.heat.observe(2, 6)
      first.heat.observe(4, 8)
      first.heat.age()
      first.save(first.heat.period - 1L)
      val next = tier(1)
      assert(next.restored)
      assertEquals(next.seed, Vector(4))
      assertEquals(next.heat.counts.toSeq, Seq(0.0, 0.0, 3.0, 0.0, 4.0, 0.0))
      next.heat.observe(2, 2)
      assertEquals(next.heat.candidate.map(_.fresh), Some(2))
      next.completed(1L)
      assertEquals(next.heat.counts(2), 2.5)
      assertEquals(ExpertHistory(kept, "model", "other cpu").heat(sets).read().get.scores.toSeq, first.heat.counts.toSeq)
      assertEquals(ExpertHistory(kept, "model", "cpu").heat(sets.reverse).read(), None)
    }
  }

  test("foreign, short, oversized, invalid and damaged heat records all start empty") {
    fixture { (_, kept, _) =>
      val record = ExpertHistory.Counts(kept, "model-A", 2, 8)
      val other = ExpertHistory.Counts(kept, "model-B", 2, 8)
      assertEquals(record.read(), None)
      record.save(Array(1.0, 3.0), 7)
      val good = kept.bytes("expert-heat", "model-A").get
      kept.keep("expert-heat", "model-B", good)
      assertEquals(other.read(), None)
      for bad <- Seq(good.dropRight(1), good :+ 0.toByte, good.updated(8, (good(8) ^ 1).toByte)) do
        kept.keep("expert-heat", "model-A", bad)
        assertEquals(record.read(), None)
      for invalid <- Seq(Double.NaN, Double.PositiveInfinity, -1.0) do
        record.save(Array(0.0, invalid), 0)
        assertEquals(record.read(), None)
    }
  }

  test("second load keeps arithmetic, workers and bandwidth until the checkpoint, machine or policy changes") {
    fixture { (dir, kept, sets) =>
      val header = java.nio.ByteBuffer.allocate(24).order(java.nio.ByteOrder.LITTLE_ENDIAN)
      header.putInt(0x46554747).putInt(3).putLong(0L).putLong(0L)
      val path = Files.write(dir.resolve("weights"), header.array())
      val replacement = Files.write(dir.resolve("new"), header.array())
      Files.setLastModifiedTime(replacement, Files.getLastModifiedTime(path))
      val float = ExpertTrial.Rate(ExpertArithmetic.Float32, 1, 42.0)
      val q8 = ExpertTrial.Rate(ExpertArithmetic.Q8, 1, 47.8)
      Using.resource(GgufFile.open(path)) { first =>
        Files.move(replacement, path, java.nio.file.StandardCopyOption.ATOMIC_MOVE)
        Using.resource(GgufFile.open(path)) { second =>
          def history(file: GgufFile, machine: String = "one", quota: String = "100000 100000") =
            ExpertHistory.forFiles(kept, Seq(file), machine, quota).get
          val original = history(first)
          assertEquals(original.rate(sets, false)(float), float)
          assertEquals(history(first).rate(sets, false)(fail("timed again")), float)
          assertEquals(history(first, "two").rate(sets, false)(q8), q8)
          assertEquals(history(first, quota = "20000 100000").rate(sets, false)(q8), q8)
          assertEquals(history(first).rate(sets, false)(fail("quota replaced original")), float)
          assertEquals(original.rate(sets, true)(q8), q8)
          original.heat(sets).save(Array.fill(6)(1.0), 0)
          assertEquals(history(second).heat(sets).read(), None)
          assertEquals(history(second).rate(sets, false)(float), float)
        }
      }
    }
  }

  test("processor rates miss on a different engine build") {
    fixture { (_, kept, sets) =>
      def history(build: String) = ExpertHistory(kept, "same-checkpoint", ExpertHistory.processor("same-quota", build))
      val rate = ExpertTrial.Rate(ExpertArithmetic.Float32, 1, 31.0)
      assertEquals(history("first").rate(sets, false)(rate), rate)
      assertEquals(history("first").rate(sets, false)(fail("unexpected measurement")), rate)
      assertEquals(history("next").rate(sets, false)(rate.copy(bandwidth = 19)).bandwidth, 19.0)
      val build = Using.resource(scala.io.Source.fromResource("scallama/processor-build.txt"))(_.mkString.trim)
      assert(build.matches("[a-f0-9]{64}"))
      assertEquals(ExpertHistory.processor("same-quota"), ExpertHistory.processor("same-quota", build))
    }
  }

  test("rewriting a mapped inode at the same size and mtime invalidates saved measurements") {
    fixture { (dir, _, _) =>
      val header = java.nio.ByteBuffer.allocate(32).order(java.nio.ByteOrder.LITTLE_ENDIAN)
      header.putInt(0x46554747).putInt(3).putLong(0L).putLong(0L)
      val file = Files.write(dir.resolve("rewrite.gguf"), header.array())
      val modified = Files.getLastModifiedTime(file)
      val inode = Files.getAttribute(file, "unix:ino")
      def identity() = Using.resource(GgufFile.open(file))(_.mappedIdentity.get)
      val before = identity()
      Thread.sleep(5)
      header.put(31, 1.toByte)
      Files.write(file, header.array())
      Files.setLastModifiedTime(file, modified)
      assertEquals(Files.getAttribute(file, "unix:ino"), inode)
      assertEquals(Files.getLastModifiedTime(file), modified)
      assertNotEquals(identity(), before)
    }
  }
