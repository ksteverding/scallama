package scallama.model

import scallama.PromptBlocks
import scallama.backend.KvLayout

class PromptBlocksSuite extends munit.FunSuite:
  test("a sibling reuses only complete fixed blocks before its divergent tail") {
    val schedule = PromptBlocks(1024)
    assertEquals(schedule.block(0), 64)
    assertEquals(schedule.rows(0, 64), 128)
    assertEquals(List(0, 1, 63, 64, 65, 127, 128, 4192).map(schedule.boundary),
      List(0, 0, 0, 64, 64, 64, 128, 4096))
  }

  test("a pass packs two complete lanes or multiple tails within the physical product") {
    val schedule = PromptBlocks(1024)
    val pending = Vector(512, 64, 63, 64, 1, 3)
    assertEquals(schedule.packs(pending)(n => (0, n)).map(_.map(_.job)).toVector, Vector(Vector(512, 64), Vector(63, 64, 1), Vector(3)))
    assert(schedule.packs(Vector.empty[Int])(n => (0, n)).isEmpty)
    for limit <- Seq(1, 2, 3, 31, 32, 63, 64, 65, 100, 128, 256) do
      val s = PromptBlocks(limit)
      val packs = s.packs(pending)(n => (0, n)).toVector
      assertEquals(packs.flatten.map(_.job), pending)
      assert(packs.forall(p => p.nonEmpty && p.map(_.take).sum <= p.head.rows && p.head.rows <= limit))
  }

  test("a long prompt fills natural product widths and a sibling resumes on a certified boundary") {
    val schedule = PromptBlocks(1024)
    def plan(start: Int, end: Int) =
      Iterator.unfold(start) { pos =>
        Option.when(pos < end) {
          val take = schedule.block(pos).min(end - pos)
          ((pos, take, schedule.rows(pos, take)), pos + take)
        }
      }.toList
    val cold = plan(0, 4193)
    assertEquals(cold.map(_._2), List(64, 64, 128, 256, 512, 1024, 1024, 1024, 97))
    assertEquals(cold.map(_._3).sum, 4352)
    assertEquals(plan(schedule.boundary(4192), 4193), cold.takeRight(1))
    for (pos, take, _) <- cold; cut <- pos until pos + take do assertEquals(schedule.boundary(cut), pos)
  }

  test("regrowth after a rewind or invalidation never certifies newly written rows") {
    val history = SessionHistory(KvLayout.dense(256, Seq(1)))
    def append(n: Int): Unit = history.append(Input.tokens(Array.fill(n)(7)))
    append(128)
    history.certify(128)
    append(20)
    history.truncate(91)
    append(50)
    assertEquals(history.fixedPrefix, 91)
    assertEquals(PromptBlocks(1024).boundary(history.fixedPrefix), 64)
    history.certify(0)
    append(64)
    assertEquals(history.fixedPrefix, 0)
    history.truncate(0)
    assertEquals(history.fixedPrefix, 0)
  }
