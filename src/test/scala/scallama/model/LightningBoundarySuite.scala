package scallama.model

import scala.util.Using
import scallama.backend.{CpuBackend, KeptAfter}

class LightningBoundarySuite extends munit.FunSuite:
  test("each saved state belongs to just one batch, with its row counted from that batch") {
    class Recording extends CpuBackend():
      val kept = scala.collection.mutable.ArrayBuffer.empty[List[Int]]
      override private[scallama] def keepsAfter: Boolean = true
      override private[scallama] def keepingAfter(live: Memory, after: Vector[KeptAfter[Memory]]): Memory =
        kept += after.map(_.rows).toList
        live

    LightningFiles.tiny { file =>
      Using.resource(new Recording) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 3)
        Using.resource(model.newSession(64)) { session =>
          val lent = Vector(1, 3, 4).map(n => KeptAfter(n, model.backend.memory(3, model.config.memory.get)))
          val part = model.Part(session, Input.tokens(Array(1, 7, 11, 23, 5, 41)), 0, Sources.none, lent = lent)
          val run = part.runs.head
          val _ = run.within(0, 3).get.card
          val _ = run.within(3, 3).get.card
          assertEquals(cpu.kept.toList, List(List(1, 3), List(1)))
        }
      }
    }
  }
