package scallama.model

import scala.util.Using
import scallama.backend.{CpuBackend, KvCacheType, StartProgress}

class LightningSessionSuite extends munit.FunSuite:
  private val ids = Array(1, 7, 11, 23, 5, 41, 13, 7)
  private val prompt = Input.tokens(ids)

  test("the mapped processor reads interleaved sequences and forks from a marked boundary") {
    LightningFiles.tiny { file =>
      Using.resource(CpuBackend.forModel(Architecture.NemotronHMoe, file.tensors.values, KvCacheType.Native, StartProgress.Silent)) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 3)
        val expected = Using.resource(model.newSession(64))(_.evalEach(ids).map(_.clone()))
        def check(row: Array[Float], at: Int): Unit =
          assertEquals(row.length, expected(at).length)
          val error = row.indices.map(i => Math.abs(row(i) - expected(at)(i))).max
          assert(error < 2e-5f, clues(at, error))
        Using.resources(model.newSession(64), model.newSession(64), model.newSession(64)) { (source, other, fork) =>
          check(source.eval(prompt.take(3)), 2)
          source.mark()
          val rows = model.evalTogether(Seq(other -> prompt.take(5), source -> prompt.drop(3)))
          check(rows(0), 4)
          check(rows(1), 7)
          assertEquals(Fork(model)(source, fork, prompt, 3), 3)
          assertEquals(source.truncate(5), 3)
          for session <- Seq(source, fork) do
            session.evalEach(ids.drop(3)).zipWithIndex.foreach((row, i) => check(row, i + 3))
        }
      }
    }
  }

  test("the public processor engine scores the tiny raw prompt with parking enabled") {
    import scallama.{Device, Engine, EngineOptions, Prompt}
    val options = EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 2, parkedBytes = Some(1L << 20))
    LightningFiles.tiny { file =>
      Using.resource(Engine.load(file.path.toString, options)) { engine =>
        assert(engine.parkedIn.exists(_.isRight), engine.parkedIn)
        val trace = Using.resource(scala.io.Source.fromResource("nemotron-h/trace.json"))(s => ujson.read(s.mkString))
        val last = trace.arr.last("logits").arr.map(_.num)
        val normalizer = Math.log(last.iterator.map(x => Math.exp(x)).sum)
        // The fixture inserts BOS and assigns IDs 3 through 54 to a-z then A-Z.
        val scores = engine.nextTokenLogProbs(Prompt.Raw("eiucMke"), last.length).fold(e => fail(e.toString), identity)
        assertEquals(scores.map(_._1).sorted, last.indices.toSeq)
        for (id, value) <- scores do assertEqualsDouble(value, last(id) - normalizer, 2e-5)
      }
      for (choice, message) <- Seq(options.copy(projector = Some(file.path.toString)) -> "projector",
          options.copy(draftModel = Some(file.path.toString)) -> "draft") do
        val refused = intercept[IllegalArgumentException](Engine.load(file.path.toString, choice))
        assert(refused.getMessage.contains(message), refused.getMessage)
    }
  }

  for kv <- Seq(KvCacheType.Native, KvCacheType.Q8) do
    test(s"the mapped processor restores a Lightning mark and its partial $kv page after the source closes") {
      LightningFiles.tiny { file =>
        Using.resource(CpuBackend.forModel(Architecture.NemotronHMoe, file.tensors.values, kv, StartProgress.Silent)) { cpu =>
          val model = Transformer(cpu, file, maxBatch = 3)
          val at = 5
          val saved = ParkedStates[model.type](model)(model.backend.stateParking(ParkedStates.shape(model, 64),
            0L, Some(1L << 20)).fold(fail(_), identity))
          try
            val pages = IndexedSeq.fill(saved.via.pages(at))(saved.via.allocate().get)
            try
              val expected = Using.resource(model.newSession(64)) { source =>
                source.eval(prompt.take(at))
                source.mark()
                val rows = source.evalEach(ids.drop(at)).map(_.toList)
                saved.out(source, at, pages)
                saved.via.finish()
                rows
              }
              Using.resource(model.newSession(64)) { restored =>
                assertEquals(saved.back(restored, prompt, at)(Some(IndexedSeq.empty -> pages)), at)
                assertEquals(restored.evalEach(ids.drop(at)).map(_.toList), expected)
              }
            finally pages.foreach(saved.via.free)
          finally saved.via.close()
        }
      }
    }
