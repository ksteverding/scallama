package scallama.model

import scala.util.Using
import scallama.{CardSuite, Fixtures, PredictionDifference, Top}
import scallama.backend.{CpuBackend, EarlyLaunches, KvCacheType, KvPages}
import scallama.cuda.CudaBackend

class LightningCudaPassSuite extends CardSuite:
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")
  private val ids = Array(1, 7, 11, 23, 5, 41, 13, 7)
  private val prompt = Input.tokens(ids)
  private val context = 96

  private def withModel(exact: Boolean, half: Boolean, batch: Int)(run: (Transformer, Transformer) => Unit): Unit =
    assume(Fixtures.hasCuda, "needs CUDA")
    LightningFiles.tiny { file =>
      val total = file.tensors.valuesIterator.filter(_.name.endsWith("_exps.weight")).map(_.data.byteSize()).sum
      val cap = if half then total / 2 else total
      val request = DenseRequest(file, ModelConfig.fromGguf(file), batch, positions = context, slots = 3)
      Using.resources(CpuBackend(), CudaBackend(exact = exact, dense = Some(request), kvCacheType = KvCacheType.Native,
          expertCacheBytes = Some(cap), expertsBy = Some(""))) { (cpu, gpu) =>
        val model = Transformer(gpu, file, maxBatch = batch, longPasses = Some(true), positions = context)
        gpu.prefetchAtLoad(0L): Unit
        run(model, Transformer(cpu, file, maxBatch = 1, positions = context))
        assertEquals(gpu.foreseenPasses, Some(EarlyLaunches(0L, 0L)))
        val pool = gpu.expertCache.getOrElse(fail("missing Lightning expert pool"))
        assertEquals(pool.totalBytes, total)
        assertEquals(pool.cachedBytes, cap)
        if half then
          assert(pool.cpuUses + pool.streamedUses > 0, clues(pool))
          if exact then assertEquals(pool.cpuUses, 0L) else assert(pool.residentUses > 0, clues(pool))
        else assert(pool.found > 0 && pool.cpuUses + pool.streamedUses == 0, clues(pool))
      }
    }

  private def steps(model: Transformer, text: Array[Int], from: Int = 0): IndexedSeq[Array[Float]] =
    Using.resource(model.newSession(context)) { session =>
      if from > 0 then session.eval(Input.tokens(text.take(from))): Unit
      (from until text.length).map(i => session.eval(Array(Input.token(text(i)))).clone())
    }

  private def check(row: Array[Float], expected: Array[Float], exact: Boolean, where: String): Unit =
    val diff = PredictionDifference(expected, row)
    assert(diff.acceptedWithExperts, clues(where, diff))
    if exact then
      val error = row.indices.map(i => Math.abs(row(i) - expected(i))).max
      assert(error <= 2e-5f, clues(where, error))

  private def checkRows(rows: IndexedSeq[Array[Float]], expected: IndexedSeq[Array[Float]], exact: Boolean, where: String): Unit =
    assertEquals(rows.size, expected.size, where)
    for i <- rows.indices do check(rows(i), expected(i), exact, s"$where row $i")

  private final class InterruptedCheck extends RuntimeException

  for (mode, exact) <- Seq("exact" -> true, "fast" -> false); (pool, half) <- Seq("half" -> true, "all" -> false) do
    val name = s"Lightning on $mode CUDA with $pool the experts resident"

    test(s"$name agrees with processor steps at every prompt split and on the next token") {
      withModel(exact, half, batch = ids.length) { (model, cpu) =>
        val next = 19
        val expected = steps(cpu, ids :+ next)
        checkRows(steps(model, ids), expected.init, exact, "single steps")
        for cut <- ids.indices do Using.resource(model.newSession(context)) { session =>
          if cut > 0 then checkRows(session.evalEach(ids.take(cut)), expected.take(cut), exact, s"before $cut")
          checkRows(session.evalEach(ids.drop(cut)), expected.init.drop(cut), exact, s"from $cut")
          check(session.eval(Array(Input.token(next))), expected.last, exact, s"continuation after split $cut")
        }
      }
    }

    test(s"$name advances three independent sequences across batch boundaries") {
      withModel(exact, half, batch = 3) { (model, cpu) =>
        val expected = steps(cpu, ids :+ 19)
        val other = steps(cpu, ids.takeRight(3))
        val last = steps(cpu, ids.drop(2))
        Using.resources(model.newSession(context), model.newSession(context), model.newSession(context)) { (short, begun, whole) =>
          check(begun.eval(prompt.take(3)), expected(2), exact, "prefix")
          // The first and third batches each contain the end of one run and the start of another.
          val rows = model.evalTogether(Seq(short -> prompt.slice(5, 7), begun -> prompt.drop(3), whole -> prompt.slice(2, 7)))
          check(rows(0), other(1), exact, "short")
          check(rows(1), expected(7), exact, "continued")
          check(rows(2), last(4), exact, "new")
          val next = model.evalTogether(Seq(whole -> prompt.takeRight(1), short -> prompt.takeRight(1), begun -> Array(Input.token(19))))
          check(next(0), last.last, exact, "new continued")
          check(next(1), other.last, exact, "short continued")
          check(next(2), expected.last, exact, "continued again")
        }
      }
    }

    test(s"$name keeps a fork's marked state after the source evicts the mark and closes") {
      withModel(exact, half, batch = 3) { (model, cpu) =>
        val expected = steps(cpu, ids)
        val branch = ids.take(3) ++ ids.drop(3).reverse
        Using.resource(model.newSession(context)) { fork =>
          Using.resource(model.newSession(context)) { source =>
            for i <- 0 until 6 do
              check(source.eval(Array(prompt(i))), expected(i), exact, s"mark ${i + 1}")
              source.mark()
              if i == 2 then assertEquals(Fork(model)(source, fork, Input.tokens(branch), 3), 3)
            assertEquals(source.truncate(4), 2)
            checkRows(source.evalEach(ids.drop(2)), expected.drop(2), exact, "rewound source")
          }
          checkRows(fork.evalEach(branch.drop(3)), steps(cpu, branch).drop(3), exact, "fork")
        }
      }
    }

    test(s"$name restores every accepted prefix of a check, including known rows and a failed pass") {
      // Eight rows split into three batches. Captures can fall inside any batch or on its last row.
      withModel(exact, half, batch = 3) { (model, cpu) =>
        val text = ids ++ ids.reverse
        val at = 5
        val expected = steps(cpu, text).drop(at)
        val plain = steps(model, text, at)
        checkRows(plain, expected, exact, "ordinary continuation")
        def compare(row: Array[Float], i: Int, label: String): Unit =
          check(row, expected(i), exact, label)
          // Only a partial fast pool can move a product between the processor and card.
          if exact || !half then assertEquals(row.toSeq, plain(i).toSeq, label)
        Using.resource(model.newSession(context)) { session =>
          session.eval(prompt.take(at))
          session.mark()
          def verify(inputs: Array[Int], known: Int, meanwhile: () => Unit) =
            model.evalRows(Seq(session -> Input.tokens(inputs)), _ => Sources.none, LogitRows(Seq(inputs.length), known),
              None, meanwhile, retryable = true, decode = false, scheduled = false).head

          for
            known <- 0 until CheckStates.Rows
            proposed <- 0 until CheckStates.Rows - known if known + proposed > 0
            kept <- 0 to proposed
          do
            val pending = known + 1
            val accepted = pending + kept
            val rows = pending + proposed
            val label = s"$known known, $kept of $proposed kept"
            val inputs = Array.tabulate(rows)(i => if i < accepted then text(at + i) else (text(at + i) + 9) % model.config.vocabSize)
            val seen = verify(inputs, known, () => ())
            assertEquals(seen.size, rows, label)
            for i <- 0 until accepted do seen(i) match
              case row: Array[Float] => compare(row, i, s"$label row $i")
              case _: Top => fail("asked for the whole vocabulary")
            val places = Seq(pending, pending + (proposed + 1) / 2, rows)
            val left = session.truncate(at + accepted) - at
            assertEquals(left, places.filter(_ <= accepted).max, label)
            for i <- left until accepted + 3 do
              compare(session.eval(Array(Input.token(text(at + i)))), i, s"$label resumed row $i")
            assertEquals(session.truncate(at), at, label)
          // The callback of a check runs after all layers have written, before the rows are committed.
          session.eval(Array(prompt(at)))
          intercept[InterruptedCheck] {
            verify(text.slice(at + 1, at + 1 + CheckStates.Rows), 1, () => throw InterruptedCheck())
          }
          assertEquals(session.position, at)
          assert(CheckStates.giveBack(model))
          for i <- 0 until 3 do compare(session.eval(Array(Input.token(text(at + i)))), i, s"after failure $i")
        }
      }
    }

    test(s"$name restores a parked mark with whole and partial KV pages after the original closes") {
      assume(Fixtures.hasCuda && Fixtures.parksOnHost, "needs CUDA and host memory to park in")
      withModel(exact, half, batch = ids.length) { (model, cpu) =>
        val text = Array.tabulate(KvPages.BlockSize)(i => ids(i % ids.length)) ++ ids
        val at = KvPages.BlockSize + 3
        val parked = ParkedStates[model.type](model)(model.backend.stateParking(ParkedStates.shape(model, context),
          0L, Some(1L << 20)).fold(fail(_), identity))
        try
          val count = 1 + parked.via.pages(at)
          val pages = IndexedSeq.fill(count)(parked.via.allocate()).flatten
          try
            assertEquals(pages.size, count)
            val plain = Using.resource(model.newSession(context)) { source =>
              source.eval(Input.tokens(text.take(at)))
              source.mark()
              val rows = source.evalEach(text.drop(at)).map(_.clone())
              parked.out(source, 0, pages.head)
              parked.out(source, at, pages.tail)
              parked.via.finish()
              rows
            }
            Using.resource(model.newSession(context)) { resumed =>
              assertEquals(parked.back(resumed, Input.tokens(text), at)(Some(pages.splitAt(1))), at)
              val rows = resumed.evalEach(text.drop(at))
              checkRows(rows, steps(cpu, text).drop(at), exact, "parked")
              if exact || !half then assertEquals(rows.map(_.toSeq), plain.map(_.toSeq))
            }
          finally pages.foreach(parked.via.free)
        finally parked.via.close()
      }
    }
