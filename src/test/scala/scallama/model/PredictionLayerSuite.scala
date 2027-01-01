package scallama.model

import scallama.{CardSuite, Fixtures, PredictionFixture, Top}
import scallama.backend.{Backend, CheckingCpu, CpuBackend}
import scallama.cuda.{CudaBackend, DeviceBudget}
import scallama.gguf.{GgmlType, GgufFile}
import scala.io.Source
import scala.util.Using

/** The prediction layer of a dense Qwen3.5 and of Lightning (`PredictionLayer`) on small made-up models, and the passes that check what it drafts. */
class PredictionLayerSuite extends CardSuite:
  private val text = Array.tabulate(61)(i => (i * 11 + i / 7 * 5) % 64)
  private val long = Array.tabulate(701)(i => (i * 13 + i / 5 * 3) % 64)

  private def model[A](run: GgufFile => A): A = PredictionFixture.file(4, joins = 0.3)(run)

  /** Every logit behind what the layer proposes next after `session`, and behind each proposal but the last. */
  private def burst(model: Transformer)(layer: PredictionLayer[model.type], session: model.Session, next: Int): Seq[Array[Float]] =
    val seen = Seq.newBuilder[Array[Float]]
    layer.draftBatch(Seq(layer.Start(session, 0, next)), PredictionLayer.Most, None) { (_, row) =>
      row match
        case all: Array[Float] =>
          seen += all.clone()
          Some(winner(all))
        case _: Top => fail("every logit was asked for")
    }
    seen.result()

  private def winner(logits: Array[Float]): Int = Top.of(logits, 1).indices.head

  /** Reads `tokens` up to each of `ends` in a pass and then drafts, the token at the end being known. */
  private def drafts(model: Transformer)(layer: PredictionLayer[model.type], session: model.Session, tokens: Array[Int], ends: Seq[Int]): Seq[Seq[Array[Float]]] =
    ends.map { end =>
      val at = session.position
      session.eval(Input.tokens(tokens.slice(at, end)))
      layer.follow(session, end - at, Some(tokens(end)))
      assert(layer.follows(session))
      burst(model)(layer, session, tokens(end))
    }

  private def drafts(backend: Backend, file: GgufFile, ends: Seq[Int]): Seq[Seq[Array[Float]]] =
    val model = Transformer(backend, file, maxBatch = 64, positions = 256)
    Using.resource(model.newSession(256))(drafts(model)(PredictionLayer[model.type](model, 256), _, text, ends))

  private def near(seen: Seq[Array[Float]], expected: Seq[Array[Float]], within: Double)(what: Any*): Unit =
    assertEquals(seen.length, expected.length)
    for (a, b) <- seen.zip(expected) do
      val apart = a.indices.map(i => math.abs(a(i) - b(i))).max
      assert(apart <= within, s"$apart apart, ${what.mkString(", ")}")

  test("the layer reads the target's states with the tokens after them, whatever the passes were") {
    model { file =>
      Using.resource(CpuBackend()) { cpu =>
        val each = drafts(cpu, file, 1 to 60)
        // The winners of an independent FP64 pass, tools/reference/logits.py --prediction on
        // text.take(n + 1) for n from 1 to 60. The smallest gap between two logits was 0.0111.
        assertEquals(each.map(rows => winner(rows.head)), Seq(
          13, 39, 51, 33, 49, 4, 56, 30, 38, 45, 27, 41, 24, 0, 26, 9, 49, 38, 50, 60, 54, 42, 22, 59, 39, 11, 23, 56, 19, 27,
          48, 15, 25, 52, 10, 49, 39, 3, 11, 56, 3, 18, 49, 4, 27, 39, 27, 0, 26, 41, 24, 27, 38, 0, 38, 31, 50, 60, 12, 51))
        val ends = Seq(7, 8, 31, 60)
        for (seen, end) <- drafts(cpu, file, ends).zip(ends) do near(seen, each(end - 1), 1e-4)(end)
      }
    }
  }

  // The tokens of the publisher's recorded pass through the tiny Lightning, and one after them.
  private val traced = Array(1, 7, 11, 23, 5, 41, 13, 7, 3)

  private def lightning(backend: Backend, file: GgufFile, ends: Seq[Int]): Seq[Seq[Array[Float]]] =
    val model = Transformer(backend, file, maxBatch = 8, positions = 64)
    val layer = PredictionLayer[model.type](model, 64)
    backend.prefetch(0L)
    Using.resource(model.newSession(64))(drafts(model)(layer, _, traced, ends))

  /** A card opened for the target and its prediction block, as the engine opens it. */
  private def lightningCard(file: GgufFile, exact: Boolean)(run: Backend => Unit): Unit =
    val request = DenseRequest(file, ModelConfig.fromGguf(file), batch = 8, positions = 1024, slots = 1, predictionMode = DenseRequest.Prediction.Layer)
    Using.resource(CudaBackend(exact = exact, dense = Some(request)))(run)

  test("Lightning's attention and experts draft what a calculation in Double gives, one token ahead and two") {
    LightningPredictionFiles.tiny { file =>
      // The publisher's states behind the last block, so that the calculation takes nothing from the engine.
      val states = Using.resource(Source.fromResource("nemotron-h/trace.json"))(s => ujson.read(s.mkString)).arr.toVector
        .map(_("blocks").arr.last.arr.map(_.num).toArray)
      val reference = LightningPredictionReference(file, block = 7, states)
      Using.resource(CpuBackend()) { cpu =>
        for ends <- Seq(1 to 8, Seq(3, 8), Seq(8)); (rows, end) <- lightning(cpu, file, ends).zip(ends) do
          val expected = reference.drafts(traced.toIndexedSeq.take(end), traced(end), PredictionLayer.Most)
          near(rows, expected.map(_.map(_.toFloat)), 2e-5)(ends, end)
      }
    }
  }

  test("the card drafts for Lightning what the processor drafts") {
    assume(Fixtures.hasCuda, "no CUDA device")
    LightningPredictionFiles.tiny { file =>
      val ends = Seq(1, 2, 5, 8)
      val expected = Using.resource(CpuBackend())(lightning(_, file, ends))
      for (exact, within) <- Seq(true -> 1e-4, false -> 1e-2) do lightningCard(file, exact) { gpu =>
        val seen = lightning(gpu, file, ends)
        for i <- ends.indices do near(seen(i), expected(i), within)(exact, ends(i))
      }
    }
  }

  test("the card drafts what the processor drafts, one token ahead and two") {
    assume(Fixtures.hasCuda, "no CUDA device")
    model { file =>
      val ends = Seq(1, 2, 9, 11, 40, 60)
      val expected = Using.resource(CpuBackend())(drafts(_, file, ends))
      // Without --exact the keys and values are kept in float16.
      for (exact, within) <- Seq(true -> 1e-4, false -> 1e-2) do
        val seen = Using.resource(CudaBackend(exact = exact))(drafts(_, file, ends))
        for i <- ends.indices do near(seen(i), expected(i), within)(exact, ends(i))
    }
  }

  test("a history goes on after a step back, starts anew behind a gap, and ends where another sequence is read") {
    model { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 64, positions = 256)
        val layer = PredictionLayer[model.type](model, 256)
        Using.resources(model.newSession(256), model.newSession(256)) { (session, other) =>
          val whole = drafts(cpu, file, Seq(20, 24))(1)
          drafts(model)(layer, session, text, Seq(20)): Unit
          session.mark()
          // Four other tokens after the same twenty, but for the first, which the row before has read.
          val turned = text.take(21) ++ Array(1, 2, 3, 4, 5)
          drafts(model)(layer, session, turned, Seq(22, 25)): Unit
          assertEquals(session.truncate(20), 20)
          near(drafts(model)(layer, session, text, Seq(24)).head, whole, 1e-4)("after a step back")

          // A pass the layer was not shown leaves a gap: it goes on from what it reads next.
          session.eval(Input.tokens(text.slice(24, 30)))
          assert(!layer.follows(session))
          val alone = PredictionLayer[model.type](model, 256)
          near(drafts(model)(layer, session, text, Seq(40)).head, burst(model)({ alone.follow(session, 10, Some(text(40))); alone }, session, text(40)), 1e-4)("behind a gap")
          drafts(model)(layer, other, text, Seq(12)): Unit
          assert(!layer.follows(session))
          near(drafts(model)(layer, other, text, Seq(24)).head, whole, 1e-4)("the other sequence")

          // The other sequence had read more than it takes over from the first one now, which no pass shows the layer.
          drafts(model)(layer, other, long.map(_ / 2), Seq(50)): Unit
          assertEquals(Fork(model)(session, other, Input.tokens(text), 20), 20)
          near(drafts(model)(layer, other, text, Seq(40)).head, burst(model)({ alone.follow(other, 20, Some(text(40))); alone }, other, text(40)), 1e-4)("behind a copy")
        }
      }
    }
  }

  test("a ring that has gone round gives what the rows in its window give alone") {
    model { file =>
      def check(backend: Backend): Unit =
        val model = Transformer(backend, file, maxBatch = 256, positions = 1024)
        def layer() = PredictionLayer[model.type](model, 1024, window = 32)
        val (whole, late) = (layer(), layer())
        Using.resource(model.newSession(1024)) { session =>
          for end <- Seq(200, 420, 600, 650, 651, 654, 700) do
            val at = session.position
            session.eval(Input.tokens(long.slice(at, end)))
            whole.follow(session, end - at, Some(long(end)))
            if at >= 600 then late.follow(session, end - at, Some(long(end)))
            if at >= 650 then near(burst(model)(whole, session, long(end)), burst(model)(late, session, long(end)), 1e-4)(end)
            if end == 420 then session.mark()
          // The ring no longer holds what a row at 420 sees, so the history starts anew there.
          assertEquals(session.truncate(430), 420)
          session.eval(Input.tokens(long.slice(420, 428)))
          val anew = layer()
          for reader <- Seq(whole, anew) do reader.follow(session, 8, Some(long(428)))
          near(burst(model)(whole, session, long(428)), burst(model)(anew, session, long(428)), 1e-4)("stepped back out of the ring")
        }
      Using.resource(CpuBackend())(check)
      if Fixtures.hasCuda then Using.resource(CudaBackend(exact = true))(check)
    }
  }

  /** Checks of one and of two proposals, of which some are kept, against plain steps over the kept rows. The rows
    * of a check are computed as single rows are, so the numbers have to be the same to the bit.
    */
  private def checkedAsPlain(backend: Backend, file: GgufFile, prompts: Seq[Int])(clue: Any): Unit =
    val model = Transformer(backend, file, maxBatch = 256, positions = 1024)
    backend.prefetch(0L)
    for prompt <- prompts do
      val plain = Using.resource(model.newSession(1024)) { session =>
        session.eval(Input.tokens(long.take(prompt)))
        (prompt until prompt + 12).map(i => session.eval(Input.tokens(Array(long(i)))).toSeq)
      }
      for proposed <- 1 to PredictionLayer.Most; kept <- 1 to proposed + 1 do
        Using.resource(model.newSession(1024)) { session =>
          session.eval(Input.tokens(long.take(prompt)))
          session.mark()
          while session.position + proposed + 1 < prompt + 12 do
            val at = session.position
            // Only the kept inputs are of the text.
            val inputs = Array.tabulate(proposed + 1)(i => if i < kept then long(at + i) else (long(at + i) + 9) % 64)
            val rows = model.evalTogetherEach(Seq(session -> Input.tokens(inputs)), Sources.none, Seq(proposed + 1), None, () => ()).head
            for i <- 0 until kept do rows(i) match
              case all: Array[Float] => assertEquals(all.toSeq, plain(at - prompt + i), clues(clue, prompt, proposed, kept, at, i))
              case _: Top => fail("every logit was asked for")
            assertEquals(session.truncate(at + kept), at + kept)
          // The prompt's own mark is still there.
          assertEquals(session.truncate(prompt + 1), prompt)
          assertEquals(session.eval(Input.tokens(Array(long(prompt)))).toSeq, plain.head, clues(clue, prompt, proposed, kept))
        }

  test("a check of one or two proposals leaves the sequence as plain steps over the kept rows do") {
    assume(Fixtures.hasCuda, "no CUDA device")
    // Attention cuts what the rows of a pass see into parts by where the last one ends: twice as many from 64 and 512 positions on.
    model(file => for exact <- Seq(true, false) do Using.resource(CudaBackend(exact = exact))(checkedAsPlain(_, file, Seq(12, 57, 505))(exact)))
  }

  test("a split Qwen check and a plain step agree across the attention boundaries on CUDA") {
    assume(Fixtures.hasCuda, "no CUDA device")
    PredictionFixture.file(6, full = 2) { file =>
      val config = ModelConfig.fromGguf(file)
      val request = DenseRequest(file, config, 256, 1024, slots = 1, predictionMode = DenseRequest.Prediction.Layer,
        overrides = DenseRequest.Overrides(forced = Some(3)))
      for exact <- Seq(false, true) do
        val needs = DeviceNeeds(file, None, config, 256, 1024, _ * (if exact then 4L else 2L))
        Using.resource(CudaBackend(exact = exact, footprint = Some(needs), dense = Some(request))) { gpu =>
          checkedAsPlain(gpu, file, Seq(12, 57, 505))(exact)
          assert(gpu.splitting)
        }
    }
  }

  test("a check of proposals for Lightning leaves the sequence as plain steps do on the card") {
    assume(Fixtures.hasCuda, "no CUDA device")
    LightningPredictionFiles.tiny { file =>
      for exact <- Seq(true, false) do lightningCard(file, exact)(checkedAsPlain(_, file, Seq(12, 57, 120))(exact))
    }
  }

  test("a check of proposals leaves the sequence as plain steps do on a processor that keeps the states") {
    for run <- Seq(model[Unit], LightningPredictionFiles.tiny[Unit]) do
      run(file => Using.resource(CheckingCpu())(checkedAsPlain(_, file, Seq(12, 57))(file.get[String]("general.architecture"))))
  }

  test("the layer gives back all it has on the card, but not what it computes with or what a check goes back to") {
    assume(Fixtures.hasCuda, "no CUDA device")
    model { file =>
      val budget = DeviceBudget()
      budget.withBackend { gpu =>
        val model = Transformer(gpu, file, maxBatch = 256, positions = 256)
        Using.resource(model.newSession(256)) { session =>
          def step(i: Int) = session.eval(Input.tokens(Array(long(i)))).toSeq
          session.eval(Input.tokens(long.take(40)))
          session.mark()
          val plain = (40 until 46).map(step)
          def round(meanwhile: PredictionLayer[model.type] => Unit): PredictionLayer[model.type] =
            val layer = PredictionLayer[model.type](model, 256)
            assertEquals(session.truncate(40), 40)
            assertEquals(step(40), plain.head)
            layer.follow(session, 1, Some(long(41)))
            layer.draftBatch(Seq(layer.Start(session, 0, long(41))), PredictionLayer.Most, Some(1)) { (_, _) =>
              assert(!layer.giveBack(), "taken from under the layer")
              Some(long(42))
            }
            // The third row is not of the text.
            val inputs = Input.tokens(Array(long(41), long(42), (long(43) + 9) % 64))
            val rows = model.evalTogetherEach(Seq(session -> inputs), Sources.none, Seq(3), None, () => meanwhile(layer)).head
            for i <- 0 until 2 do rows(i) match
              case all: Array[Float] => assertEquals(all.toSeq, plain(1 + i))
              case _: Top => fail("every logit was asked for")
            assertEquals(session.truncate(43), 43)
            for i <- 43 until 46 do assertEquals(step(i), plain(i - 40))
            layer
          // The first round also makes the operands that every later pass uses.
          assert(round(_ => ()).giveBack())
          val without = budget.used
          var during = 0L
          val layer = round { layer =>
            assert(layer.giveBack())
            assert(!layer.giveBack())
            during = budget.used
          }
          assert(during > without, "the places of the check were given back under it")
          assert(layer.giveBack())
          // The angles of its rotation stay: a table of half a head's width, of which each layer makes one.
          assertEquals((budget.used, layer.giveBack(), layer.most), (without + 32 * 8, false, 0))
          layer.follow(session, 1, Some(long(46)))
          assert(!layer.follows(session))
        }
      }
    }
  }

  test("the layer is counted with the bytes its weights take on the card, in whatever format the file has them") {
    def bytes(down: GgmlType) = PredictionFixture.file(4, down = down) { file =>
      Using.resource(CpuBackend())(PredictionLayer.bytes(_, file, ModelConfig.fromGguf(file), 256))
    }
    // Q5_0 takes 22 bytes for 32 values in the file. The card has them as Q8_0, in 34.
    assertEquals(bytes(GgmlType.Q5_0), Some(1397248L))
    assertEquals(bytes(GgmlType.Q8_0), Some(1397248L))
    // F32 down weights take 8192 bytes on the card where Q8_0 takes 2176.
    assertEquals(bytes(GgmlType.F32), Some(1403264L))
    // Lightning's store file: 49,427,456 bytes of fixed weights with Q5_0 as Q8_0, 128 experts of 10,601,472 bytes,
    // two copies of the 49,930,240 bytes of Mamba states, 256 rows of keys and values as F32, and 46,137,344 bytes to compute in.
    val stored = LightningFiles.store { file =>
      Using.resource(CpuBackend())(PredictionLayer.bytes(_, file, ModelConfig.fromGguf(file), 256))
    }
    assertEquals(stored, Some(49427456L + 128 * 10601472L + 2 * 49930240L + 256 * 2048L + 46137344L))
  }
