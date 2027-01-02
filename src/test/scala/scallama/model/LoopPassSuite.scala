package scallama.model

import scallama.{Fixtures, Inkling2Fixtures, MadeUpGguf}
import scallama.backend.{CheckingCpu, CpuBackend}
import scallama.gguf.{Dequant, GgufFile}
import scallama.model.inkling2.Inkling2Ops
import scala.util.Using

/** The engine's pass through the tiny looped model on the processor: every visit of every
  * layer and the logits against the reference pass and against what llama.cpp printed. The
  * card's suite (`cuda.LoopPassCudaSuite`) asks the same of the card.
  */
class LoopPassSuite extends munit.FunSuite:
  /** Against the reference, which adds up in double precision where the engine's products add floats. */
  private val Tolerance = 1e-4
  /** Against llama.cpp, which keeps keys and values in half precision: the reference's own bound. */
  private val Printed = 1e-3

  private def checked(name: String, tolerance: Double)(check: LoopPassChecks[?] => Double): Unit = test(name) {
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val error = check(LoopPassChecks[cpu.type](cpu, file))
        println(f"$name: $error%.3g")
        assert(error < tolerance, f"a difference of $error%.3g")
      }
    }
  }

  test("the lens reads each call of a repeated layer in execution order") {
    Using.resources(GgufFile.open(Inkling2Fixtures.tiny), CpuBackend()) { (file, cpu) =>
      val model = Transformer(cpu, file, maxBatch = 1)
      val ids = Inkling2Fixtures.prompt("p3")
      assertEquals(Lens.refusal(model.config), None)
      val taps = Lens.taps(model.config, LensAsk(), ids.length).fold(why => fail(why), identity)
      // The eight layers run as 0–1, three passes of 2–5, then 6–7.
      assertEquals(taps, (0 until 16).map(LensTap(_, 0)))
      val (_, logits) = Using.resource(model.newSession(64))(session => model.lensPass(session, Input.tokens(ids), taps)((_, _, logits) => logits.clone()))
      val reference = LoopPassChecks[cpu.type](cpu, file)
      import reference.{c, w}
      val states = reference.expected(ids).visits
      for l <- states.indices do
        val row = Inkling2Ops.rmsNorm(states(l), Some(w.outputNorm), c.rmsEps)
        val raw = Inkling2Ops.matvec(w.output, c.nEmbd, c.vocabUnpadded, row)
        val error = Fixtures.relativeError(logits(l), raw.map(Inkling2Ops.softcap(_, c.finalSoftcap)))
        assert(error < Tolerance, s"call $l differs from the reference by $error")
    }
  }

  test("a file that says the experts of each layer apart is read like one that says them once") {
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
      val blocks = file[Int]("inkling2_loop.block_count")
      LoopPassSuite.changed(file) {
        case (key @ ("inkling2_loop.expert_used_count" | "inkling2_loop.expert_feed_forward_length"), MadeUpGguf.Meta.Num(n)) => key -> MadeUpGguf.Meta.Ints(IndexedSeq.fill(blocks)(n) :+ 1000) // one more than it has layers
      } { each =>
        assertNotEquals(each.metadata("inkling2_loop.expert_used_count"), file.metadata("inkling2_loop.expert_used_count"))
        Using.resource(CpuBackend()) { cpu =>
          val prompt = Input.tokens(Array(10, 20, 30))
          val (one, apart) = (Transformer(cpu, file, maxBatch = 8), Transformer(cpu, each, maxBatch = 8))
          assertEquals(apart.config.experts, one.config.experts)
          assertEquals(apart.newSession(16).eval(prompt).toSeq, one.newSession(16).eval(prompt).toSeq)
        }
      }
    }
  }

  private val Bias = "blk.2.exp_probs_b.bias"

  private def withBias(last: Float)(check: (CpuBackend, GgufFile) => Unit): Unit =
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
      val values = Dequant.all(file.tensor(Bias))
      values(values.length - 1) = last
      val tensors = LoopPassSuite.tensors(file).map { t =>
        if t.name == Bias then t.copy(f32 = values.toIndexedSeq, raw = Nil) else t
      }
      MadeUpGguf.withFile(LoopPassSuite.settings(file), tensors) { copy =>
        assertEquals(java.lang.Float.compare(Dequant.all(copy.tensor(Bias)).last, last), 0)
        Using.resource(CpuBackend())(cpu => check(cpu, copy))
      }
    }

  test("a finite correction for the last expert loads") {
    withBias(-0.25f) { (cpu, file) =>
      assert(Transformer(cpu, file, maxBatch = 8).config.looping.isDefined)
    }
  }

  test("a correction that is not stored in FP32 is refused by its name") {
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
      val values  = Dequant.all(file.tensor(Bias))
      val tensors = LoopPassSuite.tensors(file).map(t => if t.name == Bias then MadeUpGguf.half(Bias, t.dims, values) else t)
      MadeUpGguf.withFile(LoopPassSuite.settings(file), tensors) { copy =>
        Using.resource(CpuBackend()) { cpu =>
          val error = intercept[IllegalArgumentException](Transformer(cpu, copy, maxBatch = 8))
          assert(error.getMessage.contains(Bias), error.getMessage)
        }
      }
    }
  }

  test("a checked pass on the processor restores the convolution state at each saved prefix") {
    Using.resources(GgufFile.open(Inkling2Fixtures.tiny), CheckingCpu()) { (file, cpu) =>
      val model  = Transformer(cpu, file, maxBatch = 16)
      val prefix = Array(10, 20, 30, 40, 50)
      val draft  = Array(60, 70, 80, 90, 100)
      val next   = Array(110, 120)
      for keep <- 1 until draft.length do
        Using.resources(model.newSession(64), model.newSession(64)) { (checked, plain) =>
          checked.eval(Input.tokens(prefix)): Unit
          plain.eval(Input.tokens(prefix)): Unit
          model.evalTogetherEach(Seq(checked -> Input.tokens(draft)), Sources.none, Seq(draft.length), None, () => ()): Unit
          val left = checked.truncate(prefix.length + keep)
          assert(left >= prefix.length + 1 && left <= prefix.length + keep, s"rewound to $left for keep=$keep")
          val replay = draft.slice(left - prefix.length, keep)
          val got    = checked.eval(Input.tokens(replay ++ next))
          val want   = plain.eval(Input.tokens(draft.take(keep) ++ next))
          val error  = Fixtures.relativeError(got, want)
          assert(error < Tolerance, s"keep=$keep (rewound to $left) differs from plain decode by $error")
        }
    }
  }

  for value <- Seq(Float.NaN, Float.PositiveInfinity, Float.NegativeInfinity) do
    test(s"loading names the tensor with $value as the last expert's correction") {
      withBias(value) { (cpu, file) =>
        val error = intercept[IllegalArgumentException](Transformer(cpu, file, maxBatch = 8))
        assert(error.getMessage.contains(Bias), error.getMessage)
      }
    }

  LoopPassSuite.checks.foreach((name, printed, check) => checked(name, if printed then Printed else Tolerance)(check))

object LoopPassSuite:
  import java.lang.foreign.ValueLayout
  private def settings(file: GgufFile) = file.metadata.toSeq.map((key, value) => key -> MadeUpGguf.meta(value))
  private def tensors(file: GgufFile) = file.tensors.values.toSeq.map(t => MadeUpGguf.Tensor(t.name, t.shape, t.tpe, raw = t.data.toArray(ValueLayout.JAVA_BYTE).toIndexedSeq))

  /** A copy of `file` whose settings `change` says anew. */
  def changed[A](file: GgufFile)(change: PartialFunction[(String, MadeUpGguf.Meta), (String, MadeUpGguf.Meta)])(run: GgufFile => A): A =
    MadeUpGguf.withFile(settings(file).map(setting => change.applyOrElse(setting, identity)), tensors(file))(run)

  /** A window of the tiny model is 8 positions and its weights by distance reach 16: 40 rows go beyond both. */
  private val Many = 40
  private val Cuts = Seq(3, 4, 20)

  /** What both devices are asked, by name: whether the bound is that of llama.cpp's printed values, and the check. */
  val checks: Seq[(String, Boolean, LoopPassChecks[?] => Double)] =
    Seq("p1", "p2", "p3").flatMap { prompt =>
      Seq[(String, Boolean, LoopPassChecks[?] => Double)](
        (s"every visit of $prompt leaves what llama.cpp printed", true, _.againstDumps(prompt).max),
        (s"the logits after $prompt are llama.cpp's", true, _.logitsAgainstDump(prompt)))
    } ++ Seq[(String, Boolean, LoopPassChecks[?] => Double)](
      ("every visit of one row is the reference's", false, c => c.againstReference(Seq(c.tokens(1, 1))).max),
      ("every visit of many rows is the reference's", false, c => c.againstReference(Seq(c.tokens(Many, 2))).max),
      ("every visit of a prompt read in pieces is the reference's", false, c => c.againstReference(Seq(c.tokens(Many, 3)), Cuts).max),
      ("every visit of several sequences side by side is the reference's", false, c => c.againstReference(Seq(c.tokens(Many, 4), c.tokens(8, 5), c.tokens(1, 6)), Cuts).max),
      ("the logits after one row are the reference's", false, c => c.logits(Seq(c.tokens(1, 1)))),
      ("the logits after many rows are the reference's", false, c => c.logits(Seq(c.tokens(Many, 2)))),
      ("the logits after each piece of a prompt are the reference's", false, c => c.logits(Seq(c.tokens(Many, 3)), Cuts)),
      ("the logits of several sequences read together are the reference's", false, c => c.logits(Seq(c.tokens(Many, 4), c.tokens(8, 5), c.tokens(1, 6)), Cuts)),
      ("the logits after a prompt longer than a pass are the reference's", false, c => c.inPasses(c.tokens(Many, 7), maxBatch = 9)),
      ("the logits after rows that are no tokens are the reference's", false, c => c.withRows(c.tokens(Many, 10), 3 until 25)),
      ("the logits after such rows cut into passes are the reference's", false, c => c.withRows(c.tokens(Many, 11), 0 until 22, Cuts)),
      ("the logits after a pass of several batches are the reference's", false, c => c.logits(Seq(c.tokens(Many, 8), c.tokens(11, 9)), maxBatch = 15)),
    ) ++ rings

  /** Batches of four rows leave a layer with a window a ring of 11 positions, which a text of 60 goes round five times. */
  private val Batch = 4
  private val Long  = 60

  import LoopPassChecks.Step.{Back, Mark, Read, Rest}

  /** A sequence whose layers with a window keep rings: what it reads once it has gone round them, in a cache that
    * grows on the way, and after it went back to a place, with what the place kept of the rings or with what they
    * hold still; and what sequences read that begin at such a place.
    */
  private def rings: Seq[(String, Boolean, LoopPassChecks[?] => Double)] = Seq(
    ("the logits of a sequence that goes round its rings are the reference's", false, c =>
      val text = c.tokens(Long, 12)
      c.stepped(Seq(0, 6, 7, 16, 17, 40, 41, Long).sliding(2).map(piece => Read(text.slice(piece(0), piece(1)))).toSeq, Batch, first = 8)),
    ("the logits of sequences that go round their rings side by side are the reference's", false, c =>
      // A pass of such a model holds 16 rows: five of each sequence at the most.
      c.logits(Seq(c.tokens(Long, 13), c.tokens(33, 14), c.tokens(9, 15)), Seq(3, 8, 13, 17, 22, 27, 28, 33, 38, 43, 47, 52, 57), maxBatch = Batch)),
    ("a sequence goes back to places behind its rings and reads on as the reference does", false, c =>
      val Seq(t, u, v, w, x, y) = (16 to 21).map(c.tokens(Long, _))
      c.stepped(Seq(
        Read(t.take(10)), Mark, Read(t.slice(10, 30)), Mark, Read(t.slice(30, 45)),
        // To a place the rings went round, twice, and to the one before it.
        Back(44, 30), Read(u.take(6)), Back(33, 30), Read(v.take(20)), Back(12, 10), Read(w.take(15)),
        // To a place whose rows the rings hold still, and to the beginning.
        Mark, Read(w.slice(15, 18)), Back(26, 25), Read(x.take(15)), Back(3, 0), Read(y.take(20)), Mark, Read(y.slice(20, 50)), Back(25, 20), Read(t.take(9)),
      ), Batch, first = 8)),
    ("a sequence that rests comes back with its rings, and goes back behind them", false, c =>
      val Seq(t, u) = (22 to 23).map(c.tokens(Long, _))
      c.stepped(Seq(Read(t.take(30)), Mark, Read(t.slice(30, 50)), Rest, Read(t.slice(50, 52)), Rest, Back(40, 30), Rest, Read(u.take(10)), Back(31, 30), Rest, Read(t.slice(30, 40))), Batch)),
    ("a sequence that begins where another was marked before it went round its rings reads on as the reference does", false, c =>
      c.forked(c.tokens(8, 24), c.tokens(3, 25), c.tokens(30, 26), Batch)),
    ("a sequence that begins where another was marked behind its rings reads on as the reference does", false, c =>
      c.forked(c.tokens(30, 27), c.tokens(20, 28), c.tokens(20, 29), Batch)),
    ("a sequence that begins where another stands behind its rings reads on as the reference does", false, c =>
      c.forked(c.tokens(30, 30), c.tokens(2, 31), c.tokens(20, 32), Batch)),
  )
