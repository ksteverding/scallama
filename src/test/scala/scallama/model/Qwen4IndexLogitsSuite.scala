package scallama.model

import java.lang.foreign.ValueLayout.JAVA_BYTE
import scala.util.Using
import scallama.{CardSuite, Fixtures, MadeUpGguf, withValue}
import scallama.backend.{Backend, CpuBackend}
import scallama.cuda.CudaBackend
import scallama.gguf.GgufFile

class Qwen4IndexLogitsSuite extends CardSuite:
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")
  private val context = 4096

  private def extended(run: GgufFile => Unit): Unit = Qwen4File { base =>
    // Two indexed layers have different keys even with the same weights. They must keep separate open blocks.
    import MadeUpGguf.Meta
    val fields = base.metadata.map((k, v) => k -> MadeUpGguf.meta(v)) ++ Map(
      "qwen4exp.context_length" -> Meta.Num(context), "qwen4exp.block_count" -> Meta.Num(5),
      "qwen4exp.attention.recurrent_layers" -> Meta.Ints(Seq(1, 1, 1, 0, 0)),
      "qwen4exp.attention.compress_ratios" -> Meta.Ints(Seq(0, 0, 0, 4, 4)))
    val tensors = base.tensors.values.toSeq.map(t => MadeUpGguf.Tensor(t.name, t.shape, t.tpe, raw = t.data.toArray(JAVA_BYTE).toIndexedSeq))
    val extra = tensors.filter(_.name.startsWith("blk.3.")).map(t => t.copy(name = t.name.replace("blk.3.", "blk.4.")))
    MadeUpGguf.withFile(fields.toSeq, tensors ++ extra)(run)
  }

  test("a fork between contexts with and without an index reads the prompt again") {
    Qwen4File { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 64)
        val prompt = Input.tokens(Array.tabulate(26)(_ % 17))
        for (from, to) <- Seq(32 -> 64, 64 -> 32) do
          Using.resources(model.newSession(from), model.newSession(to)) { (source, target) =>
            source.eval(prompt.take(23)): Unit
            source.mark()
            assertEquals(Fork(model)(source, target, prompt, 23), 0)
            assertEquals(target.position, 0)
          }
      }
    }
  }

  private final case class Row(where: String, bits: Array[Int])

  private def passes(model: Transformer): Vector[Row] =
    val rows = Vector.newBuilder[Row]
    def record(where: String, logits: Array[Float]): Unit =
      assertEquals(logits.length, model.config.vocabSize, where)
      assert(logits.forall(_.isFinite), where)
      rows += Row(where, logits.map(java.lang.Float.floatToRawIntBits)): Unit

    def session() = model.newSession(context, paged = false, first = 31, cuts = false, pages = false)
    val random = new scala.util.Random(19)
    val prompt = Array.fill(2117)(random.nextInt(30))
    // Disjoint token sets make every continuation diverge at its first row.
    def other(n: Int) = Array.fill(n)(30 + random.nextInt(30))
    val marks = Seq(44, 49, 54, 59)
    val at = 54
    val next = Input.tokens(prompt.take(at) ++ other(64))
    Using.resource(session()) { fork =>
      Using.resource(session()) { donor =>
        def read(inputs: Array[Int], path: String): Unit =
          for part <- inputs.grouped(31) do
            val start = donor.position
            for (logits, i) <- donor.evalEach(part).zipWithIndex do record(s"$path at ${start + i + 1}", logits)

        // Close to the indexer's budget, a block completed after a rewind often affects the choice.
        assertEquals(donor.reservedPositions, 31)
        for end <- marks do
          read(prompt.slice(donor.position, end), "prompt")
          donor.mark()
        read(prompt.drop(donor.position), "prompt")
        assertEquals(donor.position, prompt.length)
        assert(donor.reservedPositions >= prompt.length)
        assertEquals(Fork.sharedPrefix(donor, next, fork.history.sourceKeys), at)
        assertEquals(Fork(model)(donor, fork, next, at), at)

        // Go backwards so each mark is still there. Complete the open block a token at a time.
        for end <- marks.reverse do
          assertEquals(donor.truncate(end), end)
          for n <- Seq(1, 1, 1, 1, 7, 13) do read(other(n), s"rewound to $end")
      }

      // The donor has overwritten the fork's block and given its memory back. The other lane
      // begins within the budget and crosses it while both sequences are cutting blocks.
      Using.resource(session()) { fresh =>
        for (a, b) <- Seq(13 -> 1, 6 -> 7, 19 -> 11, 9 -> 17) do
          val parts = Seq(fresh -> Input.tokens(prompt.slice(fresh.position, fresh.position + a)), fork -> next.slice(fork.position, fork.position + b))
          val logits = model.evalTogether(parts)
          record(s"fresh at ${fresh.position}", logits(0))
          record(s"fork at ${fork.position}", logits(1))
      }
    }
    // Only the card keeps intermediate states. Alternate the two history sizes on the same model.
    if model.backend.keepsAfter then
      for (limit, start, left) <- Seq((256, 42, 1), (32, 14, 1), (256, 42, 5)) do
        Using.resource(model.newSession(limit)) { lane =>
          lane.eval(Input.tokens(prompt.take(start))): Unit
          lane.mark()
          assert(CheckStates.ready(model, limit))
          model.evalRows(Seq(lane -> Input.tokens(prompt.slice(start, start + 8))), _ => Sources.none, LogitRows(Seq(8)),
            None, () => (), retryable = true, decode = false, scheduled = false): Unit
          assertEquals(lane.truncate(start + left), start + left)
          for i <- 1 to 7 do record(s"lookup at ${start + left} plus $i", lane.eval(Input.tokens(other(1))))
          val keep = lane.position + 1
          lane.checkPair(other(2))(_ => assertEquals(lane.truncate(keep), keep))
          for i <- 1 to 4 do record(s"prediction at $keep plus $i", lane.eval(Input.tokens(other(1))))
        }
    rows.result()

  for (device, card) <- Seq("the processor" -> false, "CUDA" -> true) do
    test(s"the compact Qwen4 index preserves every logit bit through growth, rewinds and a fork on $device") {
      assume(!card || Fixtures.hasCuda, "no CUDA device")
      extended { file =>
        def backend: Backend = if card then CudaBackend() else CpuBackend()
        def run() = Using.resource(backend) { b =>
          val model = Transformer(b, file, maxBatch = 63)
          model.config.indexMemory(context).get -> passes(model)
        }
        val (full, expected) = Indexing.fullIndex.withValue(true) { run() }
        val (compact, found) = run()
        assertNotEquals(compact, full)
        assertEquals(found.map(_.where), expected.map(_.where))
        for (actual, reference) <- found.zip(expected) do
          for i <- reference.bits.indices do assertEquals(actual.bits(i), reference.bits(i), s"${actual.where}, logit $i")
      }
    }
