package scallama.model

import scala.concurrent.duration.*
import scala.util.Using
import scallama.{CardSuite, Fixtures}
import scallama.cuda.CudaBackend
import scallama.gguf.GgufFile

/** What `--exact` promises of a card for models with recurrent state: the logits behind a prompt are the same to the
  * bit however its rows came to the card, in one pass, in pieces, or beside other sequences. Before that the card has
  * to give the same for the same pass twice. One that does not fails here by that name, so that no copy and no cut is
  * blamed for it: a rented RTX 4090 computed a product of 8-bit weights in a thousand million differently, in the
  * engine's kernels and in `tools/rent/card-repeats.cu` alike, and any line here can then be the one that fails.
  */
class ExactPassesSuite extends CardSuite:
  override val cardLimit = 5.minutes

  private val vocabulary = Array(21003, 220, 18, 25, 1654, 13159, 4560, 22561, 8028, 6561, 54517, 3712, 13759, 14367, 2981, 13245, 6321, 12050, 3136, 32469)
  private def ids(n: Int, seed: Int): Array[Int] =
    val random = new java.util.Random(seed)
    Array.fill(n)(vocabulary(random.nextInt(vocabulary.length)))
  private def one(token: Int) = Array(Input.token(token))
  private def same(a: Array[Float], b: Array[Float]) = java.util.Arrays.equals(a, b)

  for name <- Seq("qwen3.5:0.8b", "lfm3:1.7b") do test(s"$name with exact products gives the same logits for a prompt read again, in pieces and beside others") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val path = ModelStore.resolve(name).toOption
    assume(path.isDefined, s"model $name is not available locally")
    Using.resource(GgufFile.open(path.get)) { file =>
      Using.resource(CudaBackend(exact = true)) { device =>
        val model  = Transformer(device, file)
        val prompt = ids(1100, 3)
        /** The logits behind the prompt, read in passes that end at `cuts`. */
        def read(cuts: Int*): Array[Float] = Using.resource(model.newSession(4096)) { session =>
          val edges = 0 +: cuts :+ prompt.length
          edges.zip(edges.tail).map((from, until) => session.eval(Input.tokens(prompt.slice(from, until))).clone()).last
        }
        val whole = read()
        for again <- 1 to 3 do
          assert(same(read(), whole), s"reading $again of the same prompt in the same pass differs from the first: this card does not repeat itself (tools/rent/card-repeats.cu checks it without the engine)")
        for cuts <- Seq(Seq(1), Seq(9), Seq(640), Seq(1099), Seq(300, 700)) do
          assert(same(read(cuts*), whole), s"cut at ${cuts.mkString(" and ")}")

        // Three sequences read their prompts in one pass and go on in passes of a row each, against each alone.
        val prompts = Seq(200 -> 11, 300 -> 12, 250 -> 13).map((rows, seed) => ids(rows, seed))
        val steps   = ids(6, 5)
        val alone   = prompts.map { p =>
          Using.resource(model.newSession(4096))(s => s.eval(Input.tokens(p)).clone() +: steps.toSeq.map(t => s.eval(one(t)).clone()))
        }
        val sessions = prompts.map(_ => model.newSession(4096))
        val together = model.evalTogether(sessions.zip(prompts).map((s, p) => s -> Input.tokens(p))).map(_.clone()) +:
          steps.toSeq.map(t => model.evalTogether(sessions.map(_ -> one(t))).map(_.clone()))
        sessions.foreach(_.close())
        for i <- prompts.indices; k <- together.indices do assert(same(together(k)(i), alone(i)(k)), s"sequence $i beside two others, pass $k")

        // One goes on a row at a time while another reads its prompt beside it, 64 rows a pass.
        Using.resources(model.newSession(4096), model.newSession(4096)) { (writer, reader) =>
          writer.eval(Input.tokens(prompts(0))): Unit
          val mixed = steps.toSeq.zip(prompts(1).grouped(64).toSeq).map { (token, piece) =>
            model.evalTogether(Seq(writer -> one(token), reader -> Input.tokens(piece))).map(_.clone())
          }
          for (pass, k) <- mixed.zipWithIndex do assert(same(pass(0), alone(0)(k + 1)), s"row $k of a sequence that goes on beside a prompt")
          assert(same(mixed.last(1), alone(1).head), "a prompt read beside a sequence that goes on")
        }
      }
    }
  }
