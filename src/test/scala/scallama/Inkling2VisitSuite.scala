package scallama

import scallama.model.inkling2.{Inkling2Visit, SlotState}

/** What one visit of one inkling2 layer computes against the reference dumps: layers 0, 1
  * and 2 of the tiny file, each visited over the whole batch of a prompt, land on what
  * llama.cpp dumped, and the block bookkeeping of the visits keeps the states the residual
  * mixes read — one block after layer 0's push, still one after layer 1 (not a block
  * start under the file's block size), two after layer 2.
  */
class Inkling2VisitSuite extends munit.FunSuite:

  for p <- Seq("p1", "p2", "p3") do
    test(s"layers 0, 1 and 2 of the tiny file match the llama.cpp dumps of $p"):
      Inkling2Fixtures.withTiny { (c, w) =>
        val tokens    = Inkling2Fixtures.prompt(p)
        val positions = (0 until tokens.length).toVector
        val inp       = Inkling2Fixtures.embeddings(c, w, p)

        val zero =
          Inkling2Visit.visit(c, w, 0, 0, inp, Vector.empty, positions, SlotState.empty(c), None)
        assertEquals(zero.blocks.length, 1, s"$p layer 0 did not push one block")
        Inkling2Fixtures.assertClose(s"$p block-0", zero.blocks(0), inp, 0.0)
        Inkling2Fixtures.assertClose(s"$p l_out-0", zero.cur,
          Inkling2Fixtures.split(Inkling2Fixtures.tensor(p, "l_out-0"), c.nEmbd), 1e-4)

        val one =
          Inkling2Visit.visit(c, w, 1, 1, zero.cur, zero.blocks, positions, SlotState.empty(c), None)
        assertEquals(one.blocks.length, 1, s"$p layer 1 pushed a block at a non-block start")
        Inkling2Fixtures.assertClose(s"$p l_out-1", one.cur,
          Inkling2Fixtures.split(Inkling2Fixtures.tensor(p, "l_out-1"), c.nEmbd), 1e-4)

        val two =
          Inkling2Visit.visit(c, w, 2, 2, one.cur, one.blocks, positions, SlotState.empty(c), None)
        assertEquals(two.blocks.length, 2, s"$p layer 2 did not push a second block")
        Inkling2Fixtures.assertClose(s"$p l_out-2", two.cur,
          Inkling2Fixtures.split(Inkling2Fixtures.tensor(p, "l_out-2"), c.nEmbd), 1e-4)
      }
