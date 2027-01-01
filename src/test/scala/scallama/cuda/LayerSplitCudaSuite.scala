package scallama.cuda

import scala.util.Using
import scallama.{argMax, CardSuite, Fixtures}
import scallama.backend.{Backend, CpuBackend, KvPages}
import scallama.model.{Input, LayerSplit, SlidingWindowFixture, Transformer}

class LayerSplitCudaSuite extends CardSuite:
  import SlidingWindowFixture.{batch, context, modelFile, tokens}

  test("a CPU prefix followed by a CUDA suffix preserves the CPU decoder's greedy answers"):
    assume(Fixtures.hasCuda, "requires CUDA")
    modelFile(3, everywhere = true, family = "llama") { file =>
      Using.Manager { use =>
        val model = LayerSplit(file, use(CpuBackend()), use(CudaBackend(exact = true)), 2, batch, context)
        model.calibrate(2, context)
        val whole = Transformer(use(CpuBackend()), file, batch)
        val split = List.fill(2)(use(model.newSession(context)))
        val reference = List.fill(2)(use(whole.newSession(context)))
        val prompts = List(Input.tokens(tokens(7, 1)), Input.tokens(tokens(4, 3)))
        (0 to 6).foldLeft(prompts) { (rows, _) =>
          val expected = whole.evalTogether(reference.zip(rows))
          val actual = model.evalTogether(split.zip(rows))
          expected.lazyZip(actual).foreach { (want, got) =>
            val error = Fixtures.relativeError(got, want)
            assert(error < 1e-4, clues(error))
            assertEquals(argMax(got), argMax(want))
          }
          actual.map(row => Array(Input.token(argMax(row)))).toList
        }: Unit
      }.get
    }

  test("the CPU reference keeps the reader's scores through a rewrite and a page change at every cut"):
    for cut <- 1 until 5 do
      SharedLayerPass.run(CpuBackend(), cut) { (got, want) =>
        assert(got.forall(_.isFinite))
        assertEquals(got.map(java.lang.Float.floatToRawIntBits).toList, want.map(java.lang.Float.floatToRawIntBits).toList, clues(cut))
      }

  test("a CUDA suffix keeps the reader's scores through a rewrite and a page change at every cut"):
    assume(Fixtures.hasCuda, "requires CUDA")
    for cut <- 1 until 5 do
      SharedLayerPass.run(CudaBackend(exact = true), cut) { (got, want) =>
        val error = Fixtures.relativeError(got, want)
        assert(error < 1e-4, clues(cut, error))
        assertEquals(argMax(got), argMax(want), clues(cut))
      }

/** The writer has already used its two-page address table when the reader
  * borrows both pages. Rewriting one row changes the table without changing
  * its length. Both sequences then grow a third page in the same pass.
  */
private[cuda] object SharedLayerPass:
  import SlidingWindowFixture.{batch, modelFile, tokens, vocab}
  private val page = KvPages.BlockSize
  val steps = (1 to 6).map(i => s"pair $i")

  def run(last: => Backend, cut: Int, mark: String => Unit = _ => ())(check: (Array[Float], Array[Float]) => Unit): Unit =
    val context = 3 * page
    modelFile(3, everywhere = true, family = "llama", trained = context) { file =>
      Using.Manager { use =>
        val split = LayerSplit(file, use(CpuBackend()), use(last), cut, batch, context)
        split.calibrate(2, context)
        val whole = Transformer(use(CpuBackend()), file, batch, positions = context)
        def slot() = use(split.newSession(context, paged = true, first = batch, cuts = false, pages = false))
        val writer = slot()
        val reader = slot()
        val a = use(whole.newSession(context))
        val b = use(whole.newSession(context))
        def pages(n: Int): Unit =
          val bytes = split.physicalKvBytes(Seq(writer, reader))
          require(bytes == n * split.cacheBytes(page), s"expected $n pages, found $bytes bytes")

        val ids = tokens(2 * page, 1)
        val prefix = Input.tokens(ids)
        mark("prefill")
        check(writer.eval(prefix), a.eval(prefix))
        b.eval(prefix)
        pages(2)
        mark("end")
        mark("borrow")
        reader.borrow(writer, prefix, prefix.length)
        pages(2)
        mark("end")
        mark("rewrite")
        val keep = prefix.length - 1
        require(writer.truncate(keep) == keep && a.truncate(keep) == keep)
        val changed = Array(Input.token((ids.last + 1) % vocab))
        check(writer.eval(changed), a.eval(changed))
        pages(3)
        mark("end")

        def together(label: String, left: Array[Input], right: Array[Input]): Unit =
          mark(label)
          val actual = split.evalTogether(Seq(writer -> left, reader -> right))
          val expected = whole.evalTogether(Seq(a -> left, b -> right))
          require(actual.length == 2 && expected.length == 2)
          actual.lazyZip(expected).foreach(check)
          pages(5)
          mark("end")
        together("extend", Input.tokens(tokens(1, 3)), Input.tokens(tokens(3, 6)))
        for (label, i) <- steps.zipWithIndex do together(label, Array(Input.token(i)), Array(Input.token(i + 1)))
      }.get
    }
