package scallama.properties

import scallama.DenseLoading
import scallama.backend.MemoryFault
import scallama.cuda.CudaError
import scallama.model.{Input, SlidingWindowFixture, Sources, Transformer, VerificationShortage}

/** What a verification that fails costs the rewind reachability of its session
  * (PROPERTIES-DESIGN, expected failure 3), through the real `evalTogetherEach` retry path. The
  * fixture model has windows of 3 and a write-ahead of 4, so its rings hold 6 rows. The failure
  * is injected during the widened pass, from the first upload to the readback after all stores.
  */
class EarlyFailureSuite extends munit.FunSuite:
  import SlidingWindowFixture.*

  test("terminal fault recovery finds a suppressed fault behind a cause cycle") {
    val outer = IllegalStateException("startup failed")
    val cause = IllegalStateException("preparation failed")
    val terminal = CudaError.driver("cuCtxSynchronize", "CUDA_ERROR_ILLEGAL_ADDRESS", 700)
    outer.initCause(cause)
    cause.initCause(outer)
    outer.addSuppressed(terminal)
    def findsTerminal(result: => Option[Throwable]): Boolean =
      try result.exists(_ eq terminal)
      catch case _: StackOverflowError => false
    val cuda = findsTerminal(CudaError.Terminal.unapply(outer))
    val backend = findsTerminal(MemoryFault.Terminal.unapply(outer))
    assert(cuda && backend, s"reachable terminal fault found by CUDA: $cuda, by backend: $backend")
    assert(intercept[IllegalStateException](DenseLoading.opening(None)(throw outer)) eq outer)
  }

  /** The reachability of every cut of a session that has failed a pass of `width` rows at `phase` and taken one plain step. */
  private def after(length: Int, width: Int, phase: PassFault): (IndexedSeq[Int], IndexedSeq[Int], Array[Float], Array[Float]) =
    modelFile(45, trained = context) { file =>
      val tap   = PassBackend()
      val model = Transformer(tap, file, maxBatch = batch)
      val inputs = Input.tokens(Array.fill(width)(3))
      def session() =
        val s = model.newSession(context)
        s.eval(Input.tokens(tokens(length, 1))): Unit
        s
      val plain  = session()
      val failed = session()
      plain.eval(Input.tokens(Array(3))): Unit
      tap.armed = Some(phase)
      intercept[VerificationShortage] {
        model.evalTogetherEach(Seq((failed, inputs)), Sources.none, Seq(width), None, () => (), retryable = true)
      }
      assertEquals(tap.fired, Some(phase))
      failed.eval(Input.tokens(Array(3))): Unit
      assertEquals(failed.position, plain.position)
      val next = Input.tokens(Array(5))
      ((0 to plain.position).map(plain.history.reachable), (0 to failed.position).map(failed.history.reachable), plain.eval(next).clone(), failed.eval(next).clone())
    }

  test("a failed wide pass never makes more of the history reachable than the plain step does") {
    for length <- 7 to 20; width <- 2 to batch; phase <- PassFault.perSlot do
      val (plain, failed, _, _) = after(length, width, phase)
      assert(failed.lazyZip(plain).forall(_ <= _), s"$phase, length $length, width $width: plain $plain, failed $failed")
  }

  test("the next logits after a failed wide pass and a plain step are those of the plain twin") {
    for length <- Seq(7, 10, 13); width <- Seq(2, 4); phase <- PassFault.perSlot do
      val (_, _, plainLogits, failedLogits) = after(length, width, phase)
      assert(plainLogits.sameElements(failedLogits), s"$phase, length $length, width $width")
  }

  test("a failure after every row was stored legitimately loses the rows it overwrote (a control the mend must keep)") {
    // Four rows stored in rings of 6 at 10 rows: positions 4 to 7 are gone, so a cut to 7 (which needs 5 and 6) cannot resume, whatever mends the early case.
    val (plain, failed, _, _) = after(10, 4, PassFault.Readback)
    assertEquals(plain(7), 7)
    assertEquals(failed(7), 0)
  }

  test("a failure before any store leaves the floor where the plain twin has it (G22-002)") {
    // Window 3, rings of 6, 10 committed rows, a pass of 4 rows that stores nothing: both the plain twin and the
    // failed session can be cut to 7, since no ring row was overwritten.
    val (plain, failed, _, _) = after(10, 4, PassFault.StoreKeysValues)
    assertEquals((plain(7), plain(9), plain(10)), (7, 9, 10))
    assertEquals((failed(7), failed(9), failed(10)), (7, 9, 10))
  }

  // Window 3, rings of 6 rows, 10 committed rows; fail a pass of 4 rows before any store of a key row, take one plain
  // step, cut back to 7: the failed session resumes where the plain twin does, since its rows were never overwritten.
  test("a verification that fails before any key row is stored leaves the reachability of the plain step") {
    for length <- 7 to 20; width <- 2 to batch do
      val (plain, failed, _, _) = after(length, width, PassFault.StoreKeysValues)
      assertEquals(failed, plain, s"length $length, width $width")
  }
