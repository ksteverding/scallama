package scallama.cuda.properties

import java.util.concurrent.LinkedBlockingQueue
import scallama.*
import scallama.Fixtures.ok
import scallama.backend.{CpuBackend, Span}
import scallama.cuda.{CudaError, DevPtr, DeviceMemory}
import scallama.model.{Input, SlidingWindowFixture, Transformer}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import scala.util.Try

/** The two memory regressions of `research/formal/README.md` (MemoryEdge, cure `none`), over a
  * fake driver and the real arena (no card). The engine promises at start that every cache at
  * its full size and one plain pass's scratch fit. Here a unit is one 2 MiB page or granule: two
  * caches of three pages and one unit of plain scratch make seven, the size of the driver. A
  * wide pass (lookup) needs two units of scratch. Scratch that no pass has ended on (the two
  * regressions ask for it outside `arena.pass`) only grows and is not a lender, so what a wide
  * pass grew it to stays, and a cache that grows later within the promise finds the units
  * taken.
  *
  * Each regression is a test that asserts what the promise says and is marked `.fail` (an engine
  * defect, today), and a test beside it that pins the divergence exactly: the failure is the
  * shortage of the cache's page, the scratch has kept its wide capacity, and the driver is full.
  *
  * Once a pass has ended (`arena.pass`, `afterReadback`) its scratch is idle and can be lent.
  * What it holds above what the last passes asked of it (`DeviceMemory.Late` of them) goes to
  * whatever finds no memory: the cure `shrink` of the model. Whole it goes to an allocation
  * inside a later pass, and to a cache that says it is the only sequence. A cache that grows
  * between two passes beside another sequence is lent no more than the excess and fails by
  * itself beyond it, so that the pass of the others finds what it computed with.
  */
class ScratchBudgetSuite extends munit.FunSuite:
  private val unit = 2L << 20
  private val pagesPerCache = 3

  /** The arena after the start: scratch of one unit, the first cache full, the second at one page. */
  private final class Setup:
    val driver = PagePoolTarget.Blocks(7 * unit)
    val arena  = DeviceMemory(driver)
    val scratch = arena.scratch()
    val pool = arena.pagePool
    scratch(unit): DevPtr
    val first  = Vector.fill(pagesPerCache)(pool.acquire(unit))
    var second = Vector(pool.acquire(unit))
    def growSecond(): Unit = second = second :+ pool.acquire(unit)
    def used: Long = driver.live.values.sum

  private def shortage(f: => Unit): Option[CudaError] = Try(f).failed.toOption.collect { case e: CudaError if e.outOfMemory => e }

  // ---- 1. a wide pass fails after its scratch has grown ----

  private def failedWidePass(s: Setup): Option[CudaError] =
    s.scratch(2 * unit) // the gather scratch of the widened pass grows, the first block is kept for work still queued
    shortage(s.arena.alloc(unit): Unit) // a later allocation of the pass fails: the retry begins

  test("lookup can finish the plain retry on the same budget as plain decoding") {
    SlidingWindowFixture.modelFile(37, everywhere = true, assistant = true, constantOutput = true) { file =>
      val prompt = Encoded(Input.tokens(Array.fill(4)(0)), Nil)
      val request = CompletionRequest(Prompt.Raw("aaaa"), SamplingParams.Greedy, 2, pastEnd = true)
      def answer(lookup: Boolean): (String, Seq[Int]) =
        val widths = Vector.newBuilder[Int]
        val driver = PagePoolTarget.Blocks(4 * unit)
        val arena = DeviceMemory(driver)
        val gather = arena.scratch()
        val singleRow = arena.scratch()
        val output = arena.scratch()
        val cpu = new CpuBackend():
          override def deviceMemory = Some(driver.memory)
          // The fixture's operands lie in a card arena, so a pass that may be replayed gets the card's scope.
          override private[scallama] def passScratch[A](run: => A): A = arena.trialScratch(run)
          override def attention(q: Buf, cache: KvCache, layer: Int, span: Span, heads: Int, kvHeads: Int, headDim: Int,
              scale: Float, window: Int, out: Buf, sinks: Option[Weight], cap: Option[Float]): Unit =
            // Model the Q8 multirow gather and the direct decode's separate reduction scratch.
            // Four prompt rows occupy one granule. Six visible rows need two.
            if span.n == 1 then singleRow(unit)
            else gather((span.pos0 + span.n) * (unit / 4))
            super.attention(q, cache, layer, span, heads, kvHeads, headDim, scale, window, out, sinks, cap)
          override def top(x: Buf, n: Int, width: Int, k: Int): IndexedSeq[Top] =
            // On widening, both gather blocks and the plain output occupy all four
            // granules. The wider output fails, then the direct retry needs one granule.
            widths += n
            output(n * unit, retirePrevious = true)
            super.top(x, n, width, k)
        try
          val model = Transformer(cpu, file, maxBatch = SlidingWindowFixture.batch)
          val metrics = Metrics()
          val job = Job(request, prompt, _ => (), metrics, Tokenizer.fromGguf(file))
          val inbox = new LinkedBlockingQueue[Command]
          inbox.put(Command.Generate(job))
          job.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
          val options = EngineOptions(device = Device.Cpu, contextSize = SlidingWindowFixture.context, parallel = 1)
          Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox, lookup = lookup).run()
          (job.result.join().ok.text, widths.result())
        finally
          cpu.close()
          arena.release()
      assertEquals(answer(lookup = false), ("aa", Seq(1, 1)))
      // With lookup the second pass is tried two rows wide, runs short at its output, and is done again plainly.
      assertEquals(answer(lookup = true), ("aa", Seq(1, 2, 1)))
    }
  }

  test("a plain cache growth that fits the promise still succeeds after a failed wide pass".fail) {
    val s = Setup()
    assert(failedWidePass(s).isDefined, "the wide pass did not fail where the scenario needs it to")
    s.growSecond() // the promise: scratch of one unit, both caches full
    s.growSecond()
    assertEquals(s.second.length, pagesPerCache)
  }

  test("the divergence after a failed wide pass: the wide scratch stays and the plain growth is refused") {
    val s = Setup()
    assertEquals(failedWidePass(s).map(_.outOfMemory), Some(true))
    assertEquals(s.scratch.capacity, 2 * unit) // kept, though a plain pass needs one unit
    assertEquals(s.used, 7 * unit) // one unit of the first scratch block, two of the second, three and one pages of the caches
    val refused = shortage(s.growSecond())
    assert(refused.isDefined, "the plain growth fit although the wide scratch is kept")
    assertEquals(s.second.length, 1)
  }

  // ---- 2. a wide pass succeeds and leaves its scratch behind ----

  private def successfulWidePass(s: Setup): Unit =
    s.scratch(2 * unit): Unit // grows within the free units; the pass succeeds

  test("a completed wide pass leaves room for the next KV page") {
    val s = Setup()
    try
      successfulWidePass(s)
      s.driver.synchronize()
      s.arena.afterReadback(())
      // Four leased pages and the current two-unit scratch can coexist with one more page.
      s.growSecond()
      assertEquals(s.second.length, 2)
      assert((s.first ++ s.second).forall(s.driver.live.contains))
    finally s.arena.release()
  }

  test("a completed decoder pass leaves room for the growth of the only sequence") {
    val s = Setup()
    try
      s.arena.pass(successfulWidePass(s))
      s.growSecond()
      assertEquals(s.scratch.capacity, 2 * unit)
      // The cache says that no other sequence is there: the idle operands are its own.
      s.arena.lendingIdle(alone = true)(s.growSecond())
      assertEquals(s.second.length, pagesPerCache)
      assertEquals(s.scratch.capacity, 0L)
      assert((s.first ++ s.second).forall(s.driver.live.contains))
    finally s.arena.release()
  }

  test("a cache that says it is not the only one is lent nothing that a pass of late asked for, between two passes or inside one") {
    val s = Setup()
    try
      s.arena.pass(successfulWidePass(s))
      s.growSecond()
      def beside = shortage(s.arena.lendingIdle(alone = false)(s.growSecond()))
      assert(beside.isDefined, "the growth between two passes was given the operands of the sequence beside it")
      assert(s.arena.pass(beside).isDefined, "the growth inside a pass was given the operands of the sequence beside it")
      assertEquals(s.scratch.capacity, 2 * unit)
      assertEquals(s.second.length, 2)
    finally s.arena.release()
  }

  test("a cache that grows between two passes is refused by itself, and the next pass has the operands of the last") {
    val s = Setup()
    try
      s.arena.pass(successfulWidePass(s)) // the pass of the answers that run: two units, idle once it ends
      s.growSecond() // the last free unit
      // Nothing is left but what the passes compute with: the growth is the one that fails.
      val refused = shortage(s.growSecond())
      assert(refused.isDefined, "the growth was given the operands that the next pass computes with")
      assertEquals(s.scratch.capacity, 2 * unit)
      assertEquals(s.second.length, 2)
      s.arena.pass(successfulWidePass(s)) // the same pass again, for the answers beside the cache that grew
      assert((s.first ++ s.second).forall(s.driver.live.contains))
    finally s.arena.release()
  }

  private val late = DeviceMemory.Late

  test("a cache that grows beside another is lent what the operands hold above the passes of late, and the next pass has what the last used") {
    val s = Setup()
    try
      def plainPass(): Unit = s.arena.pass(s.scratch(unit): Unit)
      s.arena.pass(successfulWidePass(s)) // one wide pass: two units, idle once it ends
      s.growSecond() // the last free unit
      // While the wide pass is among the passes of late, a sequence may compute with all of it again.
      for _ <- 1 until late do plainPass()
      assert(shortage(s.growSecond()).isDefined, "the growth was given what a pass of late computed with")
      assertEquals(s.scratch.capacity, 2 * unit)
      plainPass()
      s.growSecond() // the promise of the start: one unit of scratch and both caches full
      assertEquals(s.second.length, pagesPerCache)
      assertEquals(s.scratch.capacity, unit)
      assertEquals(s.used, 7 * unit)
      plainPass() // the answers beside the cache compute with what their last pass used
      assert((s.first ++ s.second).forall(s.driver.live.contains))
    finally s.arena.release()
  }

  test("an operand that no pass of late asked for is given back whole to a cache that grows beside another") {
    val s = Setup()
    try
      val rare = s.arena.scratch()
      s.arena.pass(rare(unit): Unit) // a pass of another kind, once
      s.growSecond() // the last free unit
      for _ <- 0 until late do s.arena.pass(s.scratch(unit): Unit)
      s.growSecond()
      assertEquals(s.second.length, pagesPerCache)
      assertEquals((rare.capacity, s.scratch.capacity), (0L, unit))
    finally s.arena.release()
  }

  test("the only sequence takes what is above the passes of late first, and keeps what its next pass computes with") {
    val s = Setup()
    try
      s.arena.pass(successfulWidePass(s))
      s.growSecond()
      for _ <- 0 until late do s.arena.pass(s.scratch(unit): Unit)
      s.arena.lendingIdle(alone = true)(s.growSecond())
      assertEquals(s.second.length, pagesPerCache)
      assertEquals(s.scratch.capacity, unit)
    finally s.arena.release()
  }

  test("an allocation inside a pass takes the operands that the pass before left idle") {
    val s = Setup()
    try
      s.arena.pass(successfulWidePass(s))
      s.arena.pass {
        s.growSecond()
        s.growSecond() // no unit is free: the pass is lent what it has not yet computed with
      }
      assertEquals(s.second.length, pagesPerCache)
      assertEquals(s.scratch.capacity, 0L)
      assert((s.first ++ s.second).forall(s.driver.live.contains))
    finally s.arena.release()
  }

  test("a decoder pass that runs out of memory returns its idle operands") {
    val s = Setup()
    try
      val refused = shortage {
        s.arena.pass {
          successfulWidePass(s)
          s.growSecond()
        }
      }
      assert(refused.isDefined)
      assertEquals(s.scratch.capacity, 0L)
      assertEquals(s.driver.live.keySet.toSet, (s.first ++ s.second).toSet)
    finally s.arena.release()
  }

  test("a plain cache growth that fits the promise still succeeds after a successful wide pass".fail) {
    val s = Setup()
    successfulWidePass(s)
    s.growSecond()
    s.growSecond()
    assertEquals(s.second.length, pagesPerCache)
  }

  test("the divergence after a successful wide pass: the wide scratch stays and the growth is refused") {
    val s = Setup()
    successfulWidePass(s)
    assertEquals(s.scratch.capacity, 2 * unit)
    assertEquals(s.used, 7 * unit) // the old unit and the two new ones are held: the driver is full
    val refused = shortage(s.growSecond())
    assert(refused.isDefined, "the growth fit although the wide scratch is kept")
    assertEquals(s.second.length, 1)
  }

  test("without a wide pass the promise holds: both caches full beside one unit of scratch fit") {
    val s = Setup()
    s.growSecond()
    s.growSecond()
    assertEquals(s.second.length, pagesPerCache)
    assertEquals(s.used, 7 * unit)
  }
