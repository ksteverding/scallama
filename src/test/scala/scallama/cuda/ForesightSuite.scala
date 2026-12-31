package scallama.cuda

import java.lang.foreign.Arena
import java.lang.foreign.ValueLayout.{JAVA_INT, JAVA_LONG}
import scala.util.Using
import scallama.backend.EarlyLaunches

/** What is foreseen of a pass from the passes before it: the same launches, each argument moved
  * once more by the step it moved before. (That the device then computes what the host asks
  * for is in `BackendSuite`.)
  */
class ForesightSuite extends munit.FunSuite:
  import Foresight.Program

  /** A pass of launches, each a kernel, a grid width and its arguments, whose blocks have `shared` bytes of shared memory given at the launch. */
  private def program(launches: (Long, Int, Seq[Long])*): Program = sharing(0)(launches*)
  private def sharing(shared: Int)(launches: (Long, Int, Seq[Long])*): Program =
    val made = Program()
    Using.resource(Arena.ofConfined()) { arena =>
      val values = arena.allocate(JAVA_LONG, Foresight.MaxArgs)
      for (function, grid, arguments) <- launches do
        arguments.zipWithIndex.foreach((value, a) => values.setAtIndex(JAVA_LONG, a, value))
        assert(made.add(function, grid, 1, 256, values, arguments.length, shared = shared))
    }
    made

  private def arguments(of: Program, launch: Int): Seq[Long] = of.values.slice(launch * Foresight.MaxArgs, launch * Foresight.MaxArgs + of.counts(launch)).toSeq

  test("what moved in step moves once more, what stood still stays") {
    val first    = program((7L, 4, Seq(1000L, 5L, 99L)), (8L, 2, Seq(64L)))
    val before   = program((7L, 4, Seq(1016L, 6L, 99L)), (8L, 2, Seq(64L)))
    val latest   = program((7L, 4, Seq(1032L, 7L, 99L)), (8L, 2, Seq(64L)))
    val foreseen = Program()
    assert(foreseen.follow(latest, before, first))
    assertEquals(foreseen.length, 2)
    assertEquals(arguments(foreseen, 0), Seq(1048L, 8L, 99L))
    assertEquals(arguments(foreseen, 1), Seq(64L))
    assert(foreseen.same(0, program((7L, 4, Seq(1048L, 8L, 99L))), 0))
    assert(!foreseen.same(0, program((7L, 4, Seq(1048L, 9L, 99L))), 0), "another argument")
    assert(!foreseen.same(0, program((7L, 5, Seq(1048L, 8L, 99L))), 0), "another grid")
    assert(!foreseen.same(0, program((9L, 4, Seq(1048L, 8L, 99L))), 0), "another kernel")
    assert(!foreseen.same(0, sharing(4096)((7L, 4, Seq(1048L, 8L, 99L))), 0), "other shared memory")
  }

  test("a grid that grows in step is foreseen grown") {
    val foreseen = Program()
    assert(foreseen.follow(program((7L, 6, Seq(1L))), program((7L, 5, Seq(1L))), program((7L, 4, Seq(1L)))))
    assertEquals(foreseen.shapes(0), 7)
  }

  test("nothing is foreseen from passes that are not the same launches, or do not move in step") {
    val foreseen = Program()
    val pass     = program((7L, 4, Seq(10L)), (8L, 2, Seq(64L)))
    assert(!foreseen.follow(pass, pass, program((7L, 4, Seq(10L)))), "one launch fewer")
    assert(!foreseen.follow(pass, pass, program((7L, 4, Seq(10L)), (9L, 2, Seq(64L)))), "another kernel")
    assert(!foreseen.follow(pass, pass, program((7L, 4, Seq(10L)), (8L, 2, Seq(64L, 1L)))), "another number of arguments")
    assert(!foreseen.follow(program((7L, 4, Seq(13L))), program((7L, 4, Seq(11L))), program((7L, 4, Seq(10L)))), "steps of one and of two")
    assert(!foreseen.follow(program((7L, 8, Seq(1L))), program((7L, 4, Seq(1L))), program((7L, 4, Seq(1L)))), "a grid that jumped")
    assert(!foreseen.follow(Program(), Program(), Program()), "no launches at all")
  }

  test("a pass is foreseen with what was uploaded before its launches, if that was the same each time") {
    def fed(uploads: (Long, Long)*): Program =
      val made = program((7L, 4, Seq(1L)))
      uploads.foreach((to, bytes) => assert(made.feed(to, bytes)))
      made
    val foreseen = Program()
    assert(foreseen.follow(fed((500L, 4096L)), fed((500L, 4096L)), fed((500L, 4096L))))
    assert(foreseen.fedAs(fed((500L, 4096L))))
    assert(!foreseen.fedAs(fed()), "nothing uploaded")
    assert(!foreseen.fedAs(fed((500L, 4096L), (600L, 8L))), "one upload more")
    assert(!foreseen.follow(fed((500L, 4096L)), fed((500L, 4096L)), fed((508L, 4096L))), "to another place")
    assert(!foreseen.follow(fed((500L, 4096L)), fed((500L, 8192L)), fed((500L, 4096L))), "of another length")
    assert(!foreseen.follow(fed((500L, 4096L)), fed(), fed((500L, 4096L))), "once nothing")
    val full = fed(Seq.tabulate(Foresight.MaxInputs)(i => (i.toLong, 8L))*)
    assert(!full.feed(99L, 8L), "more uploads than are written down")
    full.clear()
    assert(full.fedAs(Program()) && full.length == 0)
  }

  test("a pass of more launches than are kept is not written down to its end") {
    val made = Program()
    Using.resource(Arena.ofConfined()) { arena =>
      val values = arena.allocate(JAVA_LONG, Foresight.MaxArgs)
      assert((0 until Foresight.Capacity).forall(_ => made.add(1L, 1, 1, 32, values, 1)))
      assert(!made.add(1L, 1, 1, 32, values, 1))
    }
    assertEquals(made.length, Foresight.Capacity)
  }

  // A pass driven through the state of what is foreseen, against a driver without a device.
  private def pass(f: Foresight, at: Int, arguments: Seq[Long], first: () => Unit = () => (), gridX: Int = 1, pages: Foresight.Pages = Seq.empty,
      meanwhile: () => Unit = () => ()): Boolean =
    Using.resource(Arena.ofConfined()) { arena =>
      val values = arena.allocate(JAVA_LONG, Foresight.MaxArgs)
      f.begin("pass", Seq(at), meanwhile, pages)
      first()
      arguments.zipWithIndex.foreach { (argument, i) =>
        values.set(JAVA_LONG, 0L, argument)
        f.takes(10L + i, gridX, 1, 32, values, 1): Unit
      }
      f.end()
    }

  test("a graph can follow the device table across page changes only if no launch took the page address") {
    def table(at: Long) = CudaKvPages.Published(Vector.empty, DeviceMemory.Allocation(DevPtr(at), 8L))
    val initial = table(32L)
    for change <- Seq(initial -> 1, table(32L) -> 0, table(48L) -> 0); direct <- Seq(true, false) do
      val fake = ForesightFakeGraphs()
      Using.resource(Foresight(fake.api, fake.check, () => ())) { f =>
        def one(i: Int, mapping: (CudaKvPages.Published, Int)) =
          assert(pass(f, i, Seq(i.toLong), () => if direct then f.directPage(), pages = Seq(mapping)))
        (0 to 3).foreach(i => one(i, initial -> 0))
        assertEquals(f.counts, EarlyLaunches(1L, 0L))
        one(4, change)
        val moved = change._1.at != initial.at
        assertEquals(f.counts, EarlyLaunches(if direct || moved then 1L else 2L, 0L), clues(direct, moved))
      }
  }

  /** Three passes in step from `from`: two launches, each argument one further each time. */
  private def steps(f: Foresight, from: Int): Unit =
    (from to from + 2).foreach(at => assert(pass(f, at, Seq(100L + at, 200L + at)), s"pass at $at"))

  test("a pass is run again if the caller's work asked something of the device while the graph ran") {
    def check(work: Foresight => Unit): Unit =
      val fake  = ForesightFakeGraphs()
      val waits = java.util.concurrent.atomic.AtomicInteger()
      Using.resource(Foresight(fake.api, fake.check, () => waits.incrementAndGet(): Unit)) { f =>
        steps(f, 0)
        assert(!pass(f, 3, Seq(103L, 203L), meanwhile = () => work(f)))
        assert(waits.get > 0, "the graph has to end first")
        assertEquals(f.counts, EarlyLaunches(1L, 1L))
        steps(f, 3)
        assert(pass(f, 6, Seq(106L, 206L)))
        assertEquals(f.counts, EarlyLaunches(2L, 1L))
      }
    check(_.other())
    check(_.reads())
    check(_.memory())
  }

  test("a changed launch, an extra launch or a missing tail each invalidates the whole prediction") {
    for calls <- Seq(Seq(903L, 203L), Seq(103L, 903L), Seq(103L, 203L, 303L), Seq(103L), Seq.empty[Long]) do
      val fake = ForesightFakeGraphs()
      Using.resource(Foresight(fake.api, fake.check, () => ())) { f =>
        steps(f, 0)
        assert(!pass(f, 3, calls), clues(calls))
        val launched = if calls.isEmpty then 0L else 1L
        assertEquals(f.counts, EarlyLaunches(launched, launched), clues(calls))
        steps(f, 3)
        assert(pass(f, 6, Seq(106L, 206L)))
        assertEquals(f.counts, EarlyLaunches(launched + 1, launched))
      }
  }

  test("reading a result before the last predicted launch waits and invalidates the prediction") {
    val fake = ForesightFakeGraphs()
    val waits = java.util.concurrent.atomic.AtomicInteger()
    Using.resource(Foresight(fake.api, fake.check, () => waits.incrementAndGet(): Unit)) { f =>
      steps(f, 0)
      Using.resource(Arena.ofConfined()) { arena =>
        val values = arena.allocate(JAVA_LONG, Foresight.MaxArgs)
        f.begin("pass", Seq(3), () => ())
        values.set(JAVA_LONG, 0, 103L)
        assert(f.takes(10L, 1, 1, 32, values, 1))
        f.reads()
        assertEquals(waits.get, 1)
        values.set(JAVA_LONG, 0, 203L)
        assert(f.takes(11L, 1, 1, 32, values, 1))
        assert(!f.end())
        assertEquals(f.counts, EarlyLaunches(1L, 1L))
      }
    }
  }

  test("a memory change before the first launch of a pass foreseen keeps the graph from the device") {
    val fake = ForesightFakeGraphs()
    Using.resource(Foresight(fake.api, fake.check, () => ())) { f =>
      steps(f, 0)
      assertEquals(fake.graphs.get, 1, "three passes in step make a graph")
      pass(f, 3, Seq(103L, 203L), first = () => f.memory()): Unit
      assertEquals(fake.launches.get, 0, "the graph made of the addresses before the change was launched")
    }
  }

  test("a graph whose arguments could not all be set is not launched with those that were") {
    val fake = ForesightFakeGraphs()
    Using.resource(Foresight(fake.api, fake.check, () => ())) { f =>
      steps(f, 0)
      // The same launches elsewhere: the first node takes its new argument, the second refuses.
      fake.failSet.set(2)
      (10 to 11).foreach(at => pass(f, at, Seq(100L + at, 200L + at)): Unit)
      scala.util.Try(pass(f, 12, Seq(112L, 212L))): Unit
      assertEquals(fake.sets.get, 2, "the second node refused")
      steps(f, 0)
      assertEquals(fake.held, List(103L, 203L), "what the graph's nodes hold for the pass at 3")
    }
  }

  test("an invalid predicted grid does not fail a valid walked pass") {
    val fake = ForesightFakeGraphs()
    Using.resource(Foresight(fake.api, fake.check, () => ())) { f =>
      steps(f, 0)
      assertEquals(fake.graphs.get, 1)
      // A position gap restarts prediction while retaining the graph for the same kernels.
      for (gridX, step) <- Seq(3, 2, 1, 1).zipWithIndex do
        val at = 10 + step
        assert(pass(f, at, Seq(100L + at, 200L + at), gridX = gridX), s"pass at $at")
    }
  }

  test("a graph that fails while its launches are added is destroyed") {
    val fake = ForesightFakeGraphs()
    fake.failAdd.set(1)
    Using.resource(Foresight(fake.api, fake.check, () => ())) { f =>
      steps(f, 0)
      assertEquals(fake.nodes.get, 2, "the second launch was refused")
      assertEquals(fake.graphs.get, 0, "a graph made and not destroyed")
    }
  }

  test("the next pass is walked when graph creation returns an invalid value") {
    val fake = ForesightFakeGraphs()
    fake.createCode.set(1)
    Using.resource(Foresight(fake.api, fake.check, () => ())) { f =>
      steps(f, 0)
      assert(pass(f, 3, Seq(103L, 203L)))
      assertEquals(f.counts, EarlyLaunches(0L, 0L))
    }
  }

  test("a terminal driver error while a graph is made is not taken for a card without memory") {
    val fake = ForesightFakeGraphs()
    fake.createCode.set(700) // an illegal address: the context is lost
    Using.resource(Foresight(fake.api, fake.check, () => ())) { f =>
      (0 to 1).foreach(at => assert(pass(f, at, Seq(100L + at, 200L + at))))
      assert(intercept[CudaError](pass(f, 2, Seq(102L, 202L))).terminal)
    }
  }

  test("beforeAhead runs strictly before cuGraphLaunch, never on recording or cancelled passes") {
    val fake   = ForesightFakeGraphs()
    val events = scala.collection.mutable.ArrayBuffer.empty[String]
    Using.resource(Foresight(fake.api, fake.check, () => events.addOne("wait"): Unit)) { f =>
      def step(at: Int, arg: Long, cancelBefore: Boolean = false): Boolean =
        Using.resource(Arena.ofConfined()) { arena =>
          val values = arena.allocate(JAVA_LONG, Foresight.MaxArgs)
          f.begin("pass", Seq(at), () => events.addOne("meanwhile"): Unit, beforeAhead = () => {
            events.addOne(s"beforeAhead:launches=${fake.launches.get}")
          })
          if cancelBefore then f.memory()
          f.other()
          f.uploaded(500L, 4096L)
          values.set(JAVA_LONG, 0L, arg)
          f.takes(10L, 1, 1, 32, values, 1): Unit
          f.end()
        }
      (0 to 2).foreach(at => assert(step(at, 100L + at)))
      assertEquals(events.count(_.startsWith("beforeAhead")), 0)
      assertEquals(fake.launches.get, 0)
      events.clear()
      // Pass 3 launches ahead at uploaded(): beforeAhead runs before cuGraphLaunch (launches == 0).
      assert(step(3, 103L))
      assertEquals(events.toSeq, Seq("beforeAhead:launches=0", "meanwhile"))
      assertEquals(fake.launches.get, 1)
      events.clear()
      // Pass 4 cancels before launch via memory(): beforeAhead must not run.
      assert(step(4, 104L, cancelBefore = true))
      assertEquals(events.toSeq, Seq("meanwhile"))
      assertEquals(fake.launches.get, 1)
    }
  }

  test("a pass whose early launch is refused still does the caller's work once, and the next passes run") {
    val fake = ForesightFakeGraphs()
    val done  = java.util.concurrent.atomic.AtomicInteger()
    val waits = java.util.concurrent.atomic.AtomicInteger()
    Using.resource(Foresight(fake.api, fake.check, () => waits.incrementAndGet(): Unit)) { f =>
      steps(f, 0)
      fake.launchCode.set(1)
      Using.resource(Arena.ofConfined()) { arena =>
        val values = arena.allocate(JAVA_LONG, Foresight.MaxArgs)
        values.set(JAVA_LONG, 0L, 103L)
        f.begin("pass", Seq(3), () => done.incrementAndGet(): Unit)
        intercept[Exception](f.takes(10L, 1, 1, 32, values, 1))
        assertEquals(done.get, 0, "the device was given nothing yet")
        assert(!f.abandon(), "nothing ran early")
      }
      assertEquals((done.get, waits.get, f.counts), (1, 0, EarlyLaunches(0L, 0L)))
      fake.launchCode.set(0)
      steps(f, 3)
      assert(pass(f, 6, Seq(106L, 206L)))
      assertEquals(f.counts, EarlyLaunches(1L, 0L))
    }
  }

  test("abandon reports whether an ahead-of-host graph had already launched") {
    val fake  = ForesightFakeGraphs()
    val waits = java.util.concurrent.atomic.AtomicInteger()
    Using.resource(Foresight(fake.api, fake.check, () => waits.incrementAndGet(): Unit)) { f =>
      steps(f, 0)
      // Abandoned before launch: returns false, zero waits.
      f.begin("pass", Seq(3), () => ())
      assert(!f.abandon())
      assertEquals(waits.get, 0)
      // Re-arm, launch ahead on first takes(), then miss and abandon (Repeat path): returns true and waits.
      steps(f, 4)
      Using.resource(Arena.ofConfined()) { arena =>
        val values = arena.allocate(JAVA_LONG, Foresight.MaxArgs)
        f.begin("pass", Seq(7), () => ())
        values.set(JAVA_LONG, 0L, 999L)
        assert(f.takes(10L, 1, 1, 32, values, 1))
        intercept[Foresight.Repeat](f.decides())
        assert(f.abandon())
        assertEquals(waits.get, 1)
      }
    }
  }

  test("parallel marks fork-join dependencies in the built graph and rebuilds if grouping changes") {
    val fake = ForesightFakeGraphs()
    Using.resource(Foresight(fake.api, fake.check, () => ())) { f =>
      def runPass(at: Int, grouped: Boolean): Boolean =
        Using.resource(Arena.ofConfined()) { arena =>
          val values = arena.allocate(JAVA_LONG, Foresight.MaxArgs)
          def emit(fn: Long, arg: Long): Unit =
            values.set(JAVA_LONG, 0L, arg)
            f.takes(fn, 1, 1, 32, values, 1): Unit
          f.begin("pass", Seq(at), () => ())
          emit(10L, 100L + at)
          if grouped then f.parallel { emit(11L, 200L + at); emit(12L, 300L + at); emit(13L, 400L + at) }
          else { emit(11L, 200L + at); emit(12L, 300L + at); emit(13L, 400L + at) }
          emit(14L, 500L + at)
          f.end()
        }
      (0 to 2).foreach(at => assert(runPass(at, grouped = true)))
      // Nodes 100..104: 100 -> {}, 101 -> {100}, 102 -> {100}, 103 -> {100}, 104 -> {101, 102, 103}.
      assertEquals(fake.depsOf, List(Nil, List(100L), List(100L), List(100L), List(101L, 102L, 103L)))
      assert(runPass(3, grouped = true))
      assertEquals(f.counts, EarlyLaunches(1L, 0L))
      // Changing grouping on the next pass misses and rebuilds with serial chain dependencies.
      assert(!runPass(4, grouped = false))
      (4 to 6).foreach(at => assert(runPass(at, grouped = false)))
      assertEquals(fake.depsOf, List(Nil, List(105L), List(106L), List(107L), List(108L)))
    }
  }

/** The driver's calls for graphs without a device. Handles are numbers; what each node of the
  * graph made last holds as its first argument is kept, as the device would hold it.
  */
final class ForesightFakeGraphs:
  import java.lang.foreign.MemorySegment
  import java.lang.foreign.ValueLayout.ADDRESS
  val graphs     = java.util.concurrent.atomic.AtomicInteger()   // made and not destroyed
  val nodes      = java.util.concurrent.atomic.AtomicInteger()   // additions asked for
  val sets       = java.util.concurrent.atomic.AtomicInteger()   // argument updates asked for
  val launches   = java.util.concurrent.atomic.AtomicInteger()
  val createCode = java.util.concurrent.atomic.AtomicInteger()   // what cuGraphCreate returns
  val failAdd    = java.util.concurrent.atomic.AtomicInteger(-1) // the addition that runs out of memory
  val launchCode = java.util.concurrent.atomic.AtomicInteger()   // what cuGraphLaunch returns
  val failSet    = java.util.concurrent.atomic.AtomicInteger(-1) // the update, counted from 1, that is refused
  private val installed = scala.collection.concurrent.TrieMap.empty[Long, Long]
  private val order     = scala.collection.concurrent.TrieMap.empty[Int, Long]
  private val edges     = scala.collection.concurrent.TrieMap.empty[Int, List[Long]]

  /** What the nodes of the graph made last hold, in their order. */
  def held: List[Long] = order.toList.sortBy(_._1).map((_, node) => installed(node))

  /** Dependency node handles recorded for each node of the graph made last, in order. */
  def depsOf: List[List[Long]] = edges.toList.sortBy(_._1).map(_._2)

  def check(call: String, code: Int): Unit =
    if code != 0 then throw CudaError(s"$call failed ($code)", outOfMemory = code == 2, terminal = code == 700)

  private def first(params: MemorySegment): Long =
    params.get(ADDRESS, 40L).reinterpret(8L).get(ADDRESS, 0L).reinterpret(8L).get(JAVA_LONG, 0L)

  private def emptyGrid(params: MemorySegment): Boolean = params.get(JAVA_INT, 8L) == 0

  def create(out: MemorySegment, flags: Int): Int =
    if createCode.get != 0 then createCode.get
    else
      graphs.incrementAndGet(): Unit
      order.clear()
      edges.clear()
      out.set(ADDRESS, 0L, MemorySegment.ofAddress(1L))
      0

  def addKernel(out: MemorySegment, graph: MemorySegment, dependencies: MemorySegment, count: Long, params: MemorySegment): Int =
    val index = nodes.getAndIncrement()
    if index == failAdd.get then 2
    else if emptyGrid(params) then 1
    else
      installed(100L + index) = first(params)
      val slot = order.size
      order(slot) = 100L + index
      val depList = if count == 0L then Nil else
        val seg = dependencies.reinterpret(count * ADDRESS.byteSize())
        List.tabulate(count.toInt)(i => seg.getAtIndex(ADDRESS, i).address)
      edges(slot) = depList
      out.set(ADDRESS, 0L, MemorySegment.ofAddress(100L + index))
      0

  def instantiate(out: MemorySegment, graph: MemorySegment, flags: Long): Int =
    out.set(ADDRESS, 0L, MemorySegment.ofAddress(2L))
    0

  def launch(exec: MemorySegment, stream: MemorySegment): Int =
    launches.incrementAndGet(): Unit
    launchCode.get

  def setParams(exec: MemorySegment, node: MemorySegment, params: MemorySegment): Int =
    if sets.incrementAndGet() == failSet.get || emptyGrid(params) then 1
    else
      installed(node.address) = first(params)
      0

  def execDestroy(exec: MemorySegment): Int = 0

  def graphDestroy(graph: MemorySegment): Int =
    graphs.decrementAndGet(): Unit
    0

  /** The calls as the driver's handles are typed (`Driver`'s graph calls). */
  def api: Foresight.Api =
    val lookup = java.lang.invoke.MethodHandles.lookup()
    val segment = classOf[MemorySegment]
    def handle(name: String, parameters: Class[?]*): java.lang.invoke.MethodHandle =
      lookup.findVirtual(classOf[ForesightFakeGraphs], name, java.lang.invoke.MethodType.methodType(classOf[Int], parameters.toArray)).bindTo(this)
    Foresight.Api(
      handle("create", segment, classOf[Int]), handle("addKernel", segment, segment, segment, classOf[Long], segment),
      handle("instantiate", segment, segment, classOf[Long]), handle("launch", segment, segment),
      handle("setParams", segment, segment, segment), handle("execDestroy", segment), handle("graphDestroy", segment),
    )
