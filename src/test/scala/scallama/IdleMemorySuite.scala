package scallama

import scallama.backend.{CpuBackend, KvLayout, KvParking, LendingBenefit, Spilled}
import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import scallama.model.{Input, ParkedRows, SlidingWindowFixture, Transformer}
import scala.collection.mutable
import scala.util.Using

/** When a sequence that nobody continues gives its memory to experts. */
class IdleMemorySuite extends munit.FunSuite:
  private val row = 5L * SlidingWindowFixture.headDim * 2 * 4 // bytes of a position in the cache of the fixture

  /** Experts save 10 ns a row by any memory, and the rows of 30 positions take 50 ns each way. */
  private final class Lends(worth: Boolean = true) extends CpuBackend:
    val asked = mutable.ArrayBuffer.empty[Int]
    override private[scallama] def lendingWorth(bytes: Long) = Option.when(worth)(LendingBenefit(10.0, 50.0 / (30 * row)))
    // The host has no room for the copy.
    override private[scallama] def stowKv(cache: KvCache, rows: Int): Option[Spilled[KvLayout, KvCache]] =
      asked += rows
      None

  private def withIdle(backend: Lends, rate: Double = 1e8)(check: (Int => Unit, () => Seq[Int]) => Unit): Unit =
    SlidingWindowFixture.modelFile(44, everywhere = true, trained = 2048) { file =>
      Using.resource(backend) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 64)
        val sessions = Vector.fill(2)(model.newSession(2048))
        sessions(0).eval(Input.tokens(SlidingWindowFixture.tokens(30, 0))): Unit
        val memory = IdleMemory[model.type](model, shared = false)()
        // Thirty rows are read again in 300 ns, where nothing else is said.
        check(rows => memory.passed(sessions.take(1), rows, 1000, Some(rate)), () => sessions.map(_.position))
      }
    }

  test("an idle sequence keeps its memory until experts lost the time that giving it up costs, and its text where there is no room for a copy") {
    val backend = Lends()
    withIdle(backend) { (pass, positions) =>
      (1 to 9).foreach(_ => pass(1))
      assertEquals((backend.asked.toSeq, positions()), (Seq.empty[Int], Seq(30, 0)))
      pass(1)
      assertEquals((backend.asked.toSeq, positions()), (Seq(30), Seq(30, 0)))
      // Several rows lose by it at once.
      pass(19)
      assertEquals(positions(), Seq(30, 0))
      pass(1)
      assertEquals(positions(), Seq(0, 0))
    }
  }

  /** Pages of caches on the processor go to host memory for `room` of them, in no time that is taken. A row saves
    * experts 100 ns, and as long as no copy was timed a page takes 1,000 ns each way.
    */
  private final class Parks(room: Int) extends CpuBackend:
    var (out, in) = (Vector.empty[Int], Vector.empty[Int])
    override private[scallama] def lendingWorth(bytes: Long) = Some(LendingBenefit(100.0, 1000.0 / (ParkedStore.Rows * row)))
    override def kvParking(widths: Seq[Int], budget: Option[Long]): Either[String, KvParking[KvCache]] = Right(new KvParking[KvCache]:
      type Page = Int
      private var taken = 0
      val (pageBytes, budget) = (1L, 100L)
      def allocate(): Option[Int] = Option.when(taken < room) { taken += 1; taken }
      def free(page: Int): Unit = ()
      def short: Long = 0L
      def out(cache: KvCache, page: Int, to: Int): Unit = Parks.this.out :+= page
      def in(cache: KvCache, page: Int, from: Int): Unit = Parks.this.in :+= page)

  /** An idle sequence of 300 positions in shared pages, of which nothing said that it is a conversation, and what is
    * parked and still held after each pass of ten rows beside it that takes `nanos`.
    */
  private def shared(backend: Parks, nanos: Long, rate: Double)(check: (Parking[?], () => (Int, Int)) => Unit)(turn: (Int => Option[Int]) => Unit = _ => ()): Unit =
    SlidingWindowFixture.modelFile(44, everywhere = true, trained = 2048, assistant = true) { file =>
      Using.resource(backend) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 64)
        val session = model.newSession(2048, paged = true, first = 2048, cuts = false, pages = false)
        val text = Input.tokens(SlidingWindowFixture.tokens(300, 0))
        text.grouped(64).foreach(part => session.eval(part): Unit)
        val via = model.backend.kvParking(model.config.kvWidths.toIndexedSeq, None).fold(fail(_), identity)
        val store = new PageParking[model.type](ParkedRows[model.type](model)(via), "test", returns = Some(Parking.Returns))
        val memory = IdleMemory[model.type](model, shared = true)(Some(store.idle))
        check(store, () => { memory.passed(Seq(session), 10, nanos, Some(rate)); (backend.out.size, session.position) })
        // Its next turn.
        turn(more => {
          val request = CompletionRequest(Prompt.Raw(""), scallama.sampling.SamplingParams.Greedy, 1, pastEnd = true)
          val prompt = text ++ Input.tokens(SlidingWindowFixture.tokens(more, 1))
          val job = Job(request, Encoded(prompt, Nil), _ => (), Metrics(), scallama.tokenizer.Tokenizer.fromGguf(file))
          store.bringBack(session, Command.Generate(job), "", 0, Parking.RestoreLimit.All)
        })
        session.release()
      }
    }

  test("an idle sequence in shared pages goes to the parked store a page at a time, though it never came back, and its next turn finds it") {
    val backend = Parks(room = 100)
    // Four whole pages take 8,000 ns there and back, a pass costs experts 1,000 and pays for half a page's copy.
    shared(backend, nanos = 10000, rate = 1e6) { (_, pass) =>
      val seen = (1 to 15).map(_ => pass())
      assertEquals(seen.take(8).distinct, Seq((0, 300)))
      assertEquals(seen.drop(8), Seq((1, 300), (1, 300), (2, 300), (2, 300), (3, 300), (3, 300), (4, 0)))
    } { next =>
      assertEquals((next(20), backend.in), (Some(256), Vector(0, 1, 2, 3)))
    }
  }

  test("a conversation that experts took the memory of while another was answered goes on from the parked store") {
    val backend = Parks(room = 100)
    SlidingWindowFixture.modelFile(44, everywhere = true, trained = 2048, assistant = true) { file =>
      Using.resource(backend) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 64)
        val (metrics, inbox) = (Metrics(), LinkedBlockingQueue[Command]())
        val tokenizer = scallama.tokenizer.Tokenizer.fromGguf(file)
        def ask(text: Array[Int], count: Int) =
          val request = CompletionRequest(Prompt.Raw(""), scallama.sampling.SamplingParams.Greedy, count, pastEnd = true)
          Job(request, Encoded(Input.tokens(text), Nil), _ => (), metrics, tokenizer)
        val text = SlidingWindowFixture.tokens(200, 0)
        val (first, other, next) = (ask(text, 1), ask(SlidingWindowFixture.tokens(30, 1), 200), ask(text ++ SlidingWindowFixture.tokens(20, 2), 1))
        Seq(first, other).foreach(j => inbox.put(Command.Generate(j)))
        other.result.thenRun(() => inbox.put(Command.Generate(next)))
        next.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        Scheduler(model, None, None, None, None, EngineOptions(contextSize = 2048, parallel = 2, parkedBytes = Some(100L)), true, metrics, Set.empty, inbox).run()
        assertEquals(Seq(first, other, next).map(_.result.join().map(_.completionTokens)), Seq(1, 200, 1).map(Right(_)))
        assertEquals((backend.out, backend.in, next.cached), (Vector(0, 1, 2), Vector(0, 1, 2), 3 * ParkedStore.Rows))
      }
    }
  }

  test("where the host has no memory for its pages an idle sequence stays until reading it again would have cost no more") {
    val backend = Parks(room = 2)
    shared(backend, nanos = 40000, rate = 1.5e7) { (_, pass) =>
      val seen = (1 to 20).map(_ => pass())
      assertEquals(seen(7), (2, 300))
      assertEquals(seen(18), (2, 300))
      assertEquals(seen(19), (2, 0))
    }()
  }

  test("where the store's price rule says that reading is quicker, an idle sequence is not copied") {
    val backend = Parks(room = 100)
    shared(backend, nanos = 40000, rate = 1.5e7) { (store, pass) =>
      store.times.read.took(1, 0.001)
      store.times.out.took(1, 1.0)
      val seen = (1 to 20).map(_ => pass())
      assertEquals(seen.take(19).distinct, Seq((0, 300)))
      assertEquals(seen(19), (0, 0))
    }()
  }

  test("a pass of many rows counts for no more than bringing the bytes of experts once") {
    val backend = Lends()
    // Reading the thirty rows again takes 5,000 ns, all of the 512-position cache as experts 853.
    withIdle(backend, rate = 6e6) { (pass, positions) =>
      (1 to 5).foreach(_ => pass(1000000))
      assertEquals((backend.asked.toSeq, positions()), (Seq.fill(5)(30), Seq(30, 0)))
      pass(1000000)
      assertEquals(positions(), Seq(0, 0))
    }
  }

  test("a shortage takes the slot of an idle sequence that has a cache, not of one whose rows wait in host memory") {
    var reclaim = Option.empty[() => Boolean]
    var away = 0
    var dropped = false
    val backend = new CpuBackend:
      override private[scallama] def lendingWorth(bytes: Long) = Some(LendingBenefit(1e9, 1e-9))
      override def onKvShortage(giveBack: () => Boolean, last: Boolean): Unit = if !last then reclaim = Some(giveBack)
      override private[scallama] def stowKv(cache: KvCache, rows: Int): Option[Spilled[KvLayout, KvCache]] =
        away += 1
        Some(new Spilled[KvLayout, KvCache]:
          def bytes = 1000L
          def back(size: KvLayout) = fail("the shortage brought a cache back")
          def close() = dropped = true)
    SlidingWindowFixture.modelFile(44, everywhere = true, trained = 2048, assistant = true) { file =>
      Using.resource(backend) { b =>
        val model = Transformer(b, file, maxBatch = 64)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val tokenizer = scallama.tokenizer.Tokenizer.fromGguf(file)
        def ask(size: Int, count: Int) =
          val request = CompletionRequest(Prompt.Raw(""), scallama.sampling.SamplingParams.Greedy, count, pastEnd = true)
          Job(request, Encoded(Input.tokens(SlidingWindowFixture.tokens(size, size)), Nil), _ => (), metrics, tokenizer)
        // The short one ends first and leaves its rows to the host while the other goes on.
        val (short, long) = (ask(5, 1), ask(30, 12))
        val checked = CompletableFuture[Either[Rejection, Unit]]
        val shortage = Command.BetweenPasses(() => {
          assertEquals((away, metrics.occupancy.slotsCreated, metrics.occupancy.stowedBytes), (1, 2, 1000L))
          assert(reclaim.get() && !dropped, "no slot was given back, or that of the sequence whose rows are on the host")
          assert(!reclaim.get(), "the last slot was given back")
        }, checked)
        Seq(short, long).foreach(j => inbox.put(Command.Generate(j)))
        CompletableFuture.allOf(short.result, long.result).thenRun(() => { inbox.put(shortage); inbox.put(Command.Shutdown) }): Unit
        val scheduler = Scheduler(model, None, None, None, None, EngineOptions(device = Device.Cpu, contextSize = 2048, parallel = 2),
          false, metrics, Set.empty, inbox)
        scheduler.run()
        assertEquals(checked.join(), Right(()))
      }
    }
  }

  test("where experts do not use the memory of sequences nothing is given up") {
    val backend = Lends(worth = false)
    withIdle(backend) { (pass, positions) =>
      (1 to 100).foreach(_ => pass(8))
      assertEquals((backend.asked.toSeq, positions()), (Seq.empty[Int], Seq(30, 0)))
    }
  }
