package scallama

import java.io.ByteArrayOutputStream
import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue, TimeUnit}
import scala.collection.mutable.ArrayBuffer
import scala.util.Using
import scallama.backend.{CpuBackend, KvParking}
import scallama.model.{Input, ParkedRows, SlidingWindowFixture, Transformer}

class PageParkingSuite extends munit.FunSuite:
  import ParkedStore.Rows

  /** The sequence of copies matters even when the second one fails. */
  private final class Copies[C] extends KvParking[C]:
    type Page = Int
    val pageBytes = 16L
    val budget = 4 * pageBytes
    val events = ArrayBuffer.empty[String]
    var failAt = Option.empty[String]
    private var allocated = 0

    def record(event: String): Unit =
      events += event
      if failAt.contains(event) then throw IllegalStateException(event)

    def allocate(): Option[Int] =
      allocated += 1
      record(s"allocate $allocated")
      Some(allocated)

    var short = 0L
    def free(page: Int): Unit = record(s"free $page")
    def out(cache: C, page: Int, to: Int): Unit = record(s"out $page to $to")
    def in(cache: C, page: Int, from: Int): Unit = record(s"in $page from $from")

  private final class Conversation(val model: Transformer):
    val copies = Copies[model.backend.KvCache]()
    private val rows = ParkedRows[model.type](model)(copies)
    val parking = PageParking[model.type](rows, "model", beginsAnew = _ => copies.record("begin"))
    val text = Input.tokens(SlidingWindowFixture.tokens(3 * Rows + 1, 2))
    parking.arrives("", text.take(Rows))
    parking.arrives("", text)
    val slot = model.newSession(4 * Rows, paged = true, first = 4 * Rows, cuts = false, pages = false)
    slot.eval(text): Unit

  private def conversation(check: Conversation => Unit): Unit = withBackend(CpuBackend())(check)

  private def withBackend(backend: => CpuBackend)(check: Conversation => Unit): Unit =
    SlidingWindowFixture.modelFile(44, everywhere = true, trained = 4 * Rows) { file =>
      Using.resource(backend) { cpu =>
        val chat = Conversation(Transformer(cpu, file, maxBatch = Rows))
        try check(chat) finally chat.slot.close()
      }
    }

  test("a failed write keeps the first page and the spare until close, which stops at the first failed free") {
    conversation { chat =>
      import chat.{copies, parking, slot}
      copies.failAt = Some("out 1 to 2")
      val errors = ByteArrayOutputStream()
      Console.withErr(errors)(parking.park(slot))
      assertEquals(errors.toString, "a conversation was not parked: out 1 to 2" + System.lineSeparator())
      assertEquals(copies.events.toList, List("allocate 1", "out 0 to 1", "allocate 2", "out 1 to 2"))
      assertEquals(parking.use.pages, 1L)
      assertEquals(parking.use.bytes, 2 * copies.pageBytes)
      copies.failAt = Some("free 2")
      assertEquals(intercept[IllegalStateException](parking.close()).getMessage, "free 2")
      assertEquals(parking.use.bytes, copies.pageBytes)
      parking.close()
      assertEquals(copies.events.takeRight(2).toList, List("free 2", "free 1"))
      assertEquals(parking.use.bytes, 0L)
    }
  }

  test("a failed restore keeps the slot's first page and counts no hit, including when resuming a paused request") {
    conversation { chat =>
      import chat.*
      parking.park(slot)
      assertEquals(slot.truncate(Rows), Rows)
      val keptBytes = model.physicalKvBytes(Seq(slot))
      assert(keptBytes > 0)
      // The slot must drop a different continuation before it can restore whole pages.
      slot.eval(Array(Input.token(0))): Unit
      assertEquals(slot.position, Rows + 1)
      assertEquals(slot.commonPrefix(text), Rows)
      copies.events.clear()
      copies.failAt = Some("in 2 from 3")
      val errors = ByteArrayOutputStream()
      val command = Command.Probe(Encoded(text, Nil), 1, CompletableFuture())
      Console.withErr(errors) {
        assertEquals(parking.bringBack(slot, command, "", kept = Rows, take = Parking.Take.All), Some(Rows))
        assertEquals(slot.position, Rows)
        assertEquals(model.physicalKvBytes(Seq(slot)), keptBytes)
        parking.returns(slot, text)
        assertEquals(slot.position, Rows)
        assertEquals(model.physicalKvBytes(Seq(slot)), keptBytes)
      }
      assertEquals(errors.toString, List(
        "a parked conversation was not brought back: in 2 from 3",
        "the pages of a request that was put aside were not brought back: in 2 from 3").map(_ + System.lineSeparator()).mkString)
      assertEquals(copies.events.toList, List("begin", "in 1 from 2", "in 2 from 3", "in 1 from 2", "in 2 from 3"))
      assertEquals(parking.use.lookups, 1L)
      assertEquals(parking.use.hits, 0L)
      copies.failAt = None
      assertEquals(parking.bringBack(slot, command, "", kept = Rows, take = Parking.Take.All), Some(3 * Rows))
      assertEquals(slot.commonPrefix(text), 3 * Rows)
      assertEquals(parking.use.restored, 2L * Rows)
      parking.close()
      assertEquals(copies.events.takeRight(3).toList, List("free 3", "free 2", "free 1"))
    }
  }

  test("a failed release after the history advances rolls back both the history and the reserved pages") {
    final class FailedRelease extends CpuBackend():
      var restoring = Option.empty[Conversation]

      override def prepareKvAppend(cache: KvCache, from: Int, until: Int, optional: Boolean): Unit =
        super.prepareKvAppend(cache, from, until, optional)
        // The third page disappears while the slot makes room for all three.
        restoring.foreach(_.parking.relieve())

      override def truncateKv(cache: KvCache, keep: Int): Unit =
        super.truncateKv(cache, keep)
        if keep == 2 * Rows then restoring.foreach { chat =>
          restoring = None
          throw IllegalStateException(s"release at ${chat.slot.position}")
        }

    val cpu = FailedRelease()
    withBackend(cpu) { chat =>
      import chat.*
      parking.park(slot)
      assertEquals(slot.truncate(Rows), Rows)
      val keptBytes = model.physicalKvBytes(Seq(slot))
      copies.events.clear()
      copies.short = copies.pageBytes
      cpu.restoring = Some(chat)
      val command = Command.Probe(Encoded(text, Nil), 1, CompletableFuture())
      val errors = ByteArrayOutputStream()
      Console.withErr(errors) {
        assertEquals(parking.bringBack(slot, command, "", kept = Rows, take = Parking.Take.All), Some(Rows))
      }
      assertEquals(errors.toString, s"a parked conversation was not brought back: release at ${2 * Rows}" + System.lineSeparator())
      assertEquals(copies.events.toList, List("begin", "free 3", "in 1 from 2"))
      assertEquals(slot.position, Rows)
      assertEquals(slot.commonPrefix(text), Rows)
      assertEquals(model.physicalKvBytes(Seq(slot)), keptBytes)
      assertEquals(parking.use.hits, 0L)
      assertEquals(parking.use.restored, 0L)
      assertEquals(parking.bringBack(slot, command, "", kept = Rows, take = Parking.Take.All), Some(2 * Rows))
      parking.close()
    }
  }

  test("an idle scheduler polls even for one spare page and takes the next command after a timeout") {
    conversation { chat =>
      import chat.{copies, parking, slot}
      val waits = ArrayBuffer.empty[String]
      val inbox = new LinkedBlockingQueue[Command]:
        override def take(): Command =
          waits += "take"
          remove()
        override def poll(timeout: Long, unit: TimeUnit): Command =
          waits += s"poll $timeout $unit"
          poll()

      inbox.put(Command.Fault)
      assertEquals(parking.next(inbox), Some(Command.Fault))
      copies.failAt = Some("out 0 to 1")
      Console.withErr(ByteArrayOutputStream())(parking.park(slot))
      assertEquals(parking.use.pages, 0L)
      assertEquals(parking.use.bytes, copies.pageBytes)
      assertEquals(parking.next(inbox), None)
      inbox.put(Command.Shutdown)
      assertEquals(parking.next(inbox), Some(Command.Shutdown))
      assertEquals(waits.toList, List("take", "poll 1 SECONDS", "poll 1 SECONDS"))
      parking.close()
    }
  }
