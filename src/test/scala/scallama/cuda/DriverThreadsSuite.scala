package scallama.cuda

import scallama.{CardSuite, Fixtures}
import java.util.concurrent.{Callable, Executors}
import scala.jdk.CollectionConverters.*
import scala.util.{Try, Using}

/** The driver writes an answer into memory that it is given. A thread that asks beside the serving one, as the one that
  * pins experts did for the free memory, overwrote the address of an allocation.
  */
class DriverThreadsSuite extends CardSuite:
  test("threads that ask at the same time get their own answers") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val (threads, rounds) = (4, 5000)
    Using.resources(Driver(), Executors.newFixedThreadPool(threads)) { (driver, pool) =>
      val total = driver.memory.total
      def asking(): Int = (0 until rounds).count { _ =>
        val use = driver.memory
        use.total != total || use.free > total
      }
      // An address that is not the block's own is refused here.
      def allocating(): Int = (0 until rounds).count(_ => Try(driver.free(driver.alloc(4096))).isFailure)
      val jobs = Seq.fill(threads - 1)(() => asking()) :+ (() => allocating())
      val wrong = pool.invokeAll(jobs.map(job => (() => job()): Callable[Int]).asJava).asScala.map(_.get())
      assertEquals(wrong.toSeq, Seq.fill(threads)(0))
    }
  }
