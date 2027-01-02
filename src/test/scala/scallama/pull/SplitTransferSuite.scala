package scallama.pull

import scallama.assertWaited
import scallama.Fixtures.ok
import scallama.MadeUpGguf.{Meta as Value, Tensor, bytes, splitNumbers}
import scallama.MadeUpStore
import scallama.gguf.{Dequant, GgufFile}
import scallama.model.ModelStore
import com.sun.net.httpserver.HttpExchange
import java.nio.file.Path
import java.util.concurrent.{ConcurrentLinkedQueue, CountDownLatch, Executors, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger
import scala.jdk.CollectionConverters.*
import scala.util.Using

class SplitTransferSuite extends MadeUpStore:
  import LocalHub.{answer, ref}

  private val name = PullName.parse(ref).ok
  private val first = bytes(("general.architecture" -> Value.Str("llama")) +: splitNumbers(0, 2, 2),
    Seq(Tensor("output_norm.weight", Seq(1), f32 = Seq(1f))))
  private val cut = 17

  /** Only the second part changes. The Hub redirects its requests to a file server. */
  private final class Revision(sha: String = LocalHub.revision, value: Float = 2f):
    val last = bytes(splitNumbers(1, 2, 2), Seq(Tensor("output.weight", Seq(1, 1), f32 = Seq(value))))
    private val one = "Tiny-Q8_0-00001-of-00002.gguf"
    private val two = "Tiny-Q8_0-00002-of-00002.gguf"
    private val listing = LocalHub.listing(sha, Seq(one -> first, two -> last))
    private val base = s"/${name.repository}/resolve/$sha"
    private val requests = ConcurrentLinkedQueue[String]()
    val firstGets = AtomicInteger()
    val twoListings = CountDownLatch(2)
    def ranges: List[String] = requests.asScala.toList

    def serving[A](second: HttpExchange => Unit)(run: Transport => A): A =
      LocalHub.serving { exchange =>
        val path = exchange.getRequestURI.toString
        if path == s"/v2/${name.repository}/manifests/Q8_0" then answer(exchange, 400, LocalHub.sharded)
        else if path == s"/api/models/${name.repository}?blobs=true" then
          answer(exchange, 200, listing)
          twoListings.countDown()
        else if path == s"$base/$one" then
          firstGets.incrementAndGet(): Unit
          answer(exchange, 200, first)
        else if path == s"$base/$two" then
          exchange.getResponseHeaders.set("Location", "/download")
          exchange.sendResponseHeaders(302, -1)
        else if path == "/download" then
          requests.add(Option(exchange.getRequestHeaders.getFirst("Range")).getOrElse("")): Unit
          second(exchange)
        else exchange.sendResponseHeaders(404, -1)
      }(run)

  private def pull(root: Path, transport: Transport, tries: Int = 1): Either[PullFailure, Pulled] =
    Puller(transport, pause = () => (), tries = tries).pull(name, root)

  private def output(root: Path): Float =
    Using.resource(GgufFile.open(ModelStore.resolve(ref, Seq(root)).ok))(file => Dequant.all(file.tensor("output.weight")).head)

  store.test("a cut transfer resumes the second part through a redirect on the next pull") { root =>
    val hub = Revision()
    hub.serving { exchange =>
      if hub.ranges.size == 1 then
        exchange.getResponseHeaders.set("Connection", "close")
        exchange.sendResponseHeaders(200, hub.last.length)
        exchange.getResponseBody.write(hub.last, 0, cut)
        exchange.getResponseBody.flush()
      else
        exchange.getResponseHeaders.set("Content-Range", s"bytes $cut-${hub.last.length - 1}/${hub.last.length}")
        answer(exchange, 206, hub.last.drop(cut))
    } { transport =>
      assertEquals(pull(root, transport), Left(PullFailure.BrokenOff(name.origin.host)))
      assert(ModelStore.resolve(ref, Seq(root)).isLeft)
      assertEquals(pull(root, transport).ok.fetched.size, 1)
      assertEquals(hub.firstGets.get(), 1)
      assertEquals(hub.ranges, List("", s"bytes=$cut-"))
      assertEquals(output(root), 2f)
    }
  }

  store.test("a busy server is retried and a range it ignores or refuses starts the part again") { folder =>
    for status <- Seq(200, 416) do
      val root = folder.resolve(status.toString)
      val hub = Revision()
      hub.serving { exchange =>
        hub.ranges.size match
          case 1                  => exchange.sendResponseHeaders(503, -1)
          case 2                  => answer(exchange, 200, hub.last.take(cut))
          case 3 if status == 416 => exchange.sendResponseHeaders(416, -1)
          case _                  => answer(exchange, 200, hub.last)
      } { transport =>
        assertEquals(pull(root, transport, tries = 4).ok.fetched.size, 2)
        assertEquals(hub.ranges, List("", "", s"bytes=$cut-") ++ Option.when(status == 416)(""))
        assertEquals(output(root), 2f)
      }
  }

  store.test("two pulls during a slow response fetch each part only once and publish only a whole model") { root =>
    val hub = Revision()
    val paused = CountDownLatch(1)
    val resume = CountDownLatch(1)
    hub.serving { exchange =>
      exchange.sendResponseHeaders(200, hub.last.length)
      val body = exchange.getResponseBody
      body.write(hub.last, 0, cut)
      body.flush()
      paused.countDown()
      if resume.await(10, TimeUnit.SECONDS) then body.write(hub.last, cut, hub.last.length - cut)
    } { transport =>
      Using.resource(Executors.newFixedThreadPool(2)) { pool =>
        val a = pool.submit(() => try pull(root, transport) finally paused.countDown())
        try
          assertWaited(paused.await(5, TimeUnit.SECONDS))
          assert(!a.isDone, "the first pull ended before the second part arrived")
          val b = pool.submit(() => pull(root, transport))
          assertWaited(hub.twoListings.await(5, TimeUnit.SECONDS))
          assert(ModelStore.resolve(ref, Seq(root)).isLeft)
          resume.countDown()
          assertEquals(Seq(a, b).map(_.get(10, TimeUnit.SECONDS).ok.fetched.size).sum, 2)
          assertEquals(hub.firstGets.get(), 1)
          assertEquals(hub.ranges, List(""))
          assertEquals(output(root), 2f)
        finally resume.countDown()
      }
    }
  }

  store.test("a failed update keeps the old model and a new revision never resumes a different part") { root =>
    val old = Revision()
    val cutOff = Revision("b" * 40, 3f)
    val next = Revision("c" * 40, 4f)
    assert(old.serving(answer(_, 200, old.last))(pull(root, _)).isRight)
    val previous = ModelStore.resolve(ref, Seq(root)).ok
    assert(cutOff.serving(answer(_, 200, cutOff.last.take(cut)))(pull(root, _)).isLeft)
    assertEquals(output(root), 2f)
    assertEquals(next.serving(answer(_, 200, next.last))(pull(root, _)).ok.fetched.size, 1)
    assertEquals(cutOff.ranges, List(""))
    assertEquals(next.ranges, List(""))
    assertEquals(Seq(cutOff, next).map(_.firstGets.get()), Seq(0, 0))
    assertEquals(output(root), 4f)
    Using.resource(GgufFile.open(previous))(file => assertEquals(Dequant.all(file.tensor("output.weight")).head, 2f))
  }
