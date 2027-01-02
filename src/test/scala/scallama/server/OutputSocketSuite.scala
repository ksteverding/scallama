package scallama.server

import scallama.assertWaited
import java.io.{BufferedReader, InputStreamReader}
import java.net.{HttpURLConnection, InetSocketAddress, Socket, SocketException, URI}
import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.{CompletableFuture, ConcurrentHashMap, CountDownLatch, Executors, TimeUnit}
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.locks.LockSupport
import scala.concurrent.duration.*
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scallama.{Device, Engine, EngineOptions, WorkQueue}
import scallama.backend.CpuBackend
import scallama.gguf.GgufFile
import scallama.model.SlidingWindowFixture

/** Real HTTP/1.1 over loopback, including the JDK chunked writer and Linux peer discovery.
  * A large scripted vocabulary entry fills TCP buffers with a short model context.
  */
class OutputSocketSuite extends munit.FunSuite:
  override val munitTimeout = 3.minutes
  private val token = "x" * 8192
  private def body(n: Int, stream: Boolean) =
    s"""{"prompt":"b","max_tokens":$n,"temperature":0,"stream":$stream}""".getBytes(UTF_8)

  private class Host(val port: Int, val finished: ConcurrentHashMap[String, CompletableFuture[String]], val pass: AtomicReference[() => Unit]):
    def pending(): (String, CompletableFuture[String]) =
      val name = java.util.UUID.randomUUID().toString
      val done = CompletableFuture[String]()
      finished.put(name, done)
      (name, done)

    def raw(n: Int, stream: Boolean, name: String): Socket =
      val socket = Socket()
      socket.setReceiveBufferSize(2048)
      socket.connect(InetSocketAddress("127.0.0.1", port))
      socket.setSoTimeout(10000)
      socket.setSoLinger(true, 0)
      val data = body(n, stream)
      val head = s"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nX-Test: $name\r\nContent-Length: ${data.length}\r\n\r\n"
      socket.getOutputStream.write(head.getBytes(UTF_8))
      socket.getOutputStream.write(data)
      socket

    /** Read into the first response chunk, then leave the rest of the socket unread. */
    def first(socket: Socket): Unit =
      val lines = BufferedReader(InputStreamReader(socket.getInputStream, UTF_8))
      assert(lines.readLine().contains("200"))
      assert(Iterator.continually(lines.readLine()).takeWhile(s => Option(s).exists(_.nonEmpty)).exists(_.toLowerCase.contains("text/event-stream")))
      assert(Iterator.continually(Option(lines.readLine())).takeWhile(_.nonEmpty).flatten.exists(_.startsWith("data: ")))

    def fast(n: Int, pauseMillis: Int = 0): Double =
      val url = URI.create(s"http://127.0.0.1:$port/v1/completions").toURL
      val connection = url.openConnection() match
        case http: HttpURLConnection => http
        case _ => fail("expected HTTP")
      connection.setRequestMethod("POST")
      connection.setDoOutput(true)
      connection.setReadTimeout(12000)
      val start = System.nanoTime()
      try
        Using.resource(connection.getOutputStream)(_.write(body(n, true)))
        val events = Using.resource(BufferedReader(InputStreamReader(connection.getInputStream, UTF_8))) { in =>
          in.lines().iterator().asScala.filter(_.startsWith("data: ")).zipWithIndex.map { (line, i) =>
            if i == 0 && pauseMillis > 0 then Thread.sleep(pauseMillis.toLong)
            line.drop(6)
          }.toVector
        }
        val elapsed = System.nanoTime() - start
        assertEquals(events.last, "[DONE]")
        val choices = events.init.map(s => ujson.read(s)("choices")(0))
        assertEquals(choices.last("finish_reason").str, "length")
        assertEquals(choices.init.map(_("text").str).mkString, token * n)
        n * 1e9 / elapsed
      finally connection.disconnect()

  private def serve(defaultBounds: Boolean = false)(check: Host => Unit): Unit =
    val http = try OpenAiServer.listener(new InetSocketAddress("127.0.0.1", 0))
      catch case e: SocketException if Option(e.getMessage).exists(_.contains("Operation not permitted")) =>
        assume(false, "requires a loopback socket")
        throw e
    try SlidingWindowFixture.modelFile(42, everywhere = true, trained = 1024, assistant = true,
        constantOutput = true, eos = 16, firstToken = token) { file =>
      val atPass = AtomicReference[() => Unit](() => LockSupport.parkNanos(2000000))
      val cpu = new CpuBackend():
        override def passed(sequences: Int, rows: Int, nanos: Long): Unit = atPass.get()()
      Using.resources(new Engine("scripted", GgufFile.open(file.path), _ => None, None,
          EngineOptions(device = Device.Cpu, contextSize = 1024, parallel = 2), Some(() => cpu)), Executors.newVirtualThreadPerTaskExecutor()) { (engine, threads) =>
        val limits = if defaultBounds then engine.servingLimits else engine.servingLimits.copy(postPermits = 6, handoverEntries = 32, handoverBytes = 1L << 20, streamWriteSeconds = 2)
        val routes = OpenAiRoutes(engine, None, HttpIngress(limits), WorkQueue(limits))
        val host = Host(http.getAddress.getPort, ConcurrentHashMap(), atPass)
        http.setExecutor(threads)
        http.createContext("/", ex =>
          val name = Option(ex.getRequestHeaders.getFirst("X-Test"))
          name.flatMap(id => Option(host.finished.get(id))) match
            case None => routes.route(ex)
            case Some(done) =>
              val log = java.io.ByteArrayOutputStream()
              try Console.withErr(log)(routes.route(ex))
              finally
                name.foreach(host.finished.remove)
                done.complete(log.toString(UTF_8)): Unit)
        http.start()
        try check(host) finally http.stop(0)
      }
    } finally http.stop(0)

  test("a slow reader inside both limits receives the complete answer") {
    serve(defaultBounds = true)(host => assert(host.fast(24, pauseMillis = 3000) > 0))
  }

  test("the headers of a stream reach the client while its prompt is being read") {
    serve() { host =>
      val read = CountDownLatch(1)
      host.pass.set(() => require(read.await(20, TimeUnit.SECONDS)))
      try
        val (name, done) = host.pending()
        Using.resource(host.raw(4, stream = true, name)) { socket =>
          val lines = BufferedReader(InputStreamReader(socket.getInputStream, UTF_8))
          assert(lines.readLine().contains("200"))
          assert(Iterator.continually(lines.readLine()).takeWhile(_.nonEmpty).exists(_.toLowerCase.contains("text/event-stream")))
          assertEquals(read.getCount, 1L)
          read.countDown()
          assert(Iterator.continually(Option(lines.readLine())).takeWhile(_.nonEmpty).flatten.contains("data: [DONE]"))
        }
        done.get(10, TimeUnit.SECONDS): Unit
      finally read.countDown()
    }
  }

  test("reset closes a stream after its first chunk") {
    serve() { host =>
      val (id, ended) = host.pending()
      Using.resource(host.raw(900, true, id))(host.first)
      assertWaited(ended.get(5, TimeUnit.SECONDS).contains("response cancelled"))
      assert(host.fast(4) > 0)
    }
  }

  test("a whole-response TCP reset releases the exchange before the kernel returns") {
    assume(System.getProperty("os.name") == "Linux", "requires Linux descriptor observation")
    serve() { host =>
      val entered = CountDownLatch(1)
      val release = CountDownLatch(1)
      host.pass.set(() => { entered.countDown(); require(release.await(10, TimeUnit.SECONDS)) })
      val (id, ended) = host.pending()
      try
        Using.resource(host.raw(100, false, id))(_ => assertWaited(entered.await(5, TimeUnit.SECONDS)))
        assertWaited(ended.get(3, TimeUnit.SECONDS).contains("reason=peer_gone"))
      finally release.countDown()
      assert(host.fast(4) > 0)
    }
  }

  test("a stalled reader leaves its healthy neighbour within warm run-to-run noise") {
    serve() { host =>
      def alongside(stall: Boolean) =
        val (id, ended) = host.pending()
        Using.resource(host.raw(900, true, id)) { peer =>
          host.first(peer)
          val drain = Option.unless(stall)(Thread.startVirtualThread(() =>
            try peer.getInputStream.transferTo(java.io.OutputStream.nullOutputStream()): Unit
            catch case _: java.io.IOException => ()))
          try
            val rate = host.fast(160)
            if stall then
              val log = ended.get(5, TimeUnit.SECONDS)
              assert(log.contains("reason=output_backlog") || log.contains("reason=write_timeout"), log)
            else assert(!ended.isDone, "the draining companion ended before the measured wave")
            rate
          finally
            peer.close()
            drain.foreach(_.join(3000))
            ended.get(5, TimeUnit.SECONDS): Unit
        }
      host.fast(32)
      val pairs = Vector.tabulate(5)(i =>
        if i % 2 == 0 then (alongside(false), alongside(true))
        else { val stalled = alongside(true); (alongside(false), stalled) })
      val baseline = pairs.map(_._1).sorted
      val stalled = pairs.map(_._2).sorted
      val noise = baseline.last - baseline.head
      println(f"scripted CPU, healthy tokens/s with two readers $baseline, with one stalled $stalled, baseline range $noise%.2f")
      assert(stalled(2) >= baseline(2) - noise)
    }
  }
