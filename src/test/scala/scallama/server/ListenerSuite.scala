package scallama.server

import scallama.backend.HeapMemory
import java.lang.foreign.{Arena, FunctionDescriptor, Linker, MemoryLayout}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_INT, JAVA_SHORT}
import java.lang.invoke.MethodHandle
import java.net.{InetAddress, InetSocketAddress, ServerSocket, Socket, SocketException}
import java.nio.ByteOrder
import java.nio.file.{Files, Path}
import java.util.concurrent.TimeUnit
import scala.jdk.CollectionConverters.*
import scala.util.Using
import EmbeddingEndpoint.Encoding
import EmbeddingPeer.{KeepAliveOption, KeepIdleOption, KeepIntervalOption, ProbeSeconds, SocketLevel, TcpLevel}

class ListenerSuite extends munit.FunSuite:
  private lazy val linker = Linker.nativeLinker()
  private def call(name: String, args: MemoryLayout*): MethodHandle =
    linker.downcallHandle(linker.defaultLookup().find(name).orElseThrow(), FunctionDescriptor.of(JAVA_INT, args*))

  // How long Linux keeps a socket that its program has closed (TCP_LINGER2).
  private final val TcpLinger2Option = 8
  private final val LingerSeconds = 1

  private def loopback(): ServerSocket =
    try new ServerSocket(0, 8, InetAddress.getLoopbackAddress)
    catch case e: SocketException if Option(e.getMessage).exists(_.contains("Operation not permitted")) =>
      assume(false, "sandbox prohibits TCP listeners")
      throw e

  private def socketDescriptor(localPort: Int, peerPort: Int): Option[Int] =
    val localName = call("getsockname", JAVA_INT, ADDRESS, ADDRESS)
    val peerName = call("getpeername", JAVA_INT, ADDRESS, ADDRESS)
    Using.resource(Arena.ofConfined()) { scope =>
      val address = scope.allocate(128, 8)
      val length = scope.allocate(JAVA_INT)
      def port(at: MethodHandle, fd: Int): Option[Int] =
        length.set(JAVA_INT, 0, address.byteSize().toInt)
        Option.when((at.invokeExact(fd, address, length): Int) == 0)(
          java.lang.Short.toUnsignedInt(address.get(JAVA_SHORT.withOrder(ByteOrder.BIG_ENDIAN), 2)))
      Using.resource(Files.list(Path.of("/proc/self/fd"))) { files =>
        files.iterator.asScala.flatMap { path =>
          path.getFileName.toString.toIntOption.flatMap { fd =>
            Option.when(port(localName, fd).contains(localPort) && port(peerName, fd).contains(peerPort))(fd)
          }
        }.nextOption()
      }
    }

  private def setIntOption(fd: Int, level: Int, name: Int, value: Int): Unit =
    val setsockopt = call("setsockopt", JAVA_INT, JAVA_INT, JAVA_INT, ADDRESS, JAVA_INT)
    Using.resource(Arena.ofConfined()) { scope =>
      val setting = scope.allocate(JAVA_INT)
      setting.set(JAVA_INT, 0, value)
      assertEquals(setsockopt.invokeExact(fd, level, name, setting, JAVA_INT.byteSize().toInt): Int, 0)
    }

  /** Lets the server's end of `accepted` probe each second, so that a test does not wait for `ProbeSeconds`. */
  private def probeSooner(accepted: Socket): Unit =
    val fd = socketDescriptor(accepted.getLocalPort, accepted.getPort).getOrElse(fail("the accepted socket was not found"))
    for option <- Seq(KeepIdleOption, KeepIntervalOption) do setIntOption(fd, TcpLevel, option, 1)

  private def intOption(fd: Int, level: Int, name: Int): Int =
    val getsockopt = call("getsockopt", JAVA_INT, JAVA_INT, JAVA_INT, ADDRESS, ADDRESS)
    Using.resource(Arena.ofConfined()) { scope =>
      val setting = scope.allocate(JAVA_INT)
      val length = scope.allocate(JAVA_INT)
      length.set(JAVA_INT, 0, JAVA_INT.byteSize().toInt)
      assertEquals(getsockopt.invokeExact(fd, level, name, setting, length): Int, 0)
      setting.get(JAVA_INT, 0)
    }

  test("the listener answers without waiting for a delayed acknowledgement"):
    val server = OpenAiServer.listener(new InetSocketAddress("127.0.0.1", 0))
    try assert(Option(System.getProperty(OpenAiServer.NoDelay)).nonEmpty)
    finally server.stop(0)

  test("the listener binds the address it is given, which was resolved once already"):
    // A named host whose address the caller has looked up: the listener must not look it up again.
    val address = new InetSocketAddress(InetAddress.getByName("localhost"), 0)
    val server  = OpenAiServer.listener(address)
    try
      assertEquals(server.getAddress.getAddress, address.getAddress)
      assert(server.getAddress.getPort > 0, server.getAddress.toString)
    finally server.stop(0)

  test("peer polling ignores readable bytes and sees a closed peer before the next pass") {
    val libc = Linker.nativeLinker()
    def call(name: String, parameters: java.lang.foreign.MemoryLayout*) =
      libc.downcallHandle(libc.defaultLookup().find(name).orElseThrow(), FunctionDescriptor.of(JAVA_INT, parameters*))
    val pair = call("socketpair", JAVA_INT, JAVA_INT, JAVA_INT, ADDRESS)
    val close = call("close", JAVA_INT)
    Using.resource(Arena.ofConfined()) { scope =>
      val sockets = scope.allocate(JAVA_INT, 2)
      assertEquals(pair.invokeExact(1, 1, 0, sockets): Int, 0) // AF_UNIX, SOCK_STREAM
      val a = sockets.getAtIndex(JAVA_INT, 0)
      val b = sockets.getAtIndex(JAVA_INT, 1)
      try EmbeddingPeer.pollHangup(scope, a) { gone =>
        try
          val write = libc.downcallHandle(libc.defaultLookup().find("write").orElseThrow(), FunctionDescriptor.of(
            java.lang.foreign.ValueLayout.JAVA_LONG, JAVA_INT, ADDRESS, java.lang.foreign.ValueLayout.JAVA_LONG))
          val data = scope.allocateFrom("next request")
          assertEquals(write.invokeExact(b, data, 12L): Long, 12L)
          assert(!gone())
        finally { val _ = close.invokeExact(b): Int }
        assert(gone())
      }
      finally { val _ = close.invokeExact(a): Int }
    }
  }

  test("the HTTP peer is found by both TCP endpoints and observed without consuming the next request") {
    assume(sys.env.get("SCALLAMA_ENCODER_HTTP").contains("1"), "enable the live TCP checks")
    Using.Manager { use =>
      val listener = use(new ServerSocket(0, 8, InetAddress.getLoopbackAddress))
      val client = use(new Socket(listener.getInetAddress, listener.getLocalPort))
      val accepted = use(listener.accept())
      val local = new InetSocketAddress(accepted.getLocalAddress, accepted.getLocalPort)
      val peer = new InetSocketAddress(accepted.getInetAddress, accepted.getPort)
      EmbeddingPeer.watching(local, peer) { gone =>
        client.getOutputStream.write(42)
        assert(!gone())
        assertEquals(accepted.getInputStream.read(), 42)
        client.setSoLinger(true, 0) // Only a reset proves that a TCP client cannot read the reply.
        client.close()
        val deadline = System.nanoTime() + 1_000_000_000L
        while !gone() && System.nanoTime() < deadline do Thread.sleep(1)
        assert(gone())
      }
    }.get
  }

  test("a watched TCP peer socket turns on keep-alive with the probe times") {
    assume(System.getProperty("os.name") == "Linux", "requires Linux socket options")
    Using.Manager { use =>
      val listener = use(loopback())
      val _ = use(new Socket(listener.getInetAddress, listener.getLocalPort))
      val accepted = use(listener.accept())
      val local = new InetSocketAddress(accepted.getLocalAddress, accepted.getLocalPort)
      val peer = new InetSocketAddress(accepted.getInetAddress, accepted.getPort)
      EmbeddingPeer.watching(local, peer)(_ => ())
      val fd = socketDescriptor(accepted.getLocalPort, accepted.getPort).getOrElse(fail("the accepted socket was not found"))
      assertEquals(intOption(fd, SocketLevel, KeepAliveOption), 1)
      assertEquals(intOption(fd, TcpLevel, KeepIdleOption), ProbeSeconds)
      assertEquals(intOption(fd, TcpLevel, KeepIntervalOption), ProbeSeconds)
    }.get
  }

  test("keep-alive reports a fully closed client after its FIN_WAIT2 ends") {
    assume(System.getProperty("os.name") == "Linux", "requires Linux TCP keep-alive and /proc descriptors")
    Using.Manager { use =>
      val listener = use(loopback())
      val client = use(new Socket(listener.getInetAddress, listener.getLocalPort))
      val accepted = use(listener.accept())
      val local = new InetSocketAddress(accepted.getLocalAddress, accepted.getLocalPort)
      val peer = new InetSocketAddress(accepted.getInetAddress, accepted.getPort)
      EmbeddingPeer.watching(local, peer) { gone =>
        assert(!gone())
        probeSooner(accepted)
        val fd = socketDescriptor(client.getLocalPort, listener.getLocalPort).getOrElse(fail("the client socket was not found"))
        setIntOption(fd, TcpLevel, TcpLinger2Option, LingerSeconds)
        client.close()
        // A normal close leaves POLLIN and POLLRDHUP; the probes turn it into POLLHUP.
        val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
        while !gone() && System.nanoTime() < deadline do Thread.sleep(10)
        assert(gone(), "keep-alive probes must see the client's closed socket")
      }
    }.get
  }

  test("keep-alive leaves a client that only shut down its writing side waiting") {
    assume(System.getProperty("os.name") == "Linux", "requires Linux TCP keep-alive and /proc descriptors")
    Using.Manager { use =>
      val listener = use(loopback())
      val client = use(new Socket(listener.getInetAddress, listener.getLocalPort))
      val accepted = use(listener.accept())
      val local = new InetSocketAddress(accepted.getLocalAddress, accepted.getLocalPort)
      val peer = new InetSocketAddress(accepted.getInetAddress, accepted.getPort)
      EmbeddingPeer.watching(local, peer) { gone =>
        probeSooner(accepted)
        val fd = socketDescriptor(client.getLocalPort, listener.getLocalPort).getOrElse(fail("the client socket was not found"))
        setIntOption(fd, TcpLevel, TcpLinger2Option, LingerSeconds)
        client.shutdownOutput()
        val until = System.nanoTime() + TimeUnit.SECONDS.toNanos(3)
        while System.nanoTime() < until do
          assert(!gone(), "a client that waits for its answer must keep its request")
          Thread.sleep(50)
      }
    }.get
  }

  test("both API envelopes preserve a load or request error and its status") {
    for refusal <- Seq(HttpError.failure(IllegalStateException("readback failed")), HttpError.invalid("bad input"),
        HttpError(405, "method_not_allowed", "use POST")) do
      assertEquals(refusal.json(native = true)("error").str, refusal.message)
      val error = refusal.json()("error")
      assertEquals(error("code").str, refusal.code)
      assertEquals(error("message").str, refusal.message)
      assertEquals(error("type").str, if refusal.status >= 500 then "server_error" else "invalid_request_error")
  }

  test("an unidentifiable peer and an invalid poll descriptor leave the request live") {
    assert(!EmbeddingPeer.probe(false)(throw java.io.IOException("dup failed")))
    val endpoint = new InetSocketAddress(InetAddress.getLoopbackAddress, 1)
    EmbeddingPeer.watching(endpoint, endpoint)(gone => assert(!gone()))
    Using.resource(Arena.ofConfined())(scope => EmbeddingPeer.pollHangup(scope, Int.MaxValue)(gone => assert(!gone())))
  }

  test("Linux poll must confirm a full hangup before abandoning a response") {
    for mask <- Seq(0, 1, 8, 32, 0x2000, 0x2001) do assert(!EmbeddingPeer.hungUp(1, mask.toShort))
    assert(!EmbeddingPeer.hungUp(-1, 0x10))
    assert(EmbeddingPeer.hungUp(1, 0x2010))
  }

  test("a chunked embedding body stops at the byte limit plus one and returns a JSON refusal") {
    val data = new java.io.ByteArrayInputStream(new Array[Byte](EmbeddingEndpoint.BodyBytes + 8192))
    val chunks = new java.io.FilterInputStream(data):
      override def read(out: Array[Byte], offset: Int, n: Int): Int = super.read(out, offset, n.min(711))
    val answer = HttpIngress.read(chunks, EmbeddingEndpoint.BodyBytes)
    assert(answer.left.exists(_.status == 413))
    assertEquals(data.available(), 8191)
    for native <- Seq(true, false) do assert(answer.left.toOption.get.json(native).obj.contains("error"))
  }

  test("a full BGE-M3 batch fits unused heap and concurrent responses share the available bytes") {
    val room = new java.util.concurrent.atomic.AtomicLong(400L << 20)
    val budget = new ServingBudget(scallama.ServingHeap(HeapMemory(() => 2 * room.get(), () => ())))
    def reserve(r: ServingBudget#Reservation, items: Int, encoding: Encoding) =
      EmbeddingEndpoint.reserve(r, items, width = 1024, encoding = encoding, nameLength = 0, nativeWidth = 1024)
    def full(r: ServingBudget#Reservation) = reserve(r, 2048, Encoding.FloatArray)
    budget.during { first =>
      assert(full(first).isRight)
      budget.during { next =>
        val reason = full(next).left.toOption.get
        assertEquals(reason.status, 413)
        val count = """at most (\d+) inputs""".r.findFirstMatchIn(reason.message).get.group(1).toInt
        assert(count > 0 && count < 2048)
        assert(reserve(next, count + 1, Encoding.FloatArray).isLeft)
        assert(reserve(next, count, Encoding.FloatArray).isRight)
      }
      assert(budget.during(r => reserve(r, 512, Encoding.Base64)).isRight)
    }
    assert(budget.during(full).isRight)
    room.set(64L << 20)
    assert(budget.during(full).isLeft)
  }

  test("a kept-open socket reuses discovery and a replacement at the same endpoints is observed afresh") {
    var discoveries = 0
    val watches = new EmbeddingPeers((_, _) => { discoveries += 1; Some(() => discoveries > 1) })
    def address(port: Int) = new InetSocketAddress(InetAddress.getByAddress(Array[Byte](127, 0, 0, 1)), port)
    val local = address(8181)
    val peer = address(30444)
    for _ <- 1 to 5 do watches.watching(local, peer)(gone => assert(!gone()))
    assertEquals(discoveries, 1)
    watches.watching(local, address(30444))(gone => assert(gone()))
    assertEquals(discoveries, 2)
  }
