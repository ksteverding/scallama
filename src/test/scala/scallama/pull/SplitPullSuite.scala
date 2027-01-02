package scallama.pull

import scallama.assertWaited
import scallama.{Device, Engine, EngineOptions, Fixtures, MadeUpGguf, MadeUpStore, Prompt}
import scallama.Fixtures.ok
import scallama.model.{ModelStore, SlidingWindowFixture}
import com.sun.net.httpserver.{HttpExchange, HttpServer}
import java.io.InputStream
import java.net.InetSocketAddress
import java.nio.file.{Files, Path}
import java.util.concurrent.{CompletableFuture, TimeUnit}
import scala.util.Using

private[pull] object LocalHub:
  private val http = HttpTransport("scallama-test")
  private val repository = "someone/Tiny-GGUF"
  val ref = s"hf.co/$repository:Q8_0"
  val revision = "a" * 40
  val sharded: Array[Byte] = ujson.writeToByteArray(ujson.Obj("error" -> "This repository only contains sharded GGUF files"))

  def sibling(path: String, bytes: Array[Byte]): ujson.Obj =
    val digest = scallama.digest(bytes)
    ujson.Obj("rfilename" -> path, "size" -> bytes.length, "lfs" -> ujson.Obj("sha256" -> digest))

  def listing(revision: String, files: Seq[(String, Array[Byte])]): Array[Byte] =
    ujson.writeToByteArray(ujson.Obj("sha" -> revision, "siblings" -> files.map(sibling(_, _))))

  def answer(exchange: HttpExchange, status: Int, body: Array[Byte]): Unit =
    exchange.sendResponseHeaders(status, body.length)
    exchange.getResponseBody.write(body)

  def serving[A](route: HttpExchange => Unit)(run: Transport => A): A =
    val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
    try
      server.setExecutor(task => { Thread.startVirtualThread(task): Unit })
      server.createContext("/", exchange =>
        try route(exchange)
        finally exchange.close())
      server.start()
      val base = s"http://127.0.0.1:${server.getAddress.getPort}"
      val local = new Transport:
        def fetch[B](url: String, headers: Seq[(String, String)])(sink: (Int, InputStream) => B): B =
          require(url.startsWith("https://huggingface.co/"))
          http.fetch(base + url.stripPrefix("https://huggingface.co"), headers)(sink)
      run(local)
    finally server.stop(0)

  def pull(root: Path, parts: Seq[Path], requested: String => Unit = _ => (), sha: String = revision): Either[PullFailure, Pulled] =
    val files = parts.map(part => s"Q8_0/${part.getFileName}" -> Files.readAllBytes(part))
    val answers = Map(
      s"/v2/$repository/manifests/Q8_0" -> (400, sharded),
      s"/api/models/$repository?blobs=true" -> (200, listing(sha, files.reverse)),
    ) ++ files.map((path, bytes) => s"/$repository/resolve/$sha/$path" -> (200, bytes))
    serving { exchange =>
      val path = exchange.getRequestURI.toString
      requested(path)
      answers.get(path) match
        case Some((status, body)) => answer(exchange, status, body)
        case None                 => exchange.sendResponseHeaders(404, -1)
    }(transport => Puller(transport, tries = 1).pull(PullName.parse(ref).ok, root))

class SplitPullSuite extends MadeUpStore:
  import LocalHub.ref

  store.test("a split GGUF the registry refuses is pulled from the Hub as one runnable model") { folder =>
    SlidingWindowFixture.modelFile(42, everywhere = true, assistant = true) { whole =>
      val tensors = whole.storedTensors.values.toSeq
      val parts = MadeUpGguf.split(whole, folder, "Tiny-Q8_0", Seq(tensors.dropRight(1), tensors.takeRight(1)))
      val root = folder.resolve("store")
      assertEquals(LocalHub.pull(root, parts).ok.fetched.length, 2)
      parts.foreach(Files.delete(_))
      assertEquals(ModelStore.stored(Seq(root)).map(_.name), Seq(ref))
      def probabilities(path: Path) =
        Using.resource(Engine.load(path.toString, EngineOptions(device = Device.Cpu, contextSize = 8)))(_.nextTokenLogProbs(Prompt.Raw("aaa"), 5).ok)
      assertEquals(probabilities(ModelStore.resolve(ref, Seq(root)).ok), probabilities(whole.path))
    }
  }

  private def command(root: Path, arguments: String*): Process =
    val builder = Fixtures.testJvm("scallama.Main", arguments*)
    builder.command().add(1, s"-Duser.home=$root")
    builder.environment().put("OLLAMA_MODELS", root.toString)
    builder.start()

  store.test("inspect, run and serve open the model by its store name") { root =>
    SlidingWindowFixture.modelFile(11, assistant = true) { whole =>
      val tensors = whole.storedTensors.values.toSeq
      val parts = MadeUpGguf.split(whole, root, "Tiny-Q8_0", Seq(Nil, tensors))
      assertEquals(LocalHub.pull(root, parts).ok.fetched.size, 2)
      def output(arguments: String*): String =
        val child = command(root, arguments*)
        try
          val read = CompletableFuture.supplyAsync(() => String(child.getInputStream.readAllBytes()))
          assertWaited(child.waitFor(60, TimeUnit.SECONDS))
          val out = read.get(10, TimeUnit.SECONDS)
          assertEquals(child.exitValue(), 0, out)
          out
        finally if child.isAlive then child.destroyForcibly().waitFor(): Unit
      val inventory = output("inspect", "--model", ref)
      assert(inventory.contains(s"${tensors.size} tensors") && inventory.contains(tensors.last.name), inventory)
      output("run", ref, "aaa", "--raw", "--max-tokens", "1", "--backend", "cpu", "--context", "16", "--assistant", "off"): Unit
      val server = command(root, "serve", "--model", ref, "--backend", "cpu", "--context", "64", "--parallel", "1", "--assistant", "off", "--port", "0")
      try
        val line = CompletableFuture.supplyAsync(() => server.inputReader().lines().filter(_.startsWith("serving ")).findFirst().orElse(""))
        assertWaited(line.get(60, TimeUnit.SECONDS).startsWith(s"serving $ref on "))
      finally server.destroyForcibly().waitFor(): Unit
    }
  }
