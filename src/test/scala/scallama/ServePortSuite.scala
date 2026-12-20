package scallama

import scallama.model.SlidingWindowFixture
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path, StandardCopyOption}
import java.util.concurrent.{LinkedBlockingQueue, TimeUnit}
import scala.annotation.tailrec

/** `serve --port 0` is part of the interface: the system chooses the port, and the line that
  * says the server is ready names the one it bound.
  */
class ServePortSuite extends munit.FunSuite:
  private def startupLine(model: Path): String =
    val process = Fixtures.testJvm("scallama.Main", "serve", "--model", model.toString, "--backend", "cpu",
      "--context", "64", "--parallel", "1", "--assistant", "off", "--port", "0").start()
    val lines  = new LinkedBlockingQueue[String]()
    val reader = Thread(() =>
      val buffered = new java.io.BufferedReader(new java.io.InputStreamReader(process.getInputStream, UTF_8))
      @tailrec def read(): Unit =
        val line = buffered.readLine()
        if line != null then
          lines.put(line)
          read()
      read(): Unit
    )
    reader.setDaemon(true)
    reader.start()
    try
      val deadline = System.nanoTime() + 60_000_000_000L
      @tailrec def await(seen: List[String]): String =
        val remaining = deadline - System.nanoTime()
        if remaining <= 0 then fail(s"no startup line within a minute: ${seen.mkString("\n")}")
        else
          val line = lines.poll(Math.min(remaining, 1_000_000_000L), TimeUnit.NANOSECONDS)
          if line == null then
            if process.isAlive then await(seen)
            else fail(s"the server ended (${process.exitValue()}): ${seen.mkString("\n")}")
          else if line.startsWith("serving ") then line
          else await(line :: seen)
      await(Nil)
    finally
      process.destroyForcibly(): Unit
      process.waitFor(30, TimeUnit.SECONDS): Unit
      reader.interrupt(): Unit

  test("serve takes port 0 and names the port the system bound"):
    val model = Files.createTempFile("scallama-serve", ".gguf")
    try
      SlidingWindowFixture.modelFile(11, assistant = true) { file =>
        Files.copy(file.path, model, StandardCopyOption.REPLACE_EXISTING): Unit
      }
      val line = startupLine(model)
      val port = "at http://.*:(\\d+)/v1".r.findFirstMatchIn(line).map(_.group(1).toInt).getOrElse(fail(line))
      assert(port > 0, line)
      assert(line.endsWith(s":$port/v1"), line)
    finally Files.deleteIfExists(model): Unit
