package scallama.cuda

import java.lang.foreign.Arena
import java.nio.file.{Files, Path}
import java.util.concurrent.TimeUnit
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scallama.Fixtures

/** Shared runner, trace parser and summary printer for driver call-count suites. */
private[cuda] object CountDriver:
  def verifyLoaded(): Unit =
    Using.resource(Arena.ofConfined()) { arena =>
      require(Libraries.load(arena, "libcuda.so.1", "libcuda.so").find("recordingDriver").isPresent)
    }

  def walk(root: Path, mainClass: String, expectedSteps: List[String], args: Seq[String] = Nil,
      extraEnv: Map[String, String] = Map.empty, scenario: String = "decode"): List[String] =
    val probe = Fixtures.testJvm(mainClass, args*)
    val env = probe.environment()
    env.keySet().removeIf(key => key.startsWith("SCALLAMA_") || key.startsWith("RECORDING_"))
    env.put("CUDA_VISIBLE_DEVICES", "")
    env.put("CUDA_HOME", root.toString)
    env.put("SCALLAMA_CACHE_DIR", "")
    env.put("SCALLAMA_TEST_CUDA_FAILURE", scenario)
    extraEnv.foreach((k, v) => env.put(k, v))
    val trace = Files.createTempFile(root, "trace-", ".log")
    val child = probe.redirectOutput(trace.toFile).start()
    try
      if !child.waitFor(60, TimeUnit.SECONDS) then
        throw AssertionError("the recording JVM did not finish")
    finally if child.isAlive then child.destroyForcibly().waitFor(): Unit
    val lines = Files.readAllLines(trace).asScala.toList
    if child.exitValue() != 0 then
      throw AssertionError(s"probe exited with ${child.exitValue()}:\n${lines.takeRight(80).mkString("\n")}")
    if !lines.contains("finished") then
      throw AssertionError(s"incomplete driver trace:\n${lines.takeRight(40).mkString("\n")}")
    val measured = lines.dropWhile(_ != expectedSteps.head).takeWhile(_ != "finished")
    val labels = expectedSteps.toSet
    val seen = measured.filter(labels)
    if seen != expectedSteps then
      throw AssertionError(s"expected steps $expectedSteps, got $seen")
    measured

  def calls(trace: List[String], label: String): List[String] =
    trace.dropWhile(_ != label).tail.takeWhile(_ != "end")

  def report(label: String, entries: List[String]): Unit =
    def count(kind: String) = entries.count(_.takeWhile(_ != ' ') == kind)
    def sizes(kind: String) =
      val bytes = entries.collect { case s"$op $size" if op == kind || op == kind + "-async" => size.toLong }
      s"${bytes.size}/${bytes.sum}B"
    def optional(kind: String, name: String) =
      val n = entries.count(line => line == kind || line.startsWith(kind + " ") || line.startsWith(kind + "-async "))
      if n == 0 then "" else s" $name=${sizes(kind)}"
    def optionalCount(kind: String, name: String) =
      val n = count(kind)
      if n == 0 then "" else s" $name=$n"
    val extra = optional("copy", "copies") + optional("zero", "zeros") +
      optional("alloc-host", "host-allocs") + optionalCount("stream", "streams") + optionalCount("event", "events")
    println(s"$label  launches=${count("launch")} uploads=${sizes("upload")} downloads=${sizes("download")} " +
      s"waits=${count("wait")} allocations=${sizes("alloc")} frees=${count("free")} " +
      s"graphs=${count("graph")} nodes=${count("node")} replays=${count("replay")} replayed=${count("replayed")} updates=${count("update")}$extra")

  def withDriver[A](prefix: String, scenario: String = "")(run: Path => A): A =
    val root = Files.createTempDirectory(prefix)
    try
      RecordingDriver.install(root, scenario)
      run(root)
    finally Using.resource(Files.walk(root))(_.iterator.asScala.toList.reverse.foreach(Files.delete))

  def injectControl(gpu: CudaBackend, buffer: gpu.Buf): Unit =
    gpu.write(buffer, Array(1f), 1)
    gpu.scale(buffer, 2f, 1)
    gpu.setup.driver.synchronize()

  val ControlCalls: List[String] = List("upload 4", "launch scale 1x1x1", "wait context")
