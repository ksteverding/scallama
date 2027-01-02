package scallama.cuda

import scallama.assertWaited
import java.nio.file.Files
import java.util.concurrent.TimeUnit
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scallama.Fixtures
import scallama.backend.{KvCacheType, KvLayout, RopePairing, Span}

/** Observe uploads, raw launches and replay nodes below the real backend, including the
  * input supplied by Foresight before the first layer. No device or CUDA toolkit is used.
  */
class PagedPassCallsSuite extends munit.FunSuite:
  test("one and two paged slots issue main's uploads and launches, walked and replayed") {
    val root = Files.createTempDirectory("paged-driver")
    try
      RecordingDriver.install(root)
      val probe = Fixtures.testJvm("scallama.cuda.PagedPassCallsProbe")
      val env = probe.environment()
      env.keySet().removeIf(_.startsWith("SCALLAMA_"))
      env.put("CUDA_HOME", root.toString)
      env.put("SCALLAMA_CACHE_DIR", "")
      val child = probe.redirectOutput(root.resolve("trace").toFile).start()
      try assertWaited(child.waitFor(60, TimeUnit.SECONDS), "the recording JVM did not finish")
      finally if child.isAlive then child.destroyForcibly().waitFor(): Unit
      val status = child.exitValue()
      val trace = Files.readAllLines(root.resolve("trace")).asScala.toList
      assertEquals(status, 0, trace.mkString("\n"))
      def calls(label: String) =
        assert(trace.contains(label), label)
        trace.dropWhile(_ != label).tail.takeWhile(_ != "end")
      for slots <- Seq(1, 2, 4) do
        val prepare = if slots <= 2 then List.fill(slots)("prepare_qkv_f16") else List("prepare_queries_paged_rows", "store_kv_paged_rows")
        val paged = List.fill(2)(prepare :+ "attend_batch_paged_rows_d128").flatten
        val upload = s"upload ${16 * slots}"
        assertEquals(calls(s"walked $slots"), upload :: paged.map("launch " + _))
        assertEquals(calls(s"capture $slots"), upload :: (paged.map("launch " + _) ++ paged.map("node " + _)))
        assertEquals(calls(s"replayed $slots"), List(upload, "replay"))
        val separate = List.fill(2 * slots)(List("launch prepare_qkv_f16", "launch attend_batch_d128")).flatten
        if slots <= 2 then assertEquals(calls(s"separate $slots"), separate)
    finally Using.resource(Files.walk(root))(_.iterator.asScala.toList.reverse.foreach(Files.delete))
  }

  test("paged replay installs the walked shapes and arguments after slot replacement and reordering") {
    val root = Files.createTempDirectory("paged-arguments")
    try
      RecordingDriver.install(root)
      val probe = Fixtures.testJvm("scallama.cuda.PagedPassCallsProbe", "arguments")
      val env = probe.environment()
      env.keySet().removeIf(_.startsWith("SCALLAMA_"))
      env.put("CUDA_HOME", root.toString)
      env.put("SCALLAMA_CACHE_DIR", "")
      env.put("RECORDING_PAGED_ARGS", "1")
      val child = probe.redirectOutput(root.resolve("trace").toFile).start()
      try assertWaited(child.waitFor(60, TimeUnit.SECONDS), "the argument probe did not finish")
      finally if child.isAlive then child.destroyForcibly().waitFor(): Unit
      val trace = Files.readAllLines(root.resolve("trace")).asScala.toList
      assertEquals(child.exitValue(), 0, trace.mkString("\n"))
      def calls(label: String) =
        assert(trace.contains(label), label)
        trace.dropWhile(_ != label).tail.takeWhile(_ != "end")
      val launches = List.fill(2)(List("prepare_qkv_f16", "prepare_qkv_f16", "attend_batch_paged_rows_d128")).flatten
      for group <- 0 until 3 do
        assert(!calls(s"group $group step 0").contains("replay"), s"first pass of group $group")
        val replay = calls(s"group $group step 5")
        val walked = calls(s"reference $group")
        assertEquals(walked.filter(_.startsWith("launch ")), launches.map("launch " + _))
        val expected = walked.filter(_.startsWith("args "))
        assertEquals(expected.size, launches.size)
        assertEquals(replay, "upload 32" :: "replay" :: expected)
    finally Using.resource(Files.walk(root))(_.iterator.asScala.toList.reverse.foreach(Files.delete))
  }

private[cuda] object RecordingDriver:
  def install(root: java.nio.file.Path, scenario: String = ""): Unit =
    val lib = Files.createDirectory(root.resolve("lib64"))
    val driver = lib.resolve("libcuda.so.1")
    val options = scenario match
      case "compiler-new"    => Seq("-DCOMPILER=13050")
      case "compiler-headers" => Seq("-DCOMPILER=11080")
      case "parameter-count" => Seq("-DCOUNT_PARAMS")
      case "products"        => Seq("-DRECORD_PRODUCTS")
      case "old-driver"      => Seq("-DcuGraphAddKernelNode_v2=missing_v2")
      case _                 => Seq.empty
    val build = ProcessBuilder((Seq("cc", "-std=c17", "-shared", "-fPIC") ++ options ++
      Seq("src/test/resources/cuda/recording_driver.c", "-o", driver.toString))*).inheritIO().start()
    require(build.waitFor() == 0, "could not build the recording driver")
    for name <- Seq("libnvrtc.so", "libcublas.so", "libnvidia-ml.so.1") do Files.createLink(lib.resolve(name), driver)

object PagedPassCallsProbe:
  def main(args: Array[String]): Unit =
    val arguments = args.contains("arguments")
    for direct <- (if arguments then Seq(true) else Seq(true, false)) do
      Using.resource(CudaBackend(kvCacheType = KvCacheType.Native, powerThrottled = Some(false), attentionBy = Some("kernel"),
        pagedAttentionBy = Some(if direct then "direct" else "gather"))) { b =>
        val layout = KvLayout.dense(128, Seq.fill(2)(8 * 128))
        val caches = Vector.fill(4)(b.pagedKvCache(layout))
        def buffer() = b.alloc(4 * 16 * 128)
        val q = buffer()
        val k = buffer()
        val v = buffer()
        val out = buffer()
        val frequencies = Array.fill(64)(1.0)
        def pass(active: Seq[b.KvCache], pos: Int, kind: String, label: String): Unit =
          println(label)
          active.foreach(b.prepareKvAppend(_, pos, pos + 1))
          b.launchEarly(kind, active.map(_ -> pos), () => ()) {
            val rows = active.zipWithIndex.map((cache, i) => b.Sequence(cache, Span(i, 1, pos), None))
            val attend = b.attentionBatch(rows)
            for layer <- 0 until 2 do
              attend(q, k, v, out, layer, 16, 8, 128, frequencies, RopePairing.SplitHalf,
                None, None, None, 1e-6f, 1f, Int.MaxValue, None, None)
          }
          println("end")
        if arguments then
          val groups = Seq(Vector(caches(0), caches(1)), Vector(caches(0), caches(2)), Vector(caches(2), caches(0)))
          // Publish every table before warming the graph so allocation cannot hide a stale replay.
          caches.take(3).foreach { cache =>
            b.prepareKvAppend(cache, 0, 84)
            cache.paging.get.published: Unit
          }
          for (active, i) <- groups.zipWithIndex; step <- 0 to 5 do
            pass(active, 66 + 6 * i + step, "decode", s"group $i step $step")
          for (active, i) <- groups.zipWithIndex do
            pass(active, 71 + 6 * i, "reference", s"reference $i")
        else for slots <- (if direct then Seq(1, 2, 4) else Seq(1, 2)) do
          val active = caches.take(slots)
          val start = if direct then 66 else 4
          active.foreach(b.prepareKvAppend(_, 0, start))
          for step <- 0 to 4 do
            val pos = start + step
            val label = if !direct then (if step == 1 then "separate" else "warm") else step match
              case 1 => "walked"
              case 3 => "capture"
              case 4 => "replayed"
              case _ => "warm"
            pass(active, pos, if step == 0 then "warm" else "decode", s"$label $slots")
      }
