package scallama

import scallama.backend.Foreseen
import scallama.model.ModelStore

/** The figures `bench` prints: the line for the passes the device was given ahead, and the
  * answer last of all. Pure formatting, so a test can check it without a model or a device.
  */
class BenchSuite extends MadeUpStore:

  test("the foreseen passes say which number is launched ahead and which is run again") {
    assertEquals(Bench.foreseenPassesLine(Some(Foreseen(10L, 1L))),
      Some("Passes launched ahead of the host: 10 launched ahead, 1 had to be run again"))
    assertEquals(Bench.foreseenPassesLine(Some(Foreseen(0L, 0L))),
      Some("Passes launched ahead of the host: 0 launched ahead, 0 had to be run again"))
    assertEquals(Bench.foreseenPassesLine(None), None)
  }

  test("the answer is still last of all") {
    assert(Bench.summary(Nil, Bench.rates(Seq(40, 42)), Nil).startsWith("In short:"))
  }

  test("bench validates positive lengths and widths and measures scatter against the kept rate") {
    def workload(args: String*) = EngineArgs.benchWorkload(Args.parseFor("bench", args.toList))
    assertEquals(workload(), Bench.Workload(200, Seq(2, 4, 8, 16, 32), 2))
    assertEquals(workload("--tokens=1500", "--requests=1,2,4", "--runs=5"), Bench.Workload(1500, Seq(1, 2, 4), 5))
    for bad <- Seq("--runs=0", "--runs=-1", "--runs=x", "--tokens=0", "--tokens=x", "--requests=1,0", "--requests=1,", "--requests=", "--requests=x") do
      assert(intercept[UsageError](workload(bad)).message.contains(bad.takeWhile(_ != '=')))
    assertEquals(Bench.rates(Seq(10, 9)).scatter, "low 9.00 high 10.00 spread 10.000% median 9.50")
  }

  test("median follows the middle run for an odd count") {
    assertEquals(Bench.rates(Seq(100, 97, 92)).median, 97.0)
    assertEquals(Bench.rates(Seq(9.996, 10.006)).median, 10.01)
  }

  private def beforeMeasuring(model: String, options: EngineOptions): Seq[String] =
    val said = scala.collection.mutable.ArrayBuffer.empty[String]
    val stop = IllegalStateException("stop before measuring")
    val ended = intercept[IllegalStateException] {
      Bench.run(model, options, line =>
        if line.startsWith("Reading a prompt") then throw stop
        said += line
        ())
    }
    assertEquals(ended, stop)
    said.toSeq

  test("bench reports refused sharing before it measures") {
    val model = ModelStore.resolve("gemma3:1b").toOption
    assume(model.isDefined, "no local Gemma 3 model")
    val sharing = beforeMeasuring(model.get.toString, EngineOptions(device = Device.Cpu, prefixSharing = Some(true))).filter(_.startsWith("--prefix-sharing"))
    assertEquals(sharing, Seq("--prefix-sharing does not apply with a finite attention window. This engine keeps its ordinary cache and shares no KV pages between slots."))
  }

  test("bench chooses the cache for the actual slot count") {
    model.SlidingWindowFixture.modelFile(42, everywhere = true, assistant = true) { file =>
      val layout = "The engine chose shared KV pages."
      for (slots, said) <- Seq(1 -> false, 2 -> true) do
        val lines = beforeMeasuring(file.path.toString, EngineOptions(device = Device.Cpu, parallel = slots))
        assertEquals(lines.contains(layout), said)
        assert(!lines.exists(_.contains("ordinary cache")), lines)
    }
  }

  store.test("bench uses four slots by default with an assistant and measures the requested widths") { root =>
    model.SlidingWindowFixture.modelFile(42, everywhere = true, trained = 272, assistant = true) { file =>
      val bytes = java.nio.file.Files.readAllBytes(file.path)
      put(root, "registry.ollama.ai/library/tiny/latest", "model" -> bytes, "draft" -> bytes)
      def command(args: String*) =
        val builder = Fixtures.testJvm("scallama.Main", (Seq("bench", "--model", "tiny", "--backend", "cpu") ++ args)*)
        builder.environment().put("OLLAMA_MODELS", root.toString)
        val child = builder.start()
        try
          assert(child.waitFor(40, java.util.concurrent.TimeUnit.SECONDS), "bench did not finish")
          (child.exitValue(), new String(child.getInputStream.readAllBytes(), java.nio.charset.StandardCharsets.UTF_8))
        finally if child.isAlive then child.destroyForcibly().waitFor(): Unit
      // This check uses a bundled ordinary draft. Only a native assistant can serve four at once.
      assertEquals(EngineArgs.bench(Args.parse(List("--assistant", "auto"))).parallel, 4)
      val (status, refusal) = command("--assistant", "auto")
      assertEquals(status, 2, refusal)
      assert(refusal.contains("a draft model drafts for one sequence at a time"), refusal)
      for (args, widths) <- Seq(Nil -> List(2, 4), List("--parallel", "2", "--requests", "2,1,4") -> List(2, 1),
          List("--requests", "1,2,4", "--runs", "5") -> List(1, 2, 4)) do
        val (status, output) = command((List("--tokens", "8") ++ args)*)
        assertEquals(status, 0, output)
        val measured = output.linesIterator.collect { case s"  ${count} requests: ${rate} tokens/s in total  low ${low} high ${high} spread ${spread}% median ${median}" => count.toInt }.toList
        assertEquals(measured, widths, output)
        val samples = output.linesIterator.collect {
          case s"    ${count} requests run ${index}: ${rate} tokens/s" => (count.toInt, index.toInt, rate.toDouble)
        }.toList
        assertEquals(samples.map((count, index, _) => count -> index), widths.flatMap(n => (1 to (if args.contains("--runs") then 5 else 2)).map(n -> _)))
        assert(output.contains("Generating for several requests at once, 8 tokens each:"), output)
        if widths == List(1, 2, 4) then
          val report = java.nio.file.Files.writeString(root.resolve("bench.txt"), output)
          val reader = ProcessBuilder("awk", "-v", "mode=bench", "-v", "tokens=8", "-v", "model=tiny",
            "-f", "tools/measure/rates.awk", report.toString).redirectErrorStream(true).start()
          val row = String(reader.getInputStream.readAllBytes())
          assertEquals(reader.waitFor(), 0, row + output)
          assertEquals(row.trim.split("\t").length, 18)
    }
  }

  test("bench times plain decoding, and says so where the user has asked for drafts") {
    // Every token of this model is the same: a text that prompt lookup drafts from.
    model.SlidingWindowFixture.modelFile(91, everywhere = true, assistant = true, constantOutput = true) { file =>
      def drafts(lookup: Option[String], args: String*): Seq[String] =
        val asked = Seq("bench", "--model", file.path.toString, "--backend", "cpu", "--parallel", "1", "--context", "64", "--tokens", "16", "--requests", "1") ++ args
        val builder = Fixtures.testJvm("scallama.Main", asked*)
        lookup.fold(builder.environment().remove("SCALLAMA_LOOKUP"): Unit)(builder.environment().put("SCALLAMA_LOOKUP", _): Unit)
        val child = builder.start()
        try
          assert(child.waitFor(40, java.util.concurrent.TimeUnit.SECONDS), "bench did not finish")
          val output = new String(child.getInputStream.readAllBytes(), java.nio.charset.StandardCharsets.UTF_8)
          assertEquals(child.exitValue(), 0, output)
          output.linesIterator.filter(_.startsWith("Generation was timed with drafts")).toSeq
        finally if child.isAlive then child.destroyForcibly().waitFor(): Unit
      assertEquals(drafts(None), Nil)
      assert(drafts(Some("1")).exists(_.contains("SCALLAMA_LOOKUP=1")))
      assert(drafts(None, "--draft", file.path.toString).exists(_.contains("the draft model")))
    }
  }

  test("a benchmark sizes the prompt and continuation by tokens even when a word takes several") {
    model.SlidingWindowFixture.modelFile(42, everywhere = true, trained = 128, vocabulary = 26, assistant = true) { file =>
      val output = scala.collection.mutable.ArrayBuffer.empty[String]
      val options = EngineOptions(device = Device.Cpu, parallel = 2, contextSize = 128)
      Bench.run(file.path.toString, options, line => { output += line; () }, Bench.Workload(32, Seq(2), 1))
      assert(output.last.startsWith("In short:"), output)
      assert(output.last.contains("2 requests") && output.last.contains("prompts read at"), output)
    }
  }

  test("bench reports when measured requests run past the slot and keeps the requested generation length") {
    model.SlidingWindowFixture.modelFile(43, everywhere = true, trained = 128, vocabulary = 26, assistant = true) { file =>
      val output = scala.collection.mutable.ArrayBuffer.empty[String]
      val options = EngineOptions(device = Device.Cpu, parallel = 1, contextSize = 128, prefixSharing = Some(false))
      val work = Bench.Workload(129, Seq(1), 1)
      val error = intercept[IllegalArgumentException](Bench.run(file.path.toString, options, _ => (), work))
      assert(error.getMessage.contains("--tokens"), error.getMessage)
      Bench.run(file.path.toString, options.copy(pastContext = true), line => { output += line; () }, work)
      assertEquals(output.count(_.contains("past the 128-token slot")), 1)
      assert(output.last.startsWith("In short:"), output)
    }
  }
