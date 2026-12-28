package scallama

import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import java.util.concurrent.TimeUnit
import scallama.model.SlidingWindowFixture

/** The decision of `scallama.VectorModule`: where a load computes, and what it does when the
  * JVM lacks the vector module. The launcher's own cases are in `tools/measure/test_launcher.py`.
  */
class VectorModuleSuite extends munit.FunSuite:
  import VectorModule.{Act, Place}

  /** A child JVM without the module, as `Fixtures.testJvm` starts one. */
  private def probe(mode: String, args: Seq[String] = Seq.empty, record: Option[Path] = None, launcher: Boolean = true): (Int, String) =
    val builder = Fixtures.testJvm("scallama.VectorModuleProbe", (mode +: args)*)
    for name <- Seq("SCALLAMA_VECTOR", "SCALLAMA_LAUNCHER", "SCALLAMA_VECTOR_RECORD") do builder.environment().remove(name)
    if launcher then builder.environment().put("SCALLAMA_LAUNCHER", if mode.startsWith("cpu-server") then "serve" else "1"): Unit
    record.foreach(at => builder.environment().put("SCALLAMA_VECTOR_RECORD", at.toString): Unit)
    val child = builder.start()
    try
      assert(child.waitFor(25, TimeUnit.SECONDS), s"the $mode probe did not finish")
      child.exitValue() -> new String(child.getInputStream.readAllBytes(), UTF_8)
    finally if child.isAlive then { child.destroyForcibly().waitFor(); () }

  test("a load on the card alone does not need the module") {
    assertEquals(VectorModule.needed(Place.Card), false)
  }

  test("a dense split with layers on the processor needs it") {
    assertEquals(VectorModule.needed(Place.ProcessorLayers), true)
  }

  test("experts read by the processor need it") {
    assertEquals(VectorModule.needed(Place.HostExperts), true)
  }

  test("the processor backend needs it where its dense products or expert kernel run") {
    // `CpuBackend.forModel` gives GPT-OSS `DenseProducts`, and `CpuExperts` gives a biased or
    // MXFP4 model its `ExpertKernel`; both are written against jdk.incubator.vector. A plain
    // dense model, and experts the scalar kernel serves, are not.
    assertEquals(VectorModule.needed(Place.Processor(products = false, experts = false)), false)
    assertEquals(VectorModule.needed(Place.Processor(products = true, experts = false)), true)
    assertEquals(VectorModule.needed(Place.Processor(products = false, experts = true)), true)
  }

  test("the override asks for the module, or forbids adding it") {
    assertEquals(VectorModule.needed(Place.Card, Some(true)), true)
    assertEquals(VectorModule.needed(Place.Card, Some(false)), false)
    // A load that computes on the processor needs it even where the override forbids the module;
    // what the override changes is that it is not added, so the load refuses instead.
    assertEquals(VectorModule.needed(Place.ProcessorLayers, Some(false)), true)
    assertEquals(VectorModule.act(Place.ProcessorLayers, Some(false), present = false, launcher = true), Act.Refused)
    assertEquals(VectorModule.act(Place.Card, Some(false), present = false, launcher = true), Act.Nothing)
  }

  test("an absent module asks the launcher to start again, or refuses without one") {
    assertEquals(VectorModule.act(Place.ProcessorLayers, None, present = false, launcher = true), Act.Again)
    assertEquals(VectorModule.act(Place.HostExperts, None, present = false, launcher = true), Act.Again)
    assertEquals(VectorModule.act(Place.ProcessorLayers, None, present = false, launcher = false), Act.Refused)
    assertEquals(VectorModule.act(Place.ProcessorLayers, Some(true), present = false, launcher = false), Act.Refused)
  }

  test("a present module or a load that does not need it does nothing") {
    assertEquals(VectorModule.act(Place.ProcessorLayers, None, present = true, launcher = false), Act.Nothing)
    assertEquals(VectorModule.act(Place.Card, Some(true), present = true, launcher = false), Act.Nothing)
    assertEquals(VectorModule.act(Place.Card, None, present = false, launcher = true), Act.Nothing)
    VectorModule.demand(Place.Card, "a resident model"): Unit
  }

  test("an ordinary load on a JVM without the module never asks for it") {
    // The suite's JVM has the module (build.sbt's javaOptions), so this is the guard itself:
    // a resident load is `Nothing` even where the module is absent, and it touches no vector
    // class. The child JVM below loads a plain dense model on the CPU without the module and
    // succeeds, which is the same path with a real model; a resident model on a card is the
    // one case left to a manual check.
    assertEquals(VectorModule.act(Place.Card, None, present = false, launcher = false), Act.Nothing)
  }

  test("this suite runs the engine with the module, as sbt passes it") {
    assert(VectorModule.present, s"sbt must start the JVM with --add-modules=${VectorModule.Module}")
  }

  test("in a JVM without the module the engine keeps the record and exits, or refuses with the option") {
    val at = Files.createTempDirectory("vector").resolve("record.need")
    val (restarted, said) = probe("processor-layers", record = Some(at))
    assertEquals(restarted, VectorModule.RestartStatus, said)
    assert(at.toFile.isFile, "the record of this model on this device was not kept")
    assert(said.contains("starting again"), said)

    val (status, why) = probe("processor-layers", launcher = false)
    assertEquals(status, 2, why)
    assert(why.contains(s"--add-modules=${VectorModule.Module}"), why)
  }

  test("an automatic CPU server can opt into vectors without making the model require them") {
    val at = Files.createTempDirectory("vector").resolve("record.need")
    val (status, said) = probe("cpu-server", record = Some(at))
    assertEquals(status, VectorModule.RestartStatus, said)
    assert(said.contains("CPU server"), said)
    assert(!at.toFile.exists)
    val (standalone, info) = probe("cpu-server", launcher = false)
    assertEquals(standalone, 0, info)
    val (ordinary, once) = probe("one-shot")
    assertEquals(ordinary, 0, once)
    val (failed, why) = probe("cpu-server-close")
    assertEquals(failed, 2, why)
    assert(why.contains("close failed"), why)
  }

  test("a requirement that a live engine catches keeps no record") {
    val at = Files.createTempDirectory("vector").resolve("record.need")
    val (status, said) = probe("requirement-caught", record = Some(at))
    assertEquals(status, 0, said)
    assert(said.contains("caught"), said)
    assert(!at.toFile.exists, "a caught requirement kept a record that no retry follows")
  }

  test("a tune trial skipped for the vector module names SCALLAMA_VECTOR=1") {
    val said = Tune.skipped(VectorModule.Requirement("this model", again = true), slots = 16, fewer = 8).mkString("\n")
    assert(said.contains("SCALLAMA_VECTOR=1"), said)
    assert(said.contains("16 slots"), said)
    val room = Tune.skipped(new RuntimeException("not enough memory"), slots = 16, fewer = 8).mkString("\n")
    assert(!room.contains("SCALLAMA_VECTOR=1"), room)
  }

  test("the dense history and boundary ask before they read the processor's vector species") {
    // Their keys contain `FloatVector.SPECIES_PREFERRED`; before the guard this child JVM
    // ended with a NoClassDefFoundError and a stack trace instead of the one restarted load.
    SlidingWindowFixture.modelFile(13, everywhere = true) { file =>
      for mode <- Seq("dense-history", "dense-boundary") do
        val at = Files.createTempDirectory("vector").resolve("record.need")
        val (status, output) = probe(mode, Seq(file.path.toString), Some(at))
        assertEquals(status, VectorModule.RestartStatus, output)
        assert(!output.contains("NoClassDefFoundError"), output)
        assert(at.toFile.isFile, s"$mode did not keep the record")
    }
  }

  test("the reference backend asks for GPT-OSS products and the vector expert kernel, and for neither otherwise") {
    val (dense, denseSaid) = probe("processor-dense")
    assertEquals(dense, 0, denseSaid)
    assert(!denseSaid.contains("vector module"), denseSaid)

    val (products, productsSaid) = probe("processor-products")
    assertEquals(products, VectorModule.RestartStatus, productsSaid)
    // A split's vision tower multiplies on the processor too (Gemma 3).
    val (vision, visionSaid) = probe("split-vision")
    assertEquals(vision, VectorModule.RestartStatus, visionSaid)

    for mode <- Seq("processor-experts", "processor-mxfp4") do
      val (status, said) = probe(mode)
      assertEquals(status, VectorModule.RestartStatus, s"$mode: $said")
  }

  test("an ordinary dense model on the processor loads in a JVM without the module") {
    SlidingWindowFixture.modelFile(7, everywhere = true, assistant = true) { file =>
      val builder = Fixtures.testJvm("scallama.Main", "generate", "--model", file.path.toString, "--backend", "cpu",
        "--prompt", "abc", "--max-tokens", "1")
      for name <- Seq("SCALLAMA_LAUNCHER", "SCALLAMA_VECTOR_RECORD", "SCALLAMA_VECTOR") do builder.environment().remove(name)
      val child = builder.start()
      try
        assert(child.waitFor(25, TimeUnit.SECONDS), "the load did not finish")
        val output = new String(child.getInputStream.readAllBytes(), UTF_8)
        assertEquals(child.exitValue(), 0, output)
        assert(!output.contains("vector module"), output)
      finally if child.isAlive then { child.destroyForcibly().waitFor(); () }
    }
  }

  test("a routed model whose scalar kernel serves its experts loads without the module") {
    // The experts of this fixture are F32 and unbiased: `CpuExperts` serves them with plain
    // dots, not `ExpertKernel`, so the broad "any 3-D tensor" rule restarted it for nothing.
    SlidingWindowFixture.modelFile(11, everywhere = true, assistant = true, routedFirst = true) { file =>
      val builder = Fixtures.testJvm("scallama.Main", "generate", "--model", file.path.toString, "--backend", "cpu",
        "--prompt", "abc", "--max-tokens", "1")
      for name <- Seq("SCALLAMA_LAUNCHER", "SCALLAMA_VECTOR_RECORD", "SCALLAMA_VECTOR") do builder.environment().remove(name)
      val child = builder.start()
      try
        assert(child.waitFor(25, TimeUnit.SECONDS), "the load did not finish")
        val output = new String(child.getInputStream.readAllBytes(), UTF_8)
        assertEquals(child.exitValue(), 0, output)
        assert(!output.contains("vector module"), output)
      finally if child.isAlive then { child.destroyForcibly().waitFor(); () }
    }
  }

  test("an automatic assistant propagates a retryable vector requirement") {
    val retry = VectorModule.Requirement("partial expert pool", again = true)
    val raised = intercept[VectorModule.Requirement] {
      LoadParts.partner(automatic = true)(throw retry)
    }
    assert(raised eq retry)
    val refused = VectorModule.Requirement("partial expert pool", again = false)
    val fallback = intercept[LoadParts.WithoutPartner] {
      LoadParts.partner(automatic = true)(throw refused)
    }
    assert(fallback.getCause eq refused)
  }

  test("a module-free launcher run uses the recorded JVM cache") {
    val child = ProcessBuilder("python3", "-B", "tools/measure/test_launcher.py",
      "LauncherTest.test_a_reader_of_the_cache_keeps_the_writers_recording_lock").redirectErrorStream(true).start()
    try
      assert(child.waitFor(30, TimeUnit.SECONDS), "launcher did not finish")
      assertEquals(child.exitValue(), 0, new String(child.getInputStream.readAllBytes(), UTF_8))
    finally if child.isAlive then { child.destroyForcibly().waitFor(); () }
  }

  test("a partial expert pool asks before it reads its history") {
    val at = Files.createTempDirectory("vector").resolve("record.need")
    val builder = Fixtures.testJvm("scallama.cuda.ExpertGuardProbe")
    for name <- Seq("SCALLAMA_VECTOR", "SCALLAMA_VECTOR_RECORD") do builder.environment().remove(name)
    builder.environment().put("SCALLAMA_LAUNCHER", "1"): Unit
    builder.environment().put("SCALLAMA_VECTOR_RECORD", at.toString): Unit
    val child = builder.start()
    try
      assert(child.waitFor(25, TimeUnit.SECONDS), "the expert guard probe did not finish")
      val output = new String(child.getInputStream.readAllBytes(), UTF_8)
      assertEquals(child.exitValue(), VectorModule.RestartStatus, output)
      assert(at.toFile.isFile, "the hybrid admission did not keep the record")
    finally if child.isAlive then { child.destroyForcibly().waitFor(); () }
  }

  test("the boundary turns a requirement into the restart status or the option") {
    val (again, againSaid) = probe("requirement-again")
    assertEquals(again, VectorModule.RestartStatus, againSaid)
    assert(againSaid.contains("starting again"), againSaid)
    val (refused, refusedSaid) = probe("requirement-refused")
    assertEquals(refused, 2, refusedSaid)
    assert(refusedSaid.contains(s"--add-modules=${VectorModule.Module}"), refusedSaid)
  }

  test("a GPT-OSS model on the processor asks at the CLI boundary") {
    SlidingWindowFixture.modelFile(17, everywhere = true, assistant = true, family = "gpt-oss") { file =>
      val at = Files.createTempDirectory("vector").resolve("record.need")
      val builder = Fixtures.testJvm("scallama.Main", "generate", "--model", file.path.toString, "--backend", "cpu",
        "--prompt", "abc", "--max-tokens", "1")
      for name <- Seq("SCALLAMA_VECTOR", "SCALLAMA_VECTOR_RECORD") do builder.environment().remove(name)
      builder.environment().put("SCALLAMA_LAUNCHER", "1"): Unit
      builder.environment().put("SCALLAMA_VECTOR_RECORD", at.toString): Unit
      val child = builder.start()
      try
        assert(child.waitFor(25, TimeUnit.SECONDS), "the load did not finish")
        val output = new String(child.getInputStream.readAllBytes(), UTF_8)
        assertEquals(child.exitValue(), VectorModule.RestartStatus, output)
        assert(at.toFile.isFile, "the CLI boundary did not keep the record")
      finally if child.isAlive then { child.destroyForcibly().waitFor(); () }

      val refused = Fixtures.testJvm("scallama.Main", "generate", "--model", file.path.toString, "--backend", "cpu",
        "--prompt", "abc", "--max-tokens", "1")
      for name <- Seq("SCALLAMA_LAUNCHER", "SCALLAMA_VECTOR", "SCALLAMA_VECTOR_RECORD") do refused.environment().remove(name)
      val refusedChild = refused.start()
      try
        assert(refusedChild.waitFor(25, TimeUnit.SECONDS), "the refused load did not finish")
        val output = new String(refusedChild.getInputStream.readAllBytes(), UTF_8)
        assertEquals(refusedChild.exitValue(), 2, output)
        assert(output.contains(s"--add-modules=${VectorModule.Module}"), output)
      finally if refusedChild.isAlive then { refusedChild.destroyForcibly().waitFor(); () }
    }
  }

  test("the reserved status and the option of the refusal") {
    assertEquals(VectorModule.RestartStatus, 75)
    assertEquals(VectorModule.Module, "jdk.incubator.vector")
  }

  test("the launcher uses the engine's restart status and load defaults") {
    val launcher = Files.readString(Path.of("bin/scallama"))
    assert(launcher.contains(s"(( status == ${VectorModule.RestartStatus} ))"))
    val options = EngineOptions()
    val parsed = EngineArgs(Args.parse(Nil), EngineArgs.DefaultParallel)
    assertEquals(parsed.parallel, options.parallel)
    assertEquals(parsed.gpu, options.gpu)
    assertEquals(parsed.assistantMinConfidence, options.assistantMinConfidence)
    assertEquals(EngineArgs(Args.parse(List("--assistant", "auto")), EngineOptions.DefaultServerSlots).parallel, options.parallel)
    assert(launcher.contains(s"""slots=${options.parallel} context="" gpu=${options.gpu} """))
    val slots = EngineOptions.DefaultServerSlots
    assert(launcher.contains(s"bench) slots=$slots ;;"))
    assert(launcher.contains(s"tune) if $$paged; then slots=$slots; else slots=${Tune.Slots}; fi ;;"))
    assert(launcher.linesIterator.exists(line => line.trim.startsWith("serve)") && line.contains(s"then slots=$slots;")))
  }
