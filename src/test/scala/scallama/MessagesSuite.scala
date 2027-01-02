package scallama

import scallama.Fixtures.ok
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.CpuBackend
import scallama.gguf.GgufFile
import scallama.sampling.SamplingParams
import scallama.server.HttpError
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.Files
import java.util.concurrent.TimeUnit
import scala.concurrent.duration.Duration
import scala.util.Using

/** What a user reads when a command goes wrong: plain sentences, with no class name and no "requirement failed". */
class MessagesSuite extends munit.FunSuite:
  override val munitTimeout = Duration(2, "min")

  /** A tiny decoder with speech markers and a zero-weight voice that never draws its end code. */
  private def withVoice(use: (GgufFile, GgufFile) => Unit): Unit =
    val markers = Seq("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|audio_start|>", "<|mixed_start|>", "<|text_end|>")
    val dim = 4
    val trained = "llama.context_length"
    val decoder = MadeUpGguf.decoderMetadata("llama", dim, 1,
      "tokenizer.ggml.model" -> Meta.Str("gpt2"),
      "tokenizer.ggml.tokens" -> Meta.Strings(markers ++ Seq("a", "e")),
      "tokenizer.ggml.token_type" -> Meta.Ints(Seq.fill(markers.length)(3) ++ Seq(1, 1)),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(0),
    ).map { (key, value) => key -> (if key == trained then Meta.Num(4096) else value) }
    val voice = Seq(
      "clip.gen.audio.projector_type" -> Meta.Str("lfm3a_gen"),
      "clip.gen.audio.embedding_length" -> Meta.Num(2),
      "clip.gen.audio.attention.head_count" -> Meta.Num(1),
      "clip.gen.audio.attention.head_count_kv" -> Meta.Num(1),
      "clip.gen.audio.block_count" -> Meta.Num(0),
      "clip.gen.audio.sampling.temp" -> Meta.Real(0f),
    )
    val code = Seq(
      Tensor("blk.0.ffn_up.weight", Seq(2, 2)),
      Tensor("proj_in.weight", Seq(24, dim)), Tensor("proj_in.bias", Seq(24)),
      Tensor("output_norm.weight", Seq(2)),
      Tensor("embd.weight", Seq(12, 2, 2)), Tensor("head_norm.weight", Seq(12, 2)),
      Tensor("mask_embd", Seq(2)), Tensor("out_embd.weight", Seq(24, dim)),
    )
    val spectrum = 1282
    val wave = Seq(
      Tensor("quant.first.codebook.weight", Seq(1, 1)),
      Tensor("quant.first.out_proj.weight", Seq(2, 12)), Tensor("quant.first.out_proj.bias", Seq(2)),
      Tensor("tfm.in_proj.weight", Seq(2, 2)), Tensor("tfm.in_proj.bias", Seq(2)),
      Tensor("tfm.out_proj.weight", Seq(spectrum, 2)), Tensor("tfm.out_proj.bias", Seq(spectrum)),
      Tensor("tfm.output_norm.weight", Seq(2)),
    )
    val convolution = Seq(
      Tensor("conv_pw1.weight", Seq(6, 2)), Tensor("conv_dw.weight", Seq(2, 2)), Tensor("conv_pw2.weight", Seq(2, 2)),
    ) ++ Seq("ln1", "ln2", "attn_post_norm", "ffn_post_norm").map(name => Tensor(s"$name.weight", Seq(2))) ++
      Seq("ffn_up", "ffn_gate", "ffn_down").map(name => Tensor(s"$name.weight", Seq(2, 2)))
    val tensors = code.map(t => t.copy(name = s"a.gen.code.${t.name}")) ++
      wave.map(t => t.copy(name = s"a.gen.wav.${t.name}")) ++
      convolution.map(t => t.copy(name = s"a.gen.wav.tfm.blk.0.${t.name}"))
    MadeUpGguf.withFile(decoder, MadeUpGguf.denseDecoder(dim)) { model =>
      MadeUpGguf.withFile(voice, tensors)(projector => use(model, projector))
    }

  test("a capped CLI read-out reports the cut alongside the saved audio"):
    withVoice { (model, projector) =>
      val output = Files.createTempFile("cut-reading", ".wav")
      try
        val builder = Fixtures.testJvm("scallama.Main", "run", model.path.toString, "Please read this aloud.",
          "--backend", "cpu", "--projector", projector.path.toString, "--json", "--read-out", output.toString)
        for name <- Seq("SCALLAMA_LAUNCHER", "SCALLAMA_VECTOR_RECORD", "SCALLAMA_VECTOR") do builder.environment().remove(name)
        val child = builder.start()
        try
          assertWaited(child.waitFor(90, TimeUnit.SECONDS), "read-out did not finish")
          val report = new String(child.getInputStream.readAllBytes(), UTF_8)
          assertEquals(child.exitValue(), 0, report)
          assert(Files.size(output) > 44, report)
          // Ignore indented startup progress. The save summary and cut notice are both user diagnostics.
          val diagnostics = report.linesIterator.filter(line => line.nonEmpty && !line.head.isWhitespace).toList
          val (saved, other) = diagnostics.partition(_.endsWith(output.toString))
          assertEquals(saved.size, 1, report)
          assert(other.nonEmpty, report)
        finally if child.isAlive then { child.destroyForcibly().waitFor(); () }
      finally Files.deleteIfExists(output): Unit
    }

  test("a spoken answer stops when the tokenizer EOS is drawn"):
    withVoice { (model, projector) =>
      val options = EngineOptions(device = Device.Cpu, contextSize = 64)
      val scores = Iterator.fill(18)(6) ++ Iterator.continually(0)
      val backend = new CpuBackend():
        override def read(src: Buf, offset: Int, dst: Array[Float]): Unit =
          if dst.length == 8 then
            // Six words followed by twelve speech frames, then EOS at the next text step.
            java.util.Arrays.fill(dst, 0f)
            dst(scores.next()) = 1f
          else super.read(src, offset, dst)
      Using.resource(new Engine("spoken-stop", model, _ => None, Some(projector), options, Some(() => backend))) { engine =>
        val said = engine.completeAloud(CompletionRequest(Prompt.Raw("a"), SamplingParams.Greedy, maxTokens = 20))().ok
        assert(said.samples.nonEmpty)
        assertEquals(said.finish, FinishReason.Stop)
      }
    }

  test("sharing fallback names the reasons and says only that KV pages are private to each slot") {
    val reasons = Seq("a draft model", "borrowed KV")
    assertEquals(Messages.sharingSaid(PrefixSharing(Some(true), reasons), Nil),
      Seq("--prefix-sharing does not apply with a draft model, borrowed KV. This engine keeps its ordinary cache and shares no KV pages between slots."))
    assertEquals(Messages.sharingSaid(PrefixSharing(Some(true), Nil), Seq("prompt replay no longer uses full-pass boundaries")),
      Seq("Shared KV pages are on (--prefix-sharing on).", "With --prefix-sharing, prompt replay no longer uses full-pass boundaries."))
    assertEquals(Messages.sharingSaid(PrefixSharing(None, Seq("recurrent memory"), copies = true), Nil),
      Seq("The engine keeps the ordinary cache: recurrent memory.", "Requests that start the same still read it once: a slot copies the beginning from another."))
    assertEquals(Messages.sharingRefusal(reasons), "--prefix-sharing does not apply with a draft model, borrowed KV.")
  }

  test("a failed require loses its prefix, and says so to an HTTP client as the request's fault") {
    val failed = intercept[IllegalArgumentException](require(false, "parallel must be 1 to 32"))
    assertEquals(failed.getMessage, "requirement failed: parallel must be 1 to 32")
    assert(Messages.isRequire(failed))
    assertEquals(Messages.text(failed), "parallel must be 1 to 32")
    assertEquals(HttpError.failure(failed), HttpError(400, "invalid_request", "parallel must be 1 to 32"))
    assert(!Messages.isRequire(IllegalArgumentException("something else")))
  }

  test("any other failure is the server's, in its own words and without its class") {
    assertEquals(HttpError.failure(IllegalStateException("the engine is closed")), HttpError(500, "internal_error", "the engine is closed"))
    val silent = HttpError.failure(NullPointerException())
    assertEquals(silent.status, 500)
    assert(!silent.message.contains("NullPointerException"), silent.message)
    assertEquals(Messages.text(IllegalArgumentException("requirement failed")), "something failed that has no message of its own")
  }

  test("a full heap names SCALLAMA_HEAP and a size twice the one that was too small") {
    val said = Messages.heapFull(6L << 30)
    assert(said.contains("it is 6g") && said.contains("SCALLAMA_HEAP=12g") && said.contains("--context"), said)
    assert(!said.contains("\n") && !said.contains("OutOfMemoryError"), said)
  }

  test("memory outside the heap is not said to be the heap's, and a larger heap is not offered for it") {
    for heap <- Seq(OutOfMemoryError("Java heap space"), OutOfMemoryError("GC overhead limit exceeded"), OutOfMemoryError()) do
      assertEquals(Messages.outOfMemory(heap, 6L << 30), Messages.heapFull(6L << 30))
    for native <- Seq("Unable to allocate 1073741824 bytes", "unable to create native thread: possibly out of memory or process/resource limits reached", "Cannot reserve 64 bytes of direct buffer memory") do
      val said = Messages.outOfMemory(OutOfMemoryError(native), 6L << 30)
      assert(said.contains(native) && !said.contains("heap is full") && said.contains("does not help"), said)
  }

  test("a server that cannot listen keeps the operating system's reason, and a name with no address says so") {
    assertEquals(Messages.cannotListen("203.0.113.1", 8099, java.net.BindException("Cannot assign requested address")),
      "cannot listen on 203.0.113.1 port 8099: Cannot assign requested address. Check that the address is this machine's (--host), and that nothing else holds the port (--port).")
    // A taken port is not recognized by the English words of the reason: the reason itself is kept.
    assertEquals(Messages.cannotListen("127.0.0.1", 8080, java.net.BindException("Address already in use")),
      "cannot listen on 127.0.0.1 port 8080: Address already in use. Check that the address is this machine's (--host), and that nothing else holds the port (--port).")
    assert(Messages.cannotListen("nosuch.invalid", 8080, java.net.UnknownHostException("nosuch.invalid")).startsWith("there is no address for 'nosuch.invalid', so port 8080 cannot be listened on: "))
  }

  test("a URL brackets an IPv6 address") {
    assertEquals(Messages.httpUrl("127.0.0.1", 8080, "/stats"), "http://127.0.0.1:8080/stats")
    assertEquals(Messages.httpUrl("::1", 8080, "/stats"), "http://[::1]:8080/stats")
    assertEquals(Messages.httpUrl("localhost", 9, "/v1"), "http://localhost:9/v1")
  }

  test("a file that is missing is its path after a plain statement") {
    assertEquals(Messages.missingFile("/tmp/none.png"), "no such file: /tmp/none.png")
  }

  test("a context above what the model was trained for is said to be lowered, and one that is kept needs no word") {
    assertEquals(Messages.contextLowered(65536, 40960), Some("--context 65536 is more than this model was trained for: the context is lowered to 40960 positions."))
    assertEquals(Messages.contextLowered(4096, 4096), None)
    assertEquals(Messages.contextLowered(2048, 4096), None)
  }

  test("a size of parked conversations that is not whole MiB at or above 0 is ignored, and says so in one line") {
    assertEquals(Messages.parkedBytes("2048"), Right(2048L << 20))
    assertEquals(Messages.parkedBytes("0"), Right(0L))
    assertEquals(Messages.parkedBytes((Long.MaxValue >> 20).toString), Right((Long.MaxValue >> 20) << 20))
    for value <- Seq("", " ", "-1", "10.5", "eight", ((Long.MaxValue >> 20) + 1).toString, Long.MaxValue.toString) do
      val said = Messages.parkedBytes(value).fold(identity, bytes => fail(s"parsed as $bytes"))
      assert(said.contains(Messages.ParkedVariable) && said.contains(s"'$value'") && said.contains("ignored") && said.contains(s"from 0 to ${Long.MaxValue >> 20}"), said)
    val twoLines = Messages.parkedBytes("eight\nmore").fold(identity, bytes => fail(s"parsed as $bytes"))
    assert(!twoLines.contains('\n') && twoLines.contains("eight\\u000amore"), twoLines)
  }

  test("an unknown command is one line that names it and the help") {
    assertEquals(Messages.unknownCommand("servee"), "unknown command 'servee' (scallama help all lists the commands)")
  }

  test("a lens, an embedding and a decision say what they read in one pass, not the context") {
    val said = Rejection.PassOverflow(4514, 4096).message
    assertEquals(said, "the text is 4514 tokens, and the most this model reads in one pass is 4096 (a larger --context does not change that)")
    assertEquals(Rejection.PassOverflow(1, 1).code, "context_length_exceeded")
  }

  test("a card without room says that other programs take memory too, and what to try") {
    assert(Messages.otherPrograms.contains("nvidia-smi") && Messages.otherPrograms.contains("--kv-cache q8") && Messages.otherPrograms.contains("--context"))
    val error = scallama.cuda.CudaError("out of GPU memory: needed 1 MB", outOfMemory = true)
    assert(error.outOfMemory && !scallama.cuda.CudaError("cuInit failed").outOfMemory)
  }

  test("the names a template can constrain are told with the rule, and the name that broke it") {
    val said = StrictToolFormat.QwenJson.nameProblem("get weather!")
    assertEquals(said, "the tool name 'get weather!' cannot be constrained on this template: it has to be 1 to 64 characters: letters, digits, '_' and '-'")
    for format <- StrictToolFormat.values.filter(_ != StrictToolFormat.Unsupported) do
      assert(format.nameProblem("x").contains(format.nameRule))
  }
