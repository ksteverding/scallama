package scallama

import scallama.gguf.{GgufFile, GgufSummary}
import java.nio.file.Files

/** What comes in a model's package beside the model, told from headers that are made up
  * here: a decoder that drafts ahead, and encoders and a voice of a kind the engine does not know.
  */
class PairedDecoderSuite extends MadeUpStore:
  private val words = Seq.tabulate(1000)(i => s"word$i")

  private def onDisk[A](bytes: Array[Byte])(read: java.nio.file.Path => A): A =
    val file = Files.createTempFile("scallama-part", ".gguf")
    try
      Files.write(file, bytes)
      read(file)
    finally Files.delete(file)

  private def header(entries: (String, String | Int | Seq[String])*): GgufSummary = onDisk(gguf(entries*))(GgufFile.summary)

  private def model(family: String, more: (String, String | Int | Seq[String])*) =
    header((Seq[(String, String | Int | Seq[String])]("general.architecture" -> family, "tokenizer.ggml.model" -> "gpt2", "tokenizer.ggml.tokens" -> words, "tokenizer.ggml.eos_token_id" -> 7) ++ more)*)

  private val gemma = model("gemma4")
  private val qwen  = model("qwen3")

  test("a Gemma 4 assistant is one, whatever else its header says"):
    assertEquals(PairedDecoder.classify(header("general.architecture" -> "gemma4-assistant"), gemma), PairedDecoder.Assistant)
    assert(PairedDecoder.Assistant.usable)

  test("a bundled assistant with an incompatible header leaves automatic pages available"):
    scallama.model.SlidingWindowFixture.modelFile(9, everywhere = true, assistant = true) { target =>
      onDisk(gguf("general.architecture" -> "gemma4-assistant")) { path =>
        val options = EngineOptions(parallel = 4, assistantAsComes = true)
        scala.util.Using.resource(Engine("target", GgufFile.open(target.path), _ => Some(GgufFile.open(path)), None,
            options, Some(() => backend.CpuBackend()))) { engine =>
          assert(engine.prefixSharing)
          assertEquals(engine.assistantMode, "none")
          assert(engine.assistantLeftOut.exists(_.contains("embedding_length")), engine.assistantLeftOut)
          val stats = server.MetricsReport.json(engine)
          assertEquals(stats("slots")("prefix_sharing_unmet").arr.toList, Nil)
          assertEquals(stats("assistant_left_out").str, engine.assistantLeftOut.get)
        }
      }
    }

  store.test("an idle draft is reported for the layout that one slot would use") { root =>
    for (name, full) <- Seq("full" -> true, "window" -> false) do
      scallama.model.SlidingWindowFixture.modelFile(8, everywhere = full, assistant = true) { model =>
        val bytes = Files.readAllBytes(model.path)
        put(root, s"registry.ollama.ai/library/$name/latest", "model" -> bytes, "draft" -> bytes)
      }
    val builder = Fixtures.testJvm("scallama.IdleDraftProbe")
    builder.environment().put("OLLAMA_MODELS", root.toString)
    val child = builder.start()
    try
      assertWaited(child.waitFor(20, java.util.concurrent.TimeUnit.SECONDS))
      assertEquals(child.exitValue(), 0, new String(child.getInputStream.readAllBytes(), java.nio.charset.StandardCharsets.UTF_8))
    finally if child.isAlive then child.destroyForcibly().waitFor(): Unit
  }

  test("an ordinary model that writes text in the target's vocabulary drafts as a draft model does"):
    assertEquals(PairedDecoder.classify(model("qwen3"), qwen), PairedDecoder.Draft)
    // The family may be another, as with --draft: the vocabulary is what has to be the same.
    assertEquals(PairedDecoder.classify(model("llama"), qwen), PairedDecoder.Draft)
    assert(PairedDecoder.Draft.usable)

  test("a draft model beside a recurrent memory is known and not used"):
    val recurrent = model("qwen35", "qwen35.ssm.state_size" -> 128)
    assertEquals(PairedDecoder.classify(model("qwen35", "qwen35.ssm.state_size" -> 64), recurrent), PairedDecoder.Unfit)
    assertEquals(PairedDecoder.classify(model("qwen3"), recurrent), PairedDecoder.Unfit)
    assertEquals(PairedDecoder.classify(model("lfm3", "lfm3.shortconv.l_cache" -> 3), qwen), PairedDecoder.Unfit)
    assert(!PairedDecoder.Unfit.usable)

  test("a DFlash2 drafts for several requests of a Muse Glimmer by itself"):
    assertEquals(PairedDecoder.classify(model("dflash"), model("muse-glimmer")), PairedDecoder.Block)
    assert(PairedDecoder.Block.together && PairedDecoder.Block.usable)

  test("Inkling 2 Mini's DSpark file classifies as Block and other targets stay Unknown"):
    assertEquals(PairedDecoder.classify(model("dflash"), model("inkling2_loop")), PairedDecoder.Block)
    assertEquals(PairedDecoder.classify(model("dflash"), model("inkling2")), PairedDecoder.Unknown)
    assertEquals(PairedDecoder.classify(model("dflash"), qwen), PairedDecoder.Unknown)

  test("anything else is a decoder of a kind the engine does not know"):
    val unknown = Seq(
      model("dflash"),                                     // a family the engine does not run
      header("general.architecture" -> "qwen3"),           // no vocabulary
      header("tokenizer.ggml.tokens" -> words),            // no family
      model("qwen3", "tokenizer.ggml.eos_token_id" -> 8),  // another end of text (the later entry counts)
      header("general.architecture" -> "qwen3", "tokenizer.ggml.model" -> "gpt2", "tokenizer.ggml.tokens" -> words.take(999), "tokenizer.ggml.eos_token_id" -> 7),
      header("general.architecture" -> "qwen3", "tokenizer.ggml.model" -> "llama", "tokenizer.ggml.tokens" -> words, "tokenizer.ggml.eos_token_id" -> 7),
      model("qwen3", "qwen3.pooling_type" -> 3),           // an embedding model
      model("qwen35", "qwen35.decision.type" -> "kev"),    // a decision model
    )
    for (decoder, i) <- unknown.zipWithIndex do assertEquals(PairedDecoder.classify(decoder, qwen), PairedDecoder.Unknown, i)
    assert(!PairedDecoder.Unknown.usable)

  test("a model without a decoder in its package, and a file given by its path, have none"):
    assertEquals(PairedDecoder.of("/nowhere/at/all.gguf"), None)
    assertEquals(PairedDecoder.usable("nosuch-model:1b"), None)
    assertEquals(PairedDecoder.line("nosuch-model:1b"), None)
    assert(PairedDecoder.asked("nosuch-model:1b").isLeft)

  test("the sentences say what the model comes with, and that it runs without it"):
    assertEquals(Messages.unknownDecoder("bolt:e4b", asked = false), "bolt:e4b comes with a decoder of a kind this engine does not know: it runs without it.")
    assertEquals(
      Messages.unknownDecoder("bolt:e4b", asked = true),
      "bolt:e4b comes with a decoder of a kind this engine does not know: --draft on has nothing to use, and without --draft the model runs alone.",
    )
    val unfit = Messages.unfitDecoder("qwen3.5:0.8b", asked = false)
    assert(unfit.startsWith("qwen3.5:0.8b comes with a draft model, which this engine cannot use for it") && unfit.endsWith(": it runs without it.") && !unfit.contains("\n"), unfit)

  test("an encoder or a voice of an unknown kind is said, and one the engine runs is not"):
    def parts(sees: Boolean, entries: (String, String | Int | Seq[String])*) =
      onDisk(gguf(entries*))(path => scala.util.Using.resource(GgufFile.open(path))(file => UnknownParts.of("eyes:2b", Some(file), sees, hears = false, speaks = false)))
    assertEquals(UnknownParts.of("eyes:2b", None, sees = false, hears = false, speaks = false).lines, Nil)
    assertEquals(parts(sees = true, "clip.vision.projector_type" -> "gemma4v").lines, Nil)
    // A kind the engine knows that it could not open for this model is not an unknown kind.
    assertEquals(parts(sees = false, "clip.projector_type" -> "gemma3").lines, Nil)
    val unknown = parts(sees = false, "clip.vision.projector_type" -> "siglip9", "clip.audio.projector_type" -> "whisper9", "clip.gen.audio.projector_type" -> "codec9")
    assertEquals(unknown.lines, Seq(
      "eyes:2b comes with an encoder for images of a kind this engine does not know (siglip9): it runs without it.",
      "eyes:2b comes with an encoder for sound of a kind this engine does not know (whisper9): it runs without it.",
      "eyes:2b comes with a voice of a kind this engine does not know (codec9): it runs without it.",
    ))
    // A request that needs the part is refused with what the model lacks and why.
    assertEquals(unknown.noImages, Some("eyes:2b cannot be given images or video: it comes with an encoder for images of a kind this engine does not know (siglip9)."))
    assertEquals(unknown.noSound, Some("eyes:2b cannot be given sound: it comes with an encoder for sound of a kind this engine does not know (whisper9)."))
    assertEquals(unknown.noSpeech, Some("eyes:2b does not speak: it comes with a voice of a kind this engine does not know (codec9)."))
    assertEquals((UnknownParts.Nothing.lines, UnknownParts.Nothing.noImages), (Nil, None))
    assertEquals(parts(sees = false, "clip.projector_type" -> "lfm2").lines.length, 1)

object IdleDraftProbe:
  def main(args: Array[String]): Unit =
    val server = EngineOptions(parallel = 4, assistantAsComes = true)
    for (ref, pages) <- Seq("full" -> true, "window" -> false) do
      require(Speculation.idle(ref, server))
      require(Speculation.idle(ref, server, sharing = pages))
      require(Speculation.idle(ref, server.copy(prefixSharing = Some(true))) == !pages)
      require(!Speculation.idle(ref, server.copy(parallel = 1)))
      require(!Speculation.idle(ref, server.copy(stableBatching = true)))
