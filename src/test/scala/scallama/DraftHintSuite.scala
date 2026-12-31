package scallama

import scallama.backend.KvCacheType
import scallama.model.ModelStore
import java.nio.file.{Files, Path}

/** The model that may draft for another, looked for in a store that is made up here. */
class DraftHintSuite extends MadeUpStore:
  private def words(n: Int) = Seq.tabulate(n)(i => s"w$i")

  /** A model of `megabytes` whose header names a family, a tokenizer, a vocabulary of `tokens` words and the token that ends a text. */
  private def model(family: String, megabytes: Int, tokens: Int = 300, eos: Int = 2, tokenizer: String = "gpt2", more: (String, String | Int | Seq[String])*): Array[Byte] =
    val header = gguf((Seq[(String, String | Int | Seq[String])](
      "general.architecture" -> family, "tokenizer.ggml.model" -> tokenizer, "tokenizer.ggml.tokens" -> words(tokens), "tokenizer.ggml.eos_token_id" -> eos) ++ more)*)
    java.util.Arrays.copyOf(header, megabytes << 20)

  private def lib(name: String) = s"registry.ollama.ai/library/$name"

  private val key = DraftKey("target", "plain", true, 128)
  private val won = DraftTrial.Rates(100, 130, 132, 100)
  private val lost = DraftTrial.Rates(100, 82, 80, 100)
  private def entry(path: Path, parts: Int = 1) = DraftRecords.Entry(path.toString, ModelStamp.read(path, parts).get,
    key.run, "paired", key.lookup, won, 90)

  store.test("only a measured win names a draft, even when the fastest is the largest") { root =>
    val small = entry(Files.writeString(root.resolve("small"), "x")).copy(rates = DraftTrial.Rates(100, 120, 120, 100))
    val large = entry(Files.writeString(root.resolve("large"), "x" * 100))
    val result = DraftHint.suggest(key, Seq(small, large), 4, Nil).get
    assert(result.contains(s"--draft ${large.name} --parallel 4") && result.contains("30.0% faster"), result)
    assert(result.contains("one active request") && result.contains("prompt lookup") && result.contains("shorten the context"))
    assertEquals(DraftHint.suggest(key.copy(run = "changed"), Seq(large), 4, Nil), None)
    assertEquals(DraftHint.suggest(key, Nil, 1, Nil), None)
    assertEquals(DraftHint.suggest(key, Seq(large.copy(accepted = 0)), 1, Nil), None)
    val close = large.copy(rates = DraftTrial.Rates(100, 103, 104, 100))
    assertEquals(DraftHint.suggest(key, Seq(close, small.copy(rates = lost)), 1, Nil), None)
    Files.delete(root.resolve("large"))
    assert(DraftHint.suggest(key, Seq(small, large), 1, Nil).exists(_.contains(small.name)))
  }

  store.test("with an explicit draft its own measured loss is reported") { root =>
    val measured = entry(Files.writeString(root.resolve("small"), "x")).copy(rates = lost, lookup = false)
    val result = DraftHint.active(key.copy(run = "paired"), Seq(measured)).get
    assert(result.contains("18.0% slower") && result.contains("plain steps") && result.contains("shorten the context"), result)
    assertEquals(DraftHint.active(key, Seq(measured)), None)
  }

  store.test("a changed second part retires the measurement even if the first is still there") { root =>
    val first = Files.writeString(root.resolve("draft-00001-of-00002.gguf"), "first")
    val last = Files.writeString(root.resolve("draft-00002-of-00002.gguf"), "last")
    val measured = entry(first, 2)
    assert(DraftHint.suggest(key, Seq(measured), 1, Nil).isDefined)
    Files.writeString(last, "replacement")
    assertEquals(DraftHint.suggest(key, Seq(measured), 1, Nil), None)
  }

  store.test("a store name must still resolve to the measured file") { root =>
    put(root, lib("tiny/latest"), "model" -> "a".getBytes)
    val file = ModelStore.resolve("tiny", Seq(root)).toOption.get
    val measured = entry(file).copy(name = "tiny")
    assert(DraftHint.suggest(key, Seq(measured), 1, Seq(root)).exists(_.contains("--draft tiny")))
    assertEquals(DraftHint.suggest(key, Seq(measured), 1, Nil), None)
  }

  store.test("a file argument stays on one line and is quoted for a shell") { root =>
    val file = Files.writeString(root.resolve("a ' file"), "x")
    val measured = entry(file)
    val line = DraftHint.suggest(key, Seq(measured), 1, Nil).get
    assert(line.contains("--draft '") && line.contains("a '\\'' file'") && !line.contains("--parallel"), line)
    val unsafe = entry(Files.writeString(root.resolve("a\nfile"), "x"))
    assertEquals(DraftHint.suggest(key, Seq(unsafe), 1, Nil), None)
  }

  store.test("a large model without a measurement gets no draft recommendation") { root =>
    scallama.model.SlidingWindowFixture.modelFile(43, everywhere = true, assistant = true) { file =>
      val path = java.nio.file.Files.copy(file.path, root.resolve("large.gguf"))
      scala.util.Using.resource(new java.io.RandomAccessFile(path.toFile, "rw"))(_.setLength(4L << 30))
      val options = EngineOptions(device = Device.Cpu, assistantAsComes = true)
      scala.util.Using.resource(Engine.load(path.toString, options)) { engine =>
        assertEquals(DraftHint.line(engine, options), None)
      }
    }
  }

  private val takingAssistant = EngineOptions(assistantAsComes = true)

  store.test("a Gemma 4 from Ollama's registry whose copy has no assistant layer is told of it, and of the pull") { root =>
    put(root, lib("gemma4/12b"), "model" -> model("gemma4", 40))
    val said = DraftHint.missingAssistant("gemma4:12b", takingAssistant, false, false, Seq(root)).getOrElse(fail("nothing said"))
    assertEquals(said, Messages.assistantMissing("gemma4:12b"))
    assert(said.contains("no assistant layer") && said.contains("scallama pull gemma4:12b"), said)
    // One request or several together: a Gemma 4 assistant drafts for both, so serve is told too.
    assertEquals(DraftHint.missingAssistant("gemma4:12b", EngineOptions(assistantAsComes = true, parallel = 4), false, false, Seq(root)), Some(said))
    // Nothing is said where the copy is not there, or the engine did not look at it.
    assertEquals(DraftHint.missingAssistant("gemma4:12b", EngineOptions(), false, false, Seq(root)), None)
    assertEquals(DraftHint.missingAssistant("gemma4:12b", takingAssistant, false, false, Nil), None)
    // Nor where the engine drafts after all, or really shares its pages.
    assertEquals(DraftHint.missingAssistant("gemma4:12b", takingAssistant, sharing = false, drafting = true, Seq(root)), None)
    assertEquals(DraftHint.missingAssistant("gemma4:12b", takingAssistant, sharing = true, drafting = false, Seq(root)), None)
  }

  store.test("a copy that has the layer, another family, the assistant itself and a name of Hugging Face are not told") { root =>
    put(root, lib("gemma4/e2b"), "model" -> model("gemma4", 12), "draft" -> model("gemma4-assistant", 1))
    put(root, lib("llama/3b"), "model" -> model("llama", 20))
    put(root, lib("assistant/1b"), "model" -> model("gemma4-assistant", 1))
    put(root, "hf.co/someone/Giny-GGUF/latest", "model" -> model("gemma4", 40))
    for name <- Seq("gemma4:e2b", "llama:3b", "assistant:1b", "hf.co/someone/Giny-GGUF:latest") do
      assertEquals(DraftHint.missingAssistant(name, takingAssistant, false, false, Seq(root)), None, name)
    // A file given by its path is not a copy of the registry's, even where the store is around it.
    val bare = root.resolve("gemma4.gguf")
    java.nio.file.Files.write(bare, model("gemma4", 40))
    assertEquals(DraftHint.missingAssistant(bare.toString, takingAssistant, false, false, Seq(root)), None)
  }

  store.test("what keeps an assistant away by choice is not told as a layer that is missing") { root =>
    put(root, lib("gemma4/12b"), "model" -> model("gemma4", 40))
    val notTaking = Seq(
      EngineOptions(),                                                        // the engine was not asked to choose
      EngineOptions(assistantAsComes = true, exact = true),
      EngineOptions(assistantAsComes = true, stableBatching = true),
      EngineOptions(assistantAsComes = true, draftModel = Some("qwen3:0.6b")),
      EngineOptions(assistantAsComes = true, assistantModel = Some("assistant.gguf")),
      EngineOptions(assistantAsComes = true, device = Device.Cpu),
      EngineOptions(assistantAsComes = true, kvCacheType = KvCacheType.Q8),
    )
    for options <- notTaking do assertEquals(DraftHint.missingAssistant("gemma4:12b", options, false, false, Seq(root)), None, options.toString)
  }
