package scallama

import scallama.backend.KvCacheType
import scallama.model.{ModelStore, StoredModel}
import java.nio.file.Path

/** The model that may draft for another, looked for in a store that is made up here. */
class DraftHintSuite extends MadeUpStore:
  private def words(n: Int) = Seq.tabulate(n)(i => s"w$i")

  /** A model of `megabytes` whose header names a family, a tokenizer, a vocabulary of `tokens` words and the token that ends a text. */
  private def model(family: String, megabytes: Int, tokens: Int = 300, eos: Int = 2, tokenizer: String = "gpt2", more: (String, String | Int | Seq[String])*): Array[Byte] =
    val header = gguf((Seq[(String, String | Int | Seq[String])](
      "general.architecture" -> family, "tokenizer.ggml.model" -> tokenizer, "tokenizer.ggml.tokens" -> words(tokens), "tokenizer.ggml.eos_token_id" -> eos) ++ more)*)
    java.util.Arrays.copyOf(header, megabytes << 20)

  private def lib(name: String) = s"registry.ollama.ai/library/$name"

  private def candidateFor(root: Path, name: String): Option[String] =
    val models = ModelStore.stored(Seq(root))
    models.find(_.name == name).flatMap(target => DraftHint.candidate(target.weights, models))

  store.test("the smallest model of the same family and vocabulary is named, and nothing else is") { root =>
    put(root, lib("family/14b"), "model" -> model("qwen3", 60))
    put(root, lib("family/4b"), "model" -> model("qwen3", 12))                       // more than a tenth of the target
    put(root, lib("family/1.7b"), "model" -> model("qwen3", 6))
    put(root, lib("family/0.6b"), "model" -> model("qwen3", 2))
    put(root, lib("other/0.5b"), "model" -> model("llama", 1))                       // another family
    put(root, lib("words/0.5b"), "model" -> model("qwen3", 1, tokens = 301))         // another vocabulary
    put(root, lib("ends/0.5b"), "model" -> model("qwen3", 1, eos = 3))               // another end of text
    put(root, lib("pieces/0.5b"), "model" -> model("qwen3", 1, tokenizer = "llama")) // another tokenizer
    put(root, lib("vectors/0.5b"), "model" -> model("qwen3", 1, more = "qwen3.pooling_type" -> 3)) // not a model that writes
    put(root, lib("broken/latest"), "model" -> "not a model".getBytes)
    assertEquals(candidateFor(root, "family:14b"), Some("family:0.6b"))
    // The smaller models have nothing a tenth of their size.
    assertEquals(candidateFor(root, "family:1.7b"), None)
    assertEquals(candidateFor(root, "other:0.5b"), None)
  }

  store.test("a draft that is too large a share of the target is not named (llama3.2 shape)") { root =>
    put(root, lib("llama/3b"), "model" -> model("llama", 20))
    put(root, lib("llama/1b"), "model" -> model("llama", 13))
    assertEquals(candidateFor(root, "llama:3b"), None)
  }

  store.test("a model exactly at the share bound is named") { root =>
    put(root, lib("family/10b"), "model" -> model("qwen3", 10))
    put(root, lib("family/1b"), "model" -> model("qwen3", 1))
    assertEquals(candidateFor(root, "family:10b"), Some("family:1b"))
  }

  store.test("a split target counts with all its parts") { root =>
    put(root, lib("family/0.6b"), "model" -> model("qwen3", 2))
    def part(no: Int, megabytes: Int, more: (String, String | Int | Seq[String])*) =
      val header = gguf((Seq[(String, String | Int | Seq[String])]("split.no" -> no, "split.count" -> 2, "split.tensors.count" -> 0) ++ more)*)
      java.nio.file.Files.write(root.resolve(s"large-0000${no + 1}-of-00002.gguf"), java.util.Arrays.copyOf(header, megabytes << 20))
    val first = part(0, 1, "general.architecture" -> "qwen3", "tokenizer.ggml.model" -> "gpt2", "tokenizer.ggml.tokens" -> words(300), "tokenizer.ggml.eos_token_id" -> 2)
    part(1, 40)
    assertEquals(DraftHint.candidate(first, ModelStore.stored(Seq(root))), Some("family:0.6b"))
  }

  store.test("a split draft counts with all its parts") { root =>
    def part(no: Int, megabytes: Int, more: (String, String | Int | Seq[String])*) =
      val header = gguf((Seq[(String, String | Int | Seq[String])]("split.no" -> no, "split.count" -> 2, "split.tensors.count" -> 0) ++ more)*)
      java.nio.file.Files.write(root.resolve(s"small-0000${no + 1}-of-00002.gguf"), java.util.Arrays.copyOf(header, megabytes << 20))
    put(root, lib("family/14b"), "model" -> model("qwen3", 60))
    val target = ModelStore.stored(Seq(root)).head.weights
    val first = part(0, 1, "general.architecture" -> "qwen3", "tokenizer.ggml.model" -> "gpt2", "tokenizer.ggml.tokens" -> words(300), "tokenizer.ggml.eos_token_id" -> 2)
    for (megabytes, expected) <- Seq(2 -> Some("small"), 12 -> None) do
      part(1, megabytes)
      assertEquals(DraftHint.candidate(target, Seq(StoredModel("small", 0L, first, None))), expected, clues(megabytes))
  }

  test("withinShare allows exactly the bound and rejects one byte over") {
    assert(DraftHint.withinShare(10, 100))
    assert(!DraftHint.withinShare(11, 100))
  }

  store.test("a store without a match, and a target that cannot be read, name nothing") { root =>
    put(root, lib("alone/14b"), "model" -> model("qwen3", 40))
    put(root, lib("other/1b"), "model" -> model("llama", 1))
    assertEquals(candidateFor(root, "alone:14b"), None)
    assertEquals(DraftHint.candidate(root.resolve("nothing.gguf"), ModelStore.stored(Seq(root))), None)
    assertEquals(DraftHint.candidate(ModelStore.stored(Seq(root)).head.weights, Nil), None)
  }

  store.test("a target whose header does not say its vocabulary gets no name") { root =>
    put(root, lib("bare/14b"), "model" -> java.util.Arrays.copyOf(gguf("general.architecture" -> "qwen3"), 40 << 20))
    put(root, lib("bare/0.6b"), "model" -> java.util.Arrays.copyOf(gguf("general.architecture" -> "qwen3"), 1 << 20))
    assertEquals(candidateFor(root, "bare:14b"), None)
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
