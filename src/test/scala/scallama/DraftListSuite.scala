package scallama

import scallama.MadeUpGguf.{Meta as Field, decoderMetadata, denseDecoder}
import scallama.cuda.FileStore
import scallama.model.ModelStore
import java.nio.file.{Files, Path, StandardCopyOption}
import scala.util.Using

class DraftListSuite extends MadeUpStore:
  import Field.*

  private val words = Seq("<s>", "</s>", "<|im_end|>", "<pad>", "a", "bc", "Ġ", "é")
  private val types = Seq(3, 3, 3, 3, 1, 1, 1, 1)
  private val tokenizer: Map[String, Field] = Map(
    "tokenizer.ggml.model" -> Str("gpt2"),
    "tokenizer.ggml.tokens" -> Strings(words),
    "tokenizer.ggml.token_type" -> Ints(types),
    "tokenizer.ggml.bos_token_id" -> Num(0),
    "tokenizer.ggml.eos_token_id" -> Num(1),
    "tokenizer.ggml.eos_token_ids" -> Ints(Seq(1, 2)),
    "tokenizer.ggml.eot_token_id" -> Num(2),
    "tokenizer.ggml.padding_token_id" -> Num(3),
  )
  private def withPair(left: String, right: String): Map[String, Field] =
    tokenizer.updated("tokenizer.ggml.tokens", Strings(words.updated(4, left).updated(5, right)))
  private val swapped = withPair("bc", "a")

  private def file(fields: Map[String, Field] = tokenizer, family: String = "llama", dim: Int = 4, rows: Int = 8): Array[Byte] =
    val tensors = denseDecoder(dim).map(t => if t.name == "token_embd.weight" then t.copy(dims = Seq(rows, dim)) else t)
    MadeUpGguf.bytes(decoderMetadata(family, dim, 1, fields.toSeq*), tensors)

  private def save(root: Path, name: String, bytes: Array[Byte]): Unit =
    put(root, s"registry.ollama.ai/library/$name/latest", "model" -> bytes)

  private def weights(root: Path, name: String): Path =
    ModelStore.resolve(name, Seq(root)).fold(why => fail(why), identity)

  private def matches(root: Path, target: String = "target"): Seq[DraftList.Match] =
    DraftList.find(target, Seq(root), FileStore(Some(root.resolve("cache")))).matches

  store.test("both stores contribute, even across families, and the first store decides a repeated name") { root =>
    val first = root.resolve("first")
    val second = root.resolve("second")
    val small = file(family = "qwen3")
    val large = file(dim = 48)
    save(first, "target", file(dim = 64))
    save(first, "large", large)
    save(first, "shadow", file(swapped))
    save(second, "shadow", file())
    save(second, "broken", Array[Byte](1, 2, 3))
    put(second, "hf.co/owner/small/Q4_K_M", "model" -> small)
    val found = DraftList.find("target", Seq(first, second), FileStore(Some(root.resolve("cache")))).matches
    assertEquals(found.map(_.name), Seq("hf.co/owner/small:Q4_K_M", "large:latest"))
    assertEquals(found.map(_.bytes), Seq(small.length.toLong, large.length.toLong))
    assert(found.forall(_.notes.isEmpty))
  }

  store.test("ordinary tokens, tokenizer kind and the end token must agree, and no ID that only the target reads") { root =>
    save(root, "target", file())
    val different = Seq(
      "swapped" -> swapped,
      "boundary" -> withPair("ab", "c"),
      "kind" -> tokenizer.updated("tokenizer.ggml.model", Str("llama")),
      "control" -> tokenizer.updated("tokenizer.ggml.token_type", Ints(types.updated(2, 1))),
      "missing" -> (tokenizer - "tokenizer.ggml.tokens"),
      "untyped" -> (tokenizer - "tokenizer.ggml.token_type"),
      "eos" -> tokenizer.updated("tokenizer.ggml.eos_token_id", Num(2)),
    )
    val alike = Seq(
      "bos" -> tokenizer.updated("tokenizer.ggml.bos_token_id", Num(3)),
      "ends" -> tokenizer.updated("tokenizer.ggml.eos_token_ids", Ints(Seq(1, 3))),
      "padding" -> (tokenizer - "tokenizer.ggml.padding_token_id"),
      "short" -> tokenizer.updated("tokenizer.ggml.token_type", Ints(types.init)),
      "turn" -> tokenizer.updated("tokenizer.ggml.eot_token_id", Num(3)),
      "types" -> tokenizer.updated("tokenizer.ggml.token_type", Ints(types :+ 3)),
    )
    for (name, fields) <- different ++ alike do save(root, name, file(fields))
    assertEquals(matches(root).map(_.name).sorted, alike.map((name, _) => s"$name:latest"))
  }

  store.test("both models must generate causal text, rewind and have a row for each token") { root =>
    save(root, "target", file())
    val unsuitable = Seq(
      "narrow" -> file(rows = 7),
      "wide" -> file(rows = 9),
      "embedding" -> file(tokenizer.updated("llama.pooling_type", Num(1))),
      "noncausal" -> file(tokenizer.updated("llama.attention.causal", Bool(false))),
      "decision" -> file(tokenizer.updated("llama.decision.type", Str("kev"))),
      "recurrent" -> file(tokenizer ++ Map("lfm2.shortconv.l_cache" -> Num(3), "lfm2.attention.head_count_kv" -> Ints(Seq(0))), family = "lfm2"),
    )
    for (name, bytes) <- unsuitable do
      save(root, name, bytes)
      intercept[UsageError](matches(root, name)): Unit
    assertEquals(matches(root), Nil)
  }

  store.test("a different attention cap leaves the match visible with a warning") { root =>
    save(root, "target", file(dim = 64))
    save(root, "capped", file(tokenizer.updated("llama.attn_logit_softcapping", Real(30f))))
    val found = matches(root)
    assertEquals(found.map(_.name), Seq("capped:latest"))
    assert(found.head.notes.exists(_.toLowerCase.contains("cap")), found.head.notes)
  }

  store.test("a target given by path and all its aliases are excluded, and a draft is listed once") { root =>
    def alias(name: String): Path =
      val path = weights(root, name)
      val other = s"$name-copy"
      save(root, other, file())
      val copy = weights(root, other)
      Files.delete(copy)
      Files.createLink(copy, path)
    save(root, "target", file(dim = 64))
    save(root, "small", file())
    val target = alias("target")
    alias("small"): Unit
    val names = matches(root, target.toString).map(_.name)
    assertEquals(names.size, 1)
    assert(Set("small:latest", "small-copy:latest")(names.head), names)
  }

  store.test("replacing a file with one of the same size and timestamp invalidates a cached match") { root =>
    save(root, "target", file(dim = 64))
    save(root, "draft", file())
    val path = weights(root, "draft")
    val replacement = Files.write(root.resolve("replacement"), file(swapped))
    assertEquals(Files.size(replacement), Files.size(path))
    Files.setLastModifiedTime(replacement, Files.getLastModifiedTime(path))
    assertEquals(matches(root).map(_.name), Seq("draft:latest"))
    assert(Using.resource(Files.walk(root.resolve("cache")))(_.anyMatch(p => Files.isRegularFile(p))))
    Files.move(replacement, path, StandardCopyOption.REPLACE_EXISTING)
    assertEquals(matches(root), Nil)
  }

  store.test("a listed pair runs on the processor and matches greedy generation by the target alone") { root =>
    model.SlidingWindowFixture.modelFile(3, everywhere = true, assistant = true, constantOutput = true) { target =>
      model.SlidingWindowFixture.modelFile(4, everywhere = true, assistant = true, constantOutput = true) { draft =>
        save(root, "small", Files.readAllBytes(draft.path))
      }
      val found = DraftList.find(target.path.toString, Seq(root), FileStore(None))
      assertEquals(found.matches.map(_.name), Seq("small:latest"))
      assert(DraftList.text(found).contains("small:latest"))
      assertEquals(DraftList.asJson(found)(0)("name").str, "small:latest")
      val path = ModelStore.resolve(found.matches.head.name, Seq(root)).toOption.get
      def run(small: Option[String]): CompletionResult =
        val options = EngineOptions(device = Device.Cpu, contextSize = 24, draftModel = small, draftMinConfidence = 0)
        Using.resource(Engine.load(target.path.toString, options)) { engine =>
          val request = CompletionRequest(Prompt.Raw("abc"), sampling.SamplingParams.Greedy, 10, pastEnd = true)
          engine.complete(request)().fold(e => fail(e.message), identity)
        }
      val plain = run(None)
      val paired = run(Some(path.toString))
      assert(paired.acceptedDraftTokens > 0)
      assertEquals(paired.text, plain.text)
      assertEquals(paired.completionTokens, 10)
    }
  }

  store.test("a split target counts all its files and changing the last invalidates a cached match") { root =>
    save(root, "small", file())
    val tensors = denseDecoder(64)
    val first = root.resolve("large-00001-of-00002.gguf")
    val last = root.resolve("large-00002-of-00002.gguf")
    val settings = decoderMetadata("llama", 64, 1, tokenizer.toSeq*)
    Files.write(first, MadeUpGguf.bytes(settings ++ MadeUpGguf.splitNumbers(0, 2, tensors.size), Nil))
    def finish(rows: Int): Unit =
      val changed = tensors.map(t => if t.name == "token_embd.weight" then t.copy(dims = Seq(rows, 64)) else t)
      Files.write(last, MadeUpGguf.bytes(MadeUpGguf.splitNumbers(1, 2, tensors.size), changed)): Unit
    finish(8)
    assertEquals(matches(root, first.toString).map(_.name), Seq("small:latest"))
    assertEquals(matches(root, first.toString).map(_.name), Seq("small:latest"))
    finish(9)
    assert(intercept[UsageError](matches(root, first.toString)).message.contains("9"))
  }

  store.test("a later part replaced while opening the header cannot lend its identity to the old mapping") { root =>
    val tables = denseDecoder(4)
    val first = root.resolve("draft-00001-of-00002.gguf")
    val last = root.resolve("draft-00002-of-00002.gguf")
    val settings = decoderMetadata("llama", 4, 1, tokenizer.toSeq*)
    Files.write(first, MadeUpGguf.bytes(settings ++ MadeUpGguf.splitNumbers(0, 2, tables.size), Nil))
    val bytes = MadeUpGguf.bytes(MadeUpGguf.splitNumbers(1, 2, tables.size), tables)
    Files.write(last, bytes)
    val replacement = Files.write(root.resolve("new"), bytes)
    def replace(path: Path) =
      val header = scallama.gguf.GgufFile.draftHeader(path)
      Files.move(replacement, last, StandardCopyOption.REPLACE_EXISTING)
      header
    intercept[IllegalArgumentException](DraftDescription.read(first, FileStore(Some(root)), replace))
  }
