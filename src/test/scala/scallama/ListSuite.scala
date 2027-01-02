package scallama

import scallama.gguf.GgufFile
import scallama.model.{ModelStore, SlidingWindowFixture}
import java.nio.ByteBuffer
import java.nio.ByteOrder.LITTLE_ENDIAN
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}

/** `scallama list` over a store that is made up here: manifests, and files with a GGUF header and no weights. */
class ListSuite extends MadeUpStore:
  private val words = Seq.tabulate(1000)(i => s"word$i")

  test("a manifest's place in the store is the model's name, and leads back to it"):
    assertEquals(ModelStore.named(List("registry.ollama.ai", "library", "llama3.2", "1b")), Some("llama3.2:1b"))
    assertEquals(ModelStore.named(List("registry.ollama.ai", "someone", "tiny", "latest")), Some("someone/tiny:latest"))
    assertEquals(ModelStore.named(List("example.org:5000", "team", "tiny", "q8")), Some("example.org:5000/team/tiny:q8"))
    assertEquals(ModelStore.named(List("registry.ollama.ai", "library", ".DS_Store")), None)
    assertEquals(ModelStore.named(List("stray")), None)
    // One from Hugging Face is kept under the host's name, by `scallama pull` as by Ollama.
    assertEquals(ModelStore.named(List("hf.co", "someone", "Tiny-GGUF", "Q4_K_M")), Some("hf.co/someone/Tiny-GGUF:Q4_K_M"))
    assertEquals(ModelStore.manifest("hf.co/someone/Tiny-GGUF"), "manifests/hf.co/someone/Tiny-GGUF/latest")

  test("a name that leads to nothing says how to get the model, and a path that it is not there"):
    assertEquals(ModelStore.resolve("nosuch-model:1b"), Left("'nosuch-model:1b' is neither a file nor a model in a local store: scallama pull nosuch-model:1b fetches it"))
    assertEquals(ModelStore.resolve("/nowhere/at/all.gguf"), Left("no such file: /nowhere/at/all.gguf"))

  store.test("the mapped weights keep their size when the file is unlinked") { root =>
    val data = gguf("general.architecture" -> "llama")
    val path = Files.write(root.resolve("weights.gguf"), data)
    scala.util.Using.resource(GgufFile.open(path)) { file =>
      Files.delete(path)
      assertEquals(file.byteSize, data.length.toLong)
      assertEquals(file[String]("general.architecture"), "llama")
    }
  }

  test("a damaged file is refused in a line: a length beyond the file neither hangs the reader nor takes its memory"):
    def read(bytes: Array[Byte]): Either[Throwable, Any] =
      val file = Files.createTempFile("scallama-damaged", ".gguf")
      try
        Files.write(file, bytes)
        scala.util.Try(GgufFile.summary(file)).toEither
      finally Files.delete(file)
    val whole = gguf("general.architecture" -> "llama", "tokenizer.ggml.tokens" -> Seq("a", "b", "c"))
    assert(read(whole).isRight)
    def at(marker: String) = new String(whole, java.nio.charset.StandardCharsets.ISO_8859_1).indexOf(marker)
    def withLong(offset: Int, value: Long) =
      val copy = whole.clone()
      ByteBuffer.wrap(copy).order(LITTLE_ENDIAN).putLong(offset, value)
      copy
    // The length of the first word of the list: one that leads back to itself, and one of two gigabytes.
    val first = at("tokenizer.ggml.tokens") + "tokenizer.ggml.tokens".length + 4 + 4 + 8
    for length <- Seq(-8L, -1L, Int.MaxValue.toLong, Long.MaxValue) do
      assert(read(withLong(first, length)).left.exists(_.getMessage.contains("the file is damaged")), s"length $length")
    // The count of the list, and the length of a key.
    assert(read(withLong(first - 8, Long.MaxValue)).isLeft)
    assert(read(withLong(24, Int.MaxValue.toLong)).left.exists(_.getMessage.contains("the file is damaged")))

  test("a size is in units of a thousand"):
    assertEquals(Seq(812406336L, 7556508000L, 400000L).map(ListCommand.size), Seq("812 MB", "7.6 GB", "1 MB"))

  /** What a child `scallama.Main` wrote: its status and the two streams. */
  private final case class ChildRun(status: Int, out: String, err: String)

  /** What a child `scallama.Main` writes to its two streams, with `root` as the chosen store. */
  private def child(root: Path, arguments: String*): ChildRun =
    val builder = Fixtures.testJvm("scallama.Main", arguments*)
    // A listing can fill a pipe before the child exits, even with only one model in this fixture.
    val out = root.resolve("stdout")
    val err = root.resolve("stderr")
    builder.redirectErrorStream(false).redirectOutput(out.toFile).redirectError(err.toFile)
    builder.command().add(1, s"-Duser.home=$root")
    builder.environment().put("OLLAMA_MODELS", root.toString)
    val process = builder.start()
    try
      assertWaited(process.waitFor(60, java.util.concurrent.TimeUnit.SECONDS), arguments.mkString(" "))
      ChildRun(process.exitValue(), Files.readString(out), Files.readString(err))
    finally if process.isAlive then process.destroyForcibly().waitFor(): Unit

  store.test("a manifest that cannot be read is said, and the rest are still listed") { root =>
    put(root, "registry.ollama.ai/library/words/1b", "model" -> gguf("general.architecture" -> "llama"))
    val broken = root.resolve("manifests/registry.ollama.ai/library/broken/latest")
    Files.createDirectories(broken.getParent)
    Files.writeString(broken, "{")
    val run = child(root, "list", "--json")
    assertEquals(run.status, 0, run.err)
    assert(ujson.read(run.out).arr.map(_("name").str).toSeq.contains("words:1b"), run.out)
    assert(run.err.contains("broken/latest") && run.err.contains("cannot be read"), run.err)
  }

  store.test("list --drafts-for finds the local model by its vocabulary from the command line") { root =>
    SlidingWindowFixture.modelFile(7, everywhere = true, assistant = true) { target =>
      put(root, "registry.ollama.ai/library/small/latest", "model" -> Files.readAllBytes(target.path))
      val run = child(root, "list", "--drafts-for", target.path.toString, "--json")
      assertEquals(run.status, 0, run.err)
      assert(ujson.read(run.out).arr.exists(_("name").str == "small:latest"), run.out)
    }
  }

  store.test("a model whose weights are not in the store says how to fetch them again") { root =>
    // The manifest names a weights layer whose blob is not there, not merely a model without one.
    put(root, "registry.ollama.ai/library/gone/latest", "model" -> Array.emptyByteArray)
    val run = child(root, "inspect", "--model", "gone:latest")
    assertEquals(run.status, 2, run.err)
    assert(run.err.contains("gone:latest") && run.err.contains("scallama pull gone:latest"), run.err)
  }

  store.test("a missing packaged assistant offers a pull when explicitly requested") { root =>
    val ref = "missing-draft:latest"
    SlidingWindowFixture.modelFile(7, everywhere = true, assistant = true) { file =>
      put(root, "registry.ollama.ai/library/missing-draft/latest",
        "model" -> Files.readAllBytes(file.path), "draft" -> Array.emptyByteArray)
    }
    val run = child(root, "run", ref, "a", "--backend", "cpu", "--assistant", "auto")
    assertEquals(run.status, 2, run.err)
    assert(run.err.contains(s"scallama pull $ref"), run.err)
  }

  store.test("list and run agree on duplicate names when the earlier copy lacks weights") { root =>
    val ref      = "duplicate:latest"
    val manifest = "registry.ollama.ai/library/duplicate/latest"
    val first    = root.resolve("first")
    val later    = root.resolve("later")
    put(first, manifest, "model" -> Array.emptyByteArray)
    put(later, manifest, "model" -> gguf("general.architecture" -> "llama"))

    val roots    = Seq(first, later)
    val listing  = ModelStore.listing(roots)
    val listed   = listing.models.find(_.name == ref).map(_.weights)
    val resolved = ModelStore.resolve(ref, roots)
    assertEquals(resolved.toOption, listed, resolved)
    if listed.isEmpty then assert(listing.unreadable.nonEmpty, resolved)
  }

  store.test("an image request with a missing packaged projector offers a pull") { root =>
    val ref = "missing-projector:latest"
    SlidingWindowFixture.modelFile(42, family = "gemma3", independent = true, assistant = true, trained = 512) { file =>
      put(root, "registry.ollama.ai/library/missing-projector/latest",
        "model" -> Files.readAllBytes(file.path), "projector" -> Array.emptyByteArray)
    }
    val image = root.resolve("image.png")
    val pixel = new java.awt.image.BufferedImage(1, 1, java.awt.image.BufferedImage.TYPE_INT_RGB)
    assert(javax.imageio.ImageIO.write(pixel, "png", image.toFile))

    val run = child(root, "run", ref, "a", "--backend", "cpu", "--image", image.toString)
    assertEquals(run.status, 2, run.err)
    assert(run.err.contains(s"scallama pull $ref"), run.err)
  }

  store.test("a folder that cannot be walked leaves its siblings and the other stores listed") { root =>
    put(root, "registry.ollama.ai/library/words/1b", "model" -> gguf("general.architecture" -> "llama"))
    val unreadable = root.resolve("manifests/registry.ollama.ai/library/blocked")
    Files.createDirectories(unreadable)
    Files.setPosixFilePermissions(unreadable, java.nio.file.attribute.PosixFilePermissions.fromString("---------"))
    try
      assume(!Files.isReadable(unreadable), "this user reads every folder")
      val listing = ModelStore.listing(Seq(root))
      assert(listing.models.map(_.name) == Seq("words:1b"), listing.models.map(_.name))
      assert(listing.unreadable.exists(said => said.contains(unreadable.toString) && said.contains("cannot be listed")), listing.unreadable)
    finally Files.setPosixFilePermissions(unreadable, java.nio.file.attribute.PosixFilePermissions.fromString("rwxr-xr-x")): Unit
  }

  store.test("a manifest that is a symbolic link to a regular file is listed, while one to a folder is not") { root =>
    put(root, "registry.ollama.ai/library/words/1b", "model" -> gguf("general.architecture" -> "llama"))
    // The manifest itself lives outside the walk and is linked in, as a store that shares manifests has it.
    val manifest = root.resolve("manifests/registry.ollama.ai/library/words/1b")
    val outside  = Files.createDirectories(root.resolve("elsewhere"))
    val moved    = Files.move(manifest, outside.resolve("1b"))
    Files.createSymbolicLink(manifest, moved): Unit
    // A link to a folder where a manifest would be is not a manifest.
    val folder = root.resolve("manifests/registry.ollama.ai/library/folder/latest")
    Files.createDirectories(folder.getParent)
    Files.createSymbolicLink(folder, root.resolve("manifests/registry.ollama.ai/library")): Unit
    val listing = ModelStore.listing(Seq(root))
    assertEquals(listing.models.map(_.name), Seq("words:1b"))
    assert(!listing.unreadable.exists(_.contains("folder")), listing.unreadable)
  }

  store.test("a manifests root that cannot be reached is said, not passed over in silence") { root =>
    val store     = Files.createDirectories(root.resolve("store"))
    val manifests = Files.createDirectories(store.resolve("manifests"))
    Files.setPosixFilePermissions(store, java.nio.file.attribute.PosixFilePermissions.fromString("---------"))
    try
      assume(!Files.isReadable(manifests), "this user reads every folder")
      val listing = ModelStore.listing(Seq(store))
      assertEquals(listing.models, Nil)
      assert(listing.unreadable.exists(said => said.contains(manifests.toString) && said.contains("cannot be listed")), listing.unreadable)
    finally Files.setPosixFilePermissions(store, java.nio.file.attribute.PosixFilePermissions.fromString("rwxr-xr-x")): Unit
  }

  store.test("a manifest whose tag a pull would not take gets no re-pull advice") { root =>
    val bad = root.resolve("manifests/registry.ollama.ai/library/bad/bad!")
    Files.createDirectories(bad.getParent)
    Files.writeString(bad, "{")
    val listing = ModelStore.listing(Seq(root))
    assertEquals(listing.models, Nil)
    val said = listing.unreadable.find(_.contains("bad!")).getOrElse(fail(listing.unreadable.mkString("\n")))
    assert(!said.contains("pull"), said)
  }

  test("no store and an empty one say how to get a model"):
    assertEquals(ModelStore.stored(Seq(Path.of("/nowhere/at/all"))), Nil)
    assertEquals(ListCommand.text(Nil), ListCommand.Empty)
    assert(ListCommand.Empty.contains("`scallama pull qwen3.5:4b`") && ListCommand.Empty.contains("GGUF"))
    assertEquals(ujson.write(ListCommand.json(Nil)), "[]")

  store.test("the models are listed by name with their size and what their files say they are") { root =>
    put(root, "registry.ollama.ai/library/words/1b", "model" -> gguf("general.architecture" -> "llama", "tokenizer.ggml.tokens" -> words, "llama.block_count" -> 16))
    // An embedding model takes texts, whatever encoders its file has.
    put(root, "registry.ollama.ai/library/vectors/latest", "model" -> gguf("general.architecture" -> "qwen3", "qwen3.pooling_type" -> 3, "clip.projector_type" -> "gemma3"))
    put(root, "registry.ollama.ai/library/judge/2b", "model" -> gguf("tokenizer.ggml.tokens" -> words, "general.architecture" -> "qwen35", "qwen35.decision.type" -> "kev"))
    put(root, "hf.co/someone/Tiny-GGUF/Q4_K_M", "model" -> gguf("general.architecture" -> "llama", "tokenizer.ggml.tokens" -> words))
    put(root, "registry.ollama.ai/someone/eyes/4b", "model" -> gguf("general.architecture" -> "gemma3"),
      "projector" -> gguf("clip.projector_type" -> "gemma3"))
    put(root, "registry.ollama.ai/library/ears/2b", "model" -> gguf("general.architecture" -> "gemma4"),
      "projector" -> gguf("clip.vision.projector_type" -> "gemma4v", "clip.audio.projector_type" -> "gemma4a"))
    // An encoder inside the model's own file is one where its tensors are there, not where only a number says so.
    put(root, "registry.ollama.ai/library/inside/9b", "model" -> ggufWith(Seq("token_embd.weight", "v.merger.linear_fc1.weight"), "general.architecture" -> "qwen35", "qwen35.vision.block_count" -> 27))
    put(root, "registry.ollama.ai/library/inside/1b", "model" -> ggufWith(Seq("token_embd.weight"), "general.architecture" -> "qwen35", "qwen35.vision.block_count" -> 12))
    put(root, "registry.ollama.ai/library/other/latest", "model" -> gguf("general.architecture" -> "bert"), "projector" -> gguf("clip.projector_type" -> "gemma3"))
    put(root, "registry.ollama.ai/library/broken/latest", "model" -> "not a model".getBytes(UTF_8))
    put(root, "registry.ollama.ai/library/absent/latest", "model" -> Array.emptyByteArray)
    Files.writeString(root.resolve("manifests/registry.ollama.ai/library/words/.partial"), "{")

    val models = ModelStore.stored(Seq(root.resolve("none"), root, root)).map(ListCommand.described)
    assertEquals(
      ListCommand.text(models),
      """NAME                              SIZE  KIND                  STATE
        |broken:latest                   1.5 GB  not a GGUF file       not supported
        |ears:2b                         4.5 GB  text, images, audio   supported, not tested
        |hf.co/someone/Tiny-GGUF:Q4_K_M  1.5 GB  text                  supported, not tested
        |inside:1b                       1.5 GB  text                  supported, not tested
        |inside:9b                       1.5 GB  text, images          supported, not tested
        |judge:2b                        1.5 GB  decision              supported, not tested
        |other:latest                    4.5 GB  not supported (bert)  not supported
        |someone/eyes:4b                 4.5 GB  text, images          supported, not tested
        |vectors:latest                  1.5 GB  embedding             supported, not tested
        |words:1b                        1.5 GB  text                  supported, not tested""".stripMargin,
    )
    val json = ListCommand.json(models).arr
    assertEquals(json.map(_("name").str).toSeq, models.map(_.model.name))
    assertEquals(json(1).obj.keySet, Set("name", "bytes", "kind", "images", "audio", "state", "verified", "file"))
    assertEquals(json.map(_("state").str).toSeq.distinct, Seq("not supported", "supported, not tested"))
    assertEquals((json(1)("bytes").num, json(1)("kind").str, json(1)("images").bool, json(1)("audio").bool), (4.5e9, "text", true, true))
  }

  store.test("a name finds the file that the list names") { root =>
    val file = gguf("general.architecture" -> "llama")
    put(root, "registry.ollama.ai/library/words/1b", "model" -> file)
    val Seq(model) = ModelStore.stored(Seq(root))
    assertEquals(model.name, "words:1b")
    assertEquals(scallama.gguf.GgufFile.summary(model.weights), scallama.gguf.GgufSummary(Map("general.architecture" -> scallama.gguf.MetaValue.Str("llama")), Set.empty, bytes = file.length))
  }

  store.test("a split model that Ollama keeps is said to be one, and the others are listed") { root =>
    val file = gguf("general.architecture" -> "llama")
    put(root, "registry.ollama.ai/library/large/70b", "model" -> file, "model" -> file, "model" -> file)
    put(root, "registry.ollama.ai/library/words/1b", "model" -> file)
    val said = "the store keeps 'large:70b' as a split GGUF of 3 files, which is read from files only: give the path of its first file, which ends in -00001-of-00003.gguf"
    assertEquals(ModelStore.resolve("large:70b", Seq(root)), Left(said))
    val listing = ModelStore.listing(Seq(root))
    assertEquals((listing.models.map(_.name), listing.unreadable), (Seq("words:1b"), Seq(said)))
  }

  store.test("a model that was tried is listed as tested, with what was verified of it") { root =>
    put(root, "registry.ollama.ai/library/llama3.2/1b", "model" -> gguf("general.architecture" -> "llama", "tokenizer.ggml.tokens" -> words))
    put(root, "registry.ollama.ai/library/llama3.9/1b", "model" -> gguf("general.architecture" -> "llama", "tokenizer.ggml.tokens" -> words))
    val models = ModelStore.stored(Seq(root)).map(ListCommand.described)
    assertEquals(
      ListCommand.text(models),
      """NAME           SIZE  KIND  STATE
        |llama3.2:1b  1.5 GB  text  tested
        |llama3.9:1b  1.5 GB  text  supported, not tested""".stripMargin,
    )
    val json = ListCommand.json(models).arr
    assertEquals(json.map(model => model("state").str -> model("verified").arr.map(_.str).toSeq).toSeq, Seq("tested" -> Seq("text", "tools"), "supported, not tested" -> Nil))
  }

  store.test("a file of a supported family that is refused at load is not listed as supported") { root =>
    def listed(name: String, entries: (String, Meta)*): Unit = put(root, s"registry.ollama.ai/library/$name/latest", "model" -> gguf(entries*))
    listed("vectors", "general.architecture" -> "gemma3", "gemma3.attention.causal" -> false, "gemma3.pooling_type" -> 1)
    listed("splits", "general.architecture" -> "llama", "tokenizer.ggml.model" -> "gpt2", "tokenizer.ggml.pre" -> "minicpm5")
    // Only a byte-level vocabulary is split by that name.
    listed("words", "general.architecture" -> "bert", "bert.pooling_type" -> 1, "tokenizer.ggml.model" -> "bert", "tokenizer.ggml.pre" -> "jina-v2-en")
    assertEquals(
      ListCommand.text(ModelStore.stored(Seq(root)).map(ListCommand.described)),
      """NAME              SIZE  KIND                                       STATE
        |splits:latest   1.5 GB  not supported (llama, tokenizer minicpm5)  not supported
        |vectors:latest  1.5 GB  not supported (gemma3, embedding)          not supported
        |words:latest    1.5 GB  embedding                                  supported, not tested""".stripMargin,
    )
  }

  test("a summary says how long a list is without reading it, and reads what follows it") {
    val file = Files.createTempFile("scallama-lists", ".gguf")
    try
      Files.write(file, gguf("general.architecture" -> "llama", "tokenizer.ggml.tokens" -> words, "llama.block_count" -> 16))
      val summary = GgufFile.summary(file)
      assertEquals(summary.lists, Map("tokenizer.ggml.tokens" -> 1000L))
      assertEquals((summary.string("general.architecture"), summary.number("llama.block_count")), (Some("llama"), Some(16L)))
    finally Files.delete(file)
  }
