package scallama.pull

import scallama.Fixtures.ok
import scallama.MadeUpStore
import scallama.model.ModelStore
import java.nio.file.{Files, Path}
import java.util.concurrent.atomic.AtomicInteger

class SplitListingSuite extends MadeUpStore:
  import LocalHub.{answer, revision, sibling}
  private val repo = "owner/Tiny-GGUF"
  private val ref = s"hf.co/$repo"
  private val name = PullName.parse(ref).ok
  private val one = "a #+b/Tiny.q4_k_m-00001-of-00002.gguf"
  private val two = one.replace("00001", "00002")
  private val head = gguf("split.no" -> 0, "split.count" -> 2, "split.tensors.count" -> 0)
  private val last = gguf("split.no" -> 1, "split.count" -> 2, "split.tensors.count" -> 0)

  private def listing(paths: String*): ujson.Obj =
    ujson.Obj("sha" -> revision, "siblings" -> paths.map(p => sibling(p, if p == one then head else last)))

  private def pull(root: Path, card: ujson.Value, status: Int = 200, second: Array[Byte] = last, gets: AtomicInteger = AtomicInteger(), request: PullName = name): Either[PullFailure, Pulled] =
    val base = s"/$repo/resolve/$revision/a%20%23%2Bb/"
    LocalHub.serving { exchange =>
      val url = exchange.getRequestURI.toString
      if url == s"/v2/$repo/manifests/${request.asked}" then answer(exchange, 400, LocalHub.sharded)
      else if url == s"/api/models/$repo?blobs=true" then answer(exchange, status, ujson.writeToByteArray(card))
      else
        gets.incrementAndGet(): Unit
        if url == base + one.split('/').last then answer(exchange, 200, head)
        else if url == base + two.split('/').last then answer(exchange, 200, second)
        else exchange.sendResponseHeaders(404, -1)
    }(transport => Puller(transport, tries = 1).pull(request, root))

  store.test("the default tag picks one set by exact quantization and keeps registry folders intact") { root =>
    val other = one.replace("q4_k_m", "UD-Q4_K_M")
    val card = listing(other, two, "Tiny-Q4_K_M.gguf", "Tiny-FP16.gguf", other.replace("00001", "00002"), one)
    card("tags") = ujson.Arr("license:mit")
    val result = pull(root, card).ok
    assertEquals(result.licences, Seq("mit"))
    val said = PullCommand.done(result)
    assert(said.contains("Q4_K_M (whole and split)") && said.contains("UD-Q4_K_M (split)") && said.contains("FP16 (whole)"), said)
    assert(!Files.exists(root.resolve("manifests")) && !Files.exists(root.resolve("blobs")))
    val model = ModelStore.stored(Seq(root)).head
    assertEquals(model.name, s"$ref:latest")
    assertEquals(model.bytes, head.length.toLong + last.length)
    assertEquals(ModelStore.resolve(ref, Seq(root)).ok, model.weights)
    assertEquals(ModelStore.resolve(model.name, Seq(root)).ok, model.weights)
    assertEquals(pull(root, card, request = PullName.parse(model.name).ok).ok.here.size, 2)
    val later = StoreChoice(root.resolve("later"), Seq(root), Seq(root))
    assert(PullCommand.shadowed(name, later).exists(_.contains(root.toString)))
    put(later.store, s"$ref/latest", "model" -> head)
    assertEquals(ModelStore.stored(Seq(root, later.store)).map(_.weights), Seq(model.weights))
    val regular = ModelStore.resolve(ref, Seq(later.store)).ok
    assertEquals(ModelStore.stored(Seq(later.store, root)).map(_.weights), Seq(regular))
  }

  store.test("a registry copy in the same store keeps its name") { root =>
    put(root, s"$ref/latest", "model" -> head)
    val previous = ModelStore.resolve(ref, Seq(root)).ok
    val gets = AtomicInteger()
    assert(pull(root, listing(one, two), gets = gets).isLeft)
    assertEquals(gets.get(), 0)
    assertEquals(ModelStore.resolve(ref, Seq(root)).ok, previous)
  }

  store.test("missing, repeated, inconsistent and ambiguous parts name the problem before any file request") { root =>
    val gets = AtomicInteger()
    for (paths, why) <- Seq(
      Seq(one) -> "missing part 2",
      Seq(one, one, two) -> "duplicate",
      Seq(one, two.replace("of-00002", "of-00003")) -> "count",
      Seq(one, two.replace("00002-of", "00003-of")) -> "invalid",
      Seq(one, two, "other/" + one, "other/" + two) -> "ambiguous",
      Seq("Tiny-IQ3_XXS.gguf", "mmproj-Q4_K_M.gguf", "MTP/Tiny-Q4_K_M.gguf") -> "IQ3_XXS",
    ) do
      val message = pull(root, listing((paths :+ "Tiny-Q6_K.gguf")*), gets = gets).swap.ok.message
      assert(message.contains(why) && message.contains("Q6_K"), message)
    assertEquals(gets.get(), 0)
  }

  store.test("a listing must provide a safe path, a pinned revision and a size and SHA-256 for every part") { root =>
    val gets = AtomicInteger()
    def plain = listing(one, two)
    val noHash = plain
    noHash("siblings")(1)("lfs") = ujson.Obj("oid" -> ("c" * 64))
    val badSize = plain
    badSize("siblings")(1)("lfs")("size") = 1
    val badRevision = plain
    badRevision("sha") = "main"
    for card <- Seq(noHash, badSize, badRevision, listing("../" + one, "../" + two), ujson.Arr()) do
      assert(pull(root, card, gets = gets).isLeft)
    assertEquals(gets.get(), 0)
  }

  store.test("gated and private listings cannot supply any part") { root =>
    val gets = AtomicInteger()
    val card = listing(one, two)
    for status <- Seq(401, 403) do assertEquals(pull(root, card, status, gets = gets), Left(PullFailure.NotThere(name)))
    for (key, value) <- Seq("private" -> ujson.True, "gated" -> ujson.Str("manual"), "gated" -> ujson.Str("auto")) do
      val restricted = listing(one, two)
      restricted(key) = value
      assertEquals(pull(root, restricted, gets = gets), Left(PullFailure.NotThere(name)))
    assertEquals(gets.get(), 0)
  }

  store.test("space for the last file is checked before fetching the first") { root =>
    val gets = AtomicInteger()
    val card = listing(one, two)
    card("siblings")(1)("size") = (1L << 52).toDouble
    val failure = pull(root, card, gets = gets).swap.ok
    assert(failure.message.contains(s"${(1L << 52) + head.length} bytes"), failure)
    assertEquals(gets.get(), 0)
    assertEquals(ModelStore.stored(Seq(root)), Nil)
  }

  store.test("the listed digest is checked, and a repeated pull fetches only what is missing") { root =>
    val card = listing(one, two)
    val changed = last.updated(0, 0.toByte)
    val digest = Digest.parse("sha256:" + card("siblings")(1)("lfs")("sha256").str).get
    assertEquals(pull(root, card, second = changed), Left(PullFailure.WrongDigest(digest)))
    assertEquals(ModelStore.stored(Seq(root)), Nil)
    assertEquals(pull(root, card).ok.fetched.map(_.digest), Seq(digest))
    assertEquals(pull(root, card).ok.fetched, Nil)
  }

  store.test("a successful registry pull takes the whole file and reports the split alternative") { root =>
    val bytes = gguf("general.architecture" -> "llama")
    val digest = "sha256:" + scallama.digest(bytes)
    val layer = ujson.Obj("mediaType" -> Manifest.Weights, "digest" -> digest, "size" -> bytes.length)
    val manifest = ujson.writeToByteArray(ujson.Obj("layers" -> ujson.Arr(layer)))
    val card = listing(one, two, "Tiny-Q4_K_M.gguf", "Tiny-Q6_K.gguf")
    LocalHub.serving { exchange =>
      val url = exchange.getRequestURI.toString
      if url == s"/v2/$repo/manifests/Q4_K_M" then answer(exchange, 200, manifest)
      else if url == s"/v2/$repo/blobs/$digest" then answer(exchange, 200, bytes)
      else if url == s"/api/models/$repo" then answer(exchange, 200, ujson.writeToByteArray(card))
      else exchange.sendResponseHeaders(404, -1)
    } { transport =>
      val result = Puller(transport, tries = 1).pull(name, root).ok
      assertEquals(result.fetched.length, 1)
      val said = PullCommand.done(result)
      assert(said.contains("one file") && said.contains("Q4_K_M (whole and split)") && said.contains("Q6_K (whole)"), said)
      assert(Files.readAllBytes(ModelStore.resolve(ref, Seq(root)).ok).sameElements(bytes))
    }
  }
