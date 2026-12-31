package scallama.pull

import scallama.MadeUpStore
import scallama.Fixtures.ok
import scallama.MadeUpGguf.{Meta as Value, Tensor, bytes, splitNumbers}
import scallama.model.ModelStore
import java.nio.file.{Files, Path}

class SplitCompanionSuite extends MadeUpStore:
  import LocalHub.ref

  private val name = PullName.parse(ref).ok
  private val metadata = Seq("general.architecture" -> Value.Str("llama"))
  private val first = bytes(metadata ++ splitNumbers(0, 2, 1), Nil)
  private val last = bytes(splitNumbers(1, 2, 1), Seq(Tensor("output_norm.weight", Seq(1), f32 = Seq(1f))))
  private def projector(label: String) = bytes(Seq("general.architecture" -> Value.Str("clip"), "general.name" -> Value.Str(label)), Nil)
  private val f16 = projector("old")
  private val files = Seq(
    "Q8_0/Tiny-Q8_0-00001-of-00002.gguf" -> first,
    "Q8_0/Tiny-Q8_0-00002-of-00002.gguf" -> last,
    "mmproj-BF16.gguf" -> projector("bf16"),
    "mtp-Tiny-Q8_0.gguf" -> bytes(metadata, Seq(Tensor("output_norm.weight", Seq(1), f32 = Seq(2f)))),
  )

  /** A repository that lists `advertised` as its F16 projector and sends `sent`. */
  private def pull(root: Path, sha: String = LocalHub.revision, advertised: Array[Byte] = f16, sent: Array[Byte] = f16): Either[PullFailure, Pulled] =
    val answers = Map(
      s"/v2/${name.repository}/manifests/Q8_0" -> (400, LocalHub.sharded),
      s"/api/models/${name.repository}?blobs=true" -> (200, LocalHub.listing(sha, files :+ ("mmproj-F16.gguf" -> advertised))),
    ) ++ (files :+ ("mmproj-F16.gguf" -> sent)).map((path, data) => s"/${name.repository}/resolve/$sha/$path" -> (200, data))
    LocalHub.serving { exchange =>
      answers.get(exchange.getRequestURI.toString) match
        case Some((status, body)) => LocalHub.answer(exchange, status, body)
        case None                 => exchange.sendResponseHeaders(404, -1)
    }(transport => Puller(transport, tries = 1).pull(name, root))

  store.test("a split model comes with its projector and, like a whole one, without the draft beside it") { root =>
    val pulled = pull(root).ok
    val total = Seq(first, last, f16).map(_.length.toLong).sum
    assertEquals((pulled.fetched.size, pulled.manifest.bytes), (3, total))
    val model = ModelStore.stored(Seq(root)).head
    assertEquals((model.name, model.bytes), (ref, total))
    assert(Files.readAllBytes(model.projector.getOrElse(fail("missing projector"))).sameElements(f16))
    assertEquals(ModelStore.packagedAssistant(ref, Seq(root)), Right(None))
  }

  store.test("a projector with the wrong digest leaves the previous model in the store") { root =>
    assert(pull(root).isRight)
    val before = ModelStore.listing(Seq(root))
    val replacement = projector("new")
    val digest = Digest.parse("sha256:" + scallama.digest(replacement)).get
    assertEquals(pull(root, "b" * 40, replacement), Left(PullFailure.WrongDigest(digest)))
    assertEquals(ModelStore.listing(Seq(root)), before)
    assert(Files.readAllBytes(before.models.head.projector.get).sameElements(f16))
  }

  store.test("a projector that is damaged where it was published leaves the previous model in the store") { root =>
    assert(pull(root).isRight)
    val before  = ModelStore.listing(Seq(root))
    val damaged = projector("new").dropRight(40)
    pull(root, "b" * 40, damaged, damaged) match
      case Left(PullFailure.BadHeader(_)) => ()
      case other                          => fail(s"a damaged projector gave $other")
    assertEquals(ModelStore.listing(Seq(root)), before)
  }

  // What Hugging Face's registry gave out with whole models that had these projectors, on 29 and 30 December 2026.
  test("the projector is the one the registry adds to a whole model") {
    def chosen(tag: String, paths: String*): Option[String] =
      Hub.projector(tag, ujson.read(LocalHub.listing(LocalHub.revision, (s"Tiny-$tag.gguf" +: paths).map(_ -> f16)))).map(_("rfilename").str)
    val threeFloats = Seq("mmproj-BF16.gguf", "mmproj-F16.gguf", "mmproj-F32.gguf")
    for tag <- Seq("Q4_K_M", "Q8_0", "UD-Q4_K_M") do assertEquals(chosen(tag, threeFloats*), Some("mmproj-F16.gguf"))
    assertEquals(chosen("BF16", threeFloats*), Some("mmproj-BF16.gguf"))
    val withBytes = Seq("Tiny.mmproj-f16.gguf", "Tiny.mmproj-Q8_0.gguf")
    for (tag, i) <- Seq("Q4_K_M" -> 1, "Q8_0" -> 1, "F16" -> 0) do assertEquals(chosen(tag, withBytes*), Some(withBytes(i)))
    assertEquals(chosen("q4_0", "mmproj-Tiny-BF16.gguf", "mmproj-Tiny-Q8_0.gguf"), Some("mmproj-Tiny-Q8_0.gguf"))
    // One without a quantization in its name is better than none.
    assertEquals(chosen("Q4_K_M", "mmproj-model.gguf"), Some("mmproj-model.gguf"))
    assertEquals(chosen("Q4_K_M"), None)
  }
