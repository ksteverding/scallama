package scallama.gguf

import scallama.{Device, Engine, EngineOptions, Fixtures, MadeUpGguf, MadeUpStore, Prompt}
import scallama.Fixtures.ok
import scallama.MadeUpGguf.{Meta as Value, Tensor}
import scallama.model.SlidingWindowFixture
import java.lang.foreign.ValueLayout.JAVA_BYTE
import java.nio.file.{Files, Path, StandardCopyOption}
import java.util.Locale
import scala.util.{Try, Using}

/** Split models that are made up here: files as `gguf-split` writes them, and what may be wrong with them. */
class SplitPartsSuite extends MadeUpStore:
  // The kernels of the model on the card may have to be compiled first.
  override val munitTimeout = scala.concurrent.duration.Duration(3, "min")

  private def content(file: GgufFile) = file.tensors.toSeq.map((name, t) => (name, t.shape.toSeq, t.tpe, t.data.toArray(JAVA_BYTE).toSeq))

  /** The tensors of a file as two parts, as three, and as three of which the first is empty. */
  private def cuts(file: GgufFile): Seq[Seq[Seq[TensorInfo]]] =
    val all = file.storedTensors.values.toSeq
    Seq(Seq(all.dropRight(1), all.takeRight(1)), all.grouped(Math.ceilDiv(all.size, 3)).toSeq, Seq(Nil, all.take(3), all.drop(3)))

  private def tensor(name: String, value: Int) = Tensor(name, Seq(2, 4), f32 = Seq.fill(8)(value.toFloat))

  private def write(folder: Path, name: String, metadata: Seq[(String, Value)], tensors: Tensor*): Path =
    Files.write(folder.resolve(name), MadeUpGguf.bytes(metadata, tensors))

  /** A model in three parts, of which the first is empty. */
  private def three(folder: Path, name: String = "model"): Seq[Path] = Seq(
    write(folder, s"$name-00001-of-00003.gguf", ("general.architecture" -> Value.Str("llama")) +: MadeUpGguf.splitNumbers(0, 3, 3)),
    write(folder, s"$name-00002-of-00003.gguf", MadeUpGguf.splitNumbers(1, 3, 3), tensor("a", 1), tensor("b", 2)),
    write(folder, s"$name-00003-of-00003.gguf", MadeUpGguf.splitNumbers(2, 3, 3), tensor("c", 3)))

  /** What the file is refused with, read whole and in brief alike. */
  private def refused(path: Path): String =
    def said(read: => Any) = Try(read).toEither.left.map { case GgufError(text) => text; case other => fail(s"another error than a refusal: $other") }.left.getOrElse(fail(s"$path was accepted"))
    val whole = said(GgufFile.open(path).close())
    assertEquals(said(GgufFile.summary(path)), whole)
    whole

  store.test("a split model has the metadata, the tensors and the size of all its parts") { folder =>
    SlidingWindowFixture.modelFile(42, everywhere = true, assistant = true) { whole =>
      for (cut, i) <- cuts(whole).zipWithIndex do
        val paths = MadeUpGguf.split(whole, folder, s"model$i", cut)
        Using.resource(GgufFile.open(paths.head)) { file =>
          assertEquals(content(file), content(whole))
          assertEquals(file.metadata.keySet -- whole.metadata.keySet, Set("split.no", "split.count", "split.tensors.count"))
          assertEquals((file.path, file.byteSize), (paths.head, paths.map(Files.size(_)).sum))
          val brief = GgufFile.summary(paths.head)
          assertEquals((brief.tensors, brief.bytes), (whole.storedTensors.keySet.toSet, file.byteSize))
          assertEquals(brief.string("general.architecture"), Some("gemma4"))
        }
    }
  }

  store.test("a split model answers as the whole file does, on the processor")(answersAsWhole(_, Device.Cpu))

  store.test("a split model answers as the whole file does, on a card") { folder =>
    assume(Fixtures.hasCuda)
    answersAsWhole(folder, Device.Cuda)
  }

  /** With experts in a layer and without. */
  private def answersAsWhole(folder: Path, device: Device): Unit =
    for routed <- Seq(false, true) do SlidingWindowFixture.modelFile(42, everywhere = true, assistant = true, routedFirst = routed) { whole =>
      def probabilities(path: Path) =
        Using.resource(Engine.load(path.toString, EngineOptions(device = device, contextSize = 8)))(_.nextTokenLogProbs(Prompt.Raw("aaa"), 5).ok)
      val expected = probabilities(whole.path)
      for (cut, i) <- cuts(whole).zipWithIndex do
        assertEquals(probabilities(MadeUpGguf.split(whole, folder, s"model$i", cut).head), expected)
    }

  store.test("a fused tensor of a later part is taken apart by the first part's family") { folder =>
    val first = write(folder, "phi-00001-of-00002.gguf", ("general.architecture" -> Value.Str("phi3")) +: MadeUpGguf.splitNumbers(0, 2, 1))
    val fused = Seq.tabulate(8 * 4)(_.toFloat)
    write(folder, "phi-00002-of-00002.gguf", MadeUpGguf.splitNumbers(1, 2, 1), Tensor("blk.0.attn_qkv.weight", Seq(8, 4), f32 = fused))
    Using.resource(GgufFile.open(first)) { file =>
      assertEquals(file.tensors.keySet.toSet, Set("blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight"))
      assertEquals(file.storedTensors.keySet.toSet, Set("blk.0.attn_qkv.weight"))
      assertEquals(file.tensor("blk.0.attn_q.weight").shape.toSeq, Seq(4, 4))
      assertEquals(file.tensor("blk.0.attn_k.weight").shape.toSeq, Seq(2, 4))
      assertEquals(file.tensor("blk.0.attn_v.weight").shape.toSeq, Seq(2, 4))
      assertEquals(Dequant.all(file.tensor("blk.0.attn_q.weight")).toSeq, fused.slice(0, 16))
      assertEquals(Dequant.all(file.tensor("blk.0.attn_k.weight")).toSeq, fused.slice(16, 24))
      assertEquals(Dequant.all(file.tensor("blk.0.attn_v.weight")).toSeq, fused.slice(24, 32))
    }
  }

  store.test("an NVFP4 matrix takes its factor from another part") { folder =>
    val matrix = Tensor("a.weight", Seq(2, 64), GgmlType.NVFP4, raw = Seq.fill(72)(0x31.toByte))
    val first = write(folder, "nv-00001-of-00002.gguf", ("general.architecture" -> Value.Str("llama")) +: MadeUpGguf.splitNumbers(0, 2, 2), matrix)
    write(folder, "nv-00002-of-00002.gguf", MadeUpGguf.splitNumbers(1, 2, 2), Tensor("a.scale", Seq(1), f32 = Seq(0.25f)))
    Using.resource(GgufFile.open(first)) { file =>
      assertEquals(file.tensors.keySet.toSet, Set("a.weight"))
      assertEquals(file.tensor("a.weight").factor(0), 0.25f)
    }
  }

  store.test("a model of one part, and one merged again, are whole files under any name") { folder =>
    for count <- Seq(0, 1) do
      val path = write(folder, s"any$count.gguf", MadeUpGguf.splitNumbers(0, count, 1), tensor("a", 1))
      assertEquals(Using.resource(GgufFile.open(path))(_.tensors.size), 1)
  }

  store.test("a later part names the first, and is taken by itself for a tensor of its own") { folder =>
    val paths = three(folder)
    assertEquals(refused(paths(2)), s"${paths(2)} is part 3 of 3 of a split model: give its first part, ${paths(0)}")
    Using.resource(GgufFile.openForTensor(paths(2)))(file => assertEquals(file.tensors.keySet.toSet, Set("c")))
    Using.resource(GgufFile.openForTensor(paths(0)))(file => assertEquals(file.tensors.keySet.toSet, Set("a", "b", "c")))
    // `--ngram-table` reads it so: what is said is that this part has no table.
    val said = intercept[IllegalArgumentException](Engine.load(paths(0).toString, EngineOptions(device = Device.Cpu, ngramTable = Some(paths(2).toString)))).getMessage
    assertEquals(said, s"${paths(2)} has no n-gram table (per_layer_token_embd.weight)")
  }

  store.test("a part of the model that is also named for its n-gram table changes nothing") { folder =>
    SlidingWindowFixture.modelFile(42, everywhere = true, assistant = true) { whole =>
      val all   = whole.storedTensors.values.toSeq
      val paths = MadeUpGguf.split(whole, folder, "model", Seq(all, Seq(all.head.copy(name = "per_layer_token_embd.weight"))))
      def probabilities(table: Option[Path]) =
        Using.resource(Engine.load(paths(0).toString, EngineOptions(device = Device.Cpu, contextSize = 8, ngramTable = table.map(_.toString))))(_.nextTokenLogProbs(Prompt.Raw("aaa"), 5).ok)
      assertEquals(probabilities(Some(paths(1))), probabilities(None))
      val another = Files.copy(paths(1), folder.resolve("another.gguf"))
      assertEquals(intercept[GgufError](probabilities(Some(another))).message, s"${paths(0)} has the tensor 'per_layer_token_embd.weight' itself: $another is not needed for it")
    }
  }

  store.test("the parts are found where the language has digits of its own") { folder =>
    val paths = three(folder)
    val usual = Locale.getDefault
    Locale.setDefault(Locale.forLanguageTag("ar-EG"))
    try
      assertEquals(f"${1}%d", "\u0661", "this language writes a one as another digit")
      assertEquals(Using.resource(GgufFile.open(paths(0)))(_.files), paths)
    finally Locale.setDefault(usual)
  }

  store.test("a part that is missing is named") { folder =>
    val paths = three(folder)
    Files.delete(paths(1))
    assertEquals(refused(paths(0)), s"${paths(1)} is not there: it is part 2 of 3 of ${paths(0)}, and the model needs all of them")
  }

  store.test("a copy of one part under the name of another is named") { folder =>
    val paths = three(folder)
    Files.copy(paths(1), paths(2), StandardCopyOption.REPLACE_EXISTING)
    assertEquals(refused(paths(0)), s"${paths(2)} holds part 2 of 3 and not part 3, which its name says: get part 3 again")
    Files.copy(paths(1), paths(0), StandardCopyOption.REPLACE_EXISTING)
    assertEquals(refused(paths(0)), s"${paths(0)} holds part 2 of 3 and not part 1, which its name says: get part 1 again")
  }

  store.test("a part of another model is named") { folder =>
    val paths = three(folder)
    def differ = s"${paths(2)} is not a part of the model in ${paths(0)}: the two differ in split.count or split.tensors.count"
    write(folder, paths(2).getFileName.toString, MadeUpGguf.splitNumbers(2, 3, 9), tensor("c", 3))
    assertEquals(refused(paths(0)), differ)
    write(folder, paths(2).getFileName.toString, MadeUpGguf.splitNumbers(2, 4, 3), tensor("c", 3))
    assertEquals(refused(paths(0)), differ)
    write(folder, paths(2).getFileName.toString, Nil, tensor("c", 3))
    assertEquals(refused(paths(0)), differ)
    // The parts agree on the count, but a tensor occurs twice or the total is wrong.
    write(folder, paths(2).getFileName.toString, MadeUpGguf.splitNumbers(2, 3, 3), tensor("a", 3))
    assertEquals(refused(paths(0)), s"tensor 'a' is both in ${paths(1)} and in ${paths(2)}: they are not parts of one model")
    write(folder, paths(2).getFileName.toString, MadeUpGguf.splitNumbers(2, 3, 3), tensor("c", 3), tensor("d", 3))
    assertEquals(refused(paths(0)), s"the 3 parts of ${paths(0)} hold 4 tensors, and split.tensors.count says 3: they are not parts of one model")
    write(folder, paths(2).getFileName.toString, MadeUpGguf.splitNumbers(2, 3, 3))
    assertEquals(refused(paths(0)), s"the 3 parts of ${paths(0)} hold 2 tensors, and split.tensors.count says 3: they are not parts of one model")
  }

  store.test("a part that was not fetched to its end is named") { folder =>
    val paths = three(folder)
    val bytes = Files.readAllBytes(paths(2))
    def opened = Try(GgufFile.open(paths(0)).close()).failed.map(_.getMessage).getOrElse(fail("half a part was accepted"))
    Files.write(paths(2), bytes.dropRight(8))
    assert(opened.startsWith(s"${paths(2)}: tensor 'c': its data") && opened.endsWith("the file is damaged or was not fetched to its end"), opened)
    for kept <- Seq(0, 40) do
      Files.write(paths(2), bytes.take(kept))
      assert(opened.startsWith(paths(2).toString), opened)
  }

  store.test("parts without their names are refused with what the name has to be") { folder =>
    val paths = three(folder)
    val first = Files.move(paths(0), folder.resolve("renamed.gguf"))
    assertEquals(refused(first), s"$first is the first of 3 parts of a split model, and the others are found by its name, which has to end in -00001-of-00003.gguf")
    val last = Files.move(paths(2), folder.resolve("last.gguf"))
    assertEquals(refused(last), s"$last is part 3 of 3 of a split model: give the model's first part, whose name ends in -00001-of-00003.gguf")
  }

  store.test("what was measured of a split model is kept until any of its parts changes") { folder =>
    val paths = three(folder)
    def identity = Using.resource(GgufFile.open(paths(0)))(_.mappedIdentity)
    val before = identity
    assume(before.isDefined, "no /proc to name a mapping by")
    assertEquals(identity, before)
    val replacement = Files.copy(paths(2), folder.resolve("new"))
    Files.move(replacement, paths(2), StandardCopyOption.ATOMIC_MOVE)
    assert(identity.isDefined && identity != before)
  }
