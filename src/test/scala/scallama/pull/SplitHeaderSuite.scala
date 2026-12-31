package scallama.pull

import scallama.MadeUpStore
import scallama.Fixtures.ok
import scallama.MadeUpGguf.{Meta as Value, Tensor, bytes, splitNumbers}
import scallama.gguf.GgufFile
import scallama.model.{ModelStore, StoreListing}
import java.nio.file.{Files, Path}
import java.util.concurrent.ConcurrentLinkedQueue
import scala.jdk.CollectionConverters.*
import scala.util.Using

class SplitHeaderSuite extends MadeUpStore:
  private def first(count: Int, name: String = "Oak"): Array[Byte] =
    val model = Seq("general.architecture" -> Value.Str("llama"), "general.name" -> Value.Str(name))
    bytes(model ++ splitNumbers(0, count, 1), Nil)

  private def second(no: Int, count: Int): Array[Byte] =
    bytes(splitNumbers(no, count, 1), Seq(Tensor("output_norm.weight", Seq(1), f32 = Seq(1f))))

  private def parts(folder: Path, head: Array[Byte], last: Array[Byte]): Seq[Path] =
    Seq(Files.write(folder.resolve("Tiny-Q8_0-00001-of-00002.gguf"), head),
      Files.write(folder.resolve("Tiny-Q8_0-00002-of-00002.gguf"), last))

  private def refused(root: Path, files: Seq[Path], requested: Int): Unit =
    val asked = ConcurrentLinkedQueue[String]()
    val result = LocalHub.pull(root, files, path => if path.endsWith(".gguf") then asked.add(path.split('/').last): Unit)
    assert(result.isLeft)
    assertEquals(asked.iterator.asScala.toList, files.take(requested).map(_.getFileName.toString).toList)
    assertEquals(ModelStore.resolve(LocalHub.ref, Seq(root)), Left(ModelStore.unknown(LocalHub.ref)))
    assertEquals(ModelStore.listing(Seq(root)), StoreListing(Nil, Nil))

  store.test("a first header that does not say two parts stops the pull before the second request") { folder =>
    val missing = bytes(splitNumbers(0, 2, 1).filterNot(_._1 == "split.count"), Nil)
    for (head, i) <- Seq(first(3), first(1), missing, bytes(splitNumbers(0, 2, 1).dropRight(1), Nil), first(2).take(16)).zipWithIndex do
      refused(folder.resolve(s"store$i"), parts(folder, head, second(1, 2)), requested = 1)
  }

  store.test("a wrong count, a wrong part number or a broken second header leaves no model by name") { folder =>
    for (last, i) <- Seq(second(1, 3), second(0, 2), second(1, 2).take(16), second(1, 2).dropRight(32)).zipWithIndex do
      refused(folder.resolve(s"store$i"), parts(folder, first(2), last), requested = 2)
  }

  store.test("a missing second file is reported by name at lookup and in the list") { folder =>
    val root = folder.resolve("store")
    LocalHub.pull(root, parts(folder, first(2), second(1, 2))).ok
    val path = ModelStore.resolve(LocalHub.ref, Seq(root)).ok
    Files.delete(Using.resource(GgufFile.open(path))(_.files(1)))
    val missing = ModelStore.resolve(LocalHub.ref, Seq(root))
    val said = missing.swap.ok
    assert(said.contains(LocalHub.ref), said)
    assertEquals(ModelStore.listing(Seq(root)), StoreListing(Nil, Seq(said)))
  }

  store.test("a failed update leaves the previous model listed and both its files readable") { folder =>
    val root = folder.resolve("store")
    LocalHub.pull(root, parts(folder, first(2), second(1, 2))).ok
    val path = ModelStore.resolve(LocalHub.ref, Seq(root)).ok
    val before = ModelStore.listing(Seq(root))
    val replacement = parts(folder, first(2, "Pine"), second(1, 3))
    val failed = LocalHub.pull(root, replacement, sha = "b" * 40).swap.ok
    assert(failed.message.contains("split.count"), failed.message)
    assertEquals(ModelStore.listing(Seq(root)), before)
    assertEquals(ModelStore.resolve(LocalHub.ref, Seq(root)), Right(path))
    Using.resource(GgufFile.open(path)) { file =>
      assertEquals(file[String]("general.name"), "Oak")
      assertEquals(file.files.size, 2)
    }
  }
