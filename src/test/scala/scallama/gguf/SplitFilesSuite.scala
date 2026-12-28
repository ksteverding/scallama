package scallama.gguf

import scallama.MadeUpGguf.{Meta as Value, Tensor, bytes, splitNumbers}
import scallama.MadeUpStore
import java.nio.file.{Files, Path}
import scala.util.Using

class SplitFilesSuite extends MadeUpStore:
  private val architecture = "general.architecture"
  private val name = "general.name"
  private val model = Seq(architecture -> Value.Str("llama"), name -> Value.Str("Oak"))
  private val norm = Tensor("output_norm.weight", Seq(1), f32 = Seq(1f))
  private val output = Tensor("output.weight", Seq(1, 1), f32 = Seq(2f))

  private def first(folder: Path): Path =
    Files.write(folder.resolve("model-00001-of-00002.gguf"), bytes(model ++ splitNumbers(0, 2, 2), Seq(norm)))

  private def second(folder: Path): Path = folder.resolve("model-00002-of-00002.gguf")

  private def refused(path: Path, clues: String*): Unit =
    val message = intercept[GgufError](GgufFile.open(path).close()).message
    assertEquals(intercept[GgufError](GgufFile.summary(path)).message, message)
    for clue <- path.toString +: clues do assert(message.contains(clue), message)

  store.test("the last tensor reads alike with and without padding at the end of its part") { folder =>
    val path = first(folder)
    for extra <- Seq(Nil, model, Seq(name -> Value.Str("  ")), Seq(name -> Value.Str("oak")), Seq(name -> Value.Str("Source"))) do
      val part = bytes(splitNumbers(1, 2, 2) ++ extra, Seq(output))
      // One float occupies four bytes of the last 32.
      for data <- Seq(part, part.dropRight(28)) do
        Files.write(second(folder), data)
        Using.resource(GgufFile.open(path)) { file =>
          assertEquals(Dequant.all(file.tensor(norm.name)).toSeq, norm.f32)
          assertEquals(Dequant.all(file.tensor(output.name)).toSeq, output.f32)
          assertEquals(file.byteSize, Files.size(path) + data.length)
          assertEquals(GgufFile.summary(path).bytes, file.byteSize)
        }
  }

  store.test("a missing last part is named") { folder =>
    refused(first(folder), second(folder).toString, "part 2 of 2")
  }

  store.test("matching counts and distinct tensors do not make two architectures one model") { folder =>
    val metadata = (architecture -> Value.Str("qwen3")) +: splitNumbers(1, 2, 2)
    Files.write(second(folder), bytes(metadata, Seq(output)))
    refused(first(folder), second(folder).toString, architecture)
  }

  store.test("parts of the same architecture and size can name different models") { folder =>
    val metadata = Seq(architecture -> Value.Str("llama"), name -> Value.Str("Pine"))
    Files.write(second(folder), bytes(metadata ++ splitNumbers(1, 2, 2), Seq(output)))
    refused(first(folder), second(folder).toString, name)
  }

  store.test("a part that disagrees about the number of parts or tensors is named") { folder =>
    val path = first(folder)
    Files.write(second(folder), bytes(splitNumbers(1, 3, 2), Seq(output)))
    refused(path, second(folder).toString, "split.count")
    Files.write(second(folder), bytes(splitNumbers(1, 2, 3), Seq(output)))
    refused(path, second(folder).toString, "split.tensors.count")
  }

  store.test("a tensor stored in both parts is named with both files") { folder =>
    Files.write(second(folder), bytes(splitNumbers(1, 2, 2), Seq(norm)))
    refused(first(folder), second(folder).toString, norm.name)
  }
