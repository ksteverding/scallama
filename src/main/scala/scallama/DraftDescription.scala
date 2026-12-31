package scallama

import scallama.cuda.FileStore
import scallama.gguf.GgufFile
import scallama.model.{Architecture, ModelConfig}
import scallama.tokenizer.Tokenizer
import java.nio.file.Path
import scala.util.{Try, Using}

/** What a local model's headers say about its use with a separate draft. */
private[scallama] final case class DraftDescription(stamp: ModelStamp, bytes: Long, vocabulary: String,
    family: Architecture, experts: Boolean, cap: Option[Float], splits: Boolean):
  def matches(other: DraftDescription): Boolean =
    stamp != other.stamp && vocabulary == other.vocabulary &&
      !(family == Architecture.NemoChonk && other.family == Architecture.NemoChonk)

private[scallama] object DraftDescription:
  private val Kind = "draft-headers"

  /** The first part finds the record. Every part must still be there and unchanged.
    * This cache is only for listing. A load checks the actual mapped files.
    */
  def read(path: Path, kept: FileStore, open: Path => GgufFile = GgufFile.draftHeader): DraftDescription =
    val first = stamp(path, 1)
    val key = FileStore.key("v2", first.key)
    kept.boundedText(Kind, key, 1024).flatMap { text =>
      Try {
        val body = text.drop(32)
        require(text.take(32) == FileStore.key(key, body))
        val data = ujson.read(body)
        val id = stamp(path, data("parts").num.toInt)
        require(id.key == data("id").str)
        DraftDescription(id, data("bytes").str.toLong, data("vocab").str, Architecture.valueOf(data("family").str),
          data("experts").bool, data("cap").numOpt.map(_.toFloat), data("splits").bool)
      }.toOption
    }.getOrElse {
      // Identify every part before mapping any weights. A replacement of a later
      // part after mapping must not give the old header the new file's identity.
      val parts = GgufFile.partSummary(path).number("split.count").getOrElse(1L).max(1L)
      val id = stamp(path, Math.toIntExact(parts))
      Using.resource(open(path)) { file =>
        require(file.files.size == id.parts, s"$path changed its number of parts")
        val model = describe(file, id)
        require(first == stamp(path, 1) && id == stamp(path, id.parts), s"$path changed while reading its header")
        if file.mappedIdentity.isDefined then
          val body = ujson.write(ujson.Obj("parts" -> id.parts, "id" -> id.key, "bytes" -> model.bytes.toString,
            "vocab" -> model.vocabulary, "family" -> model.family.toString, "experts" -> model.experts,
            "splits" -> model.splits, "cap" -> model.cap.fold[ujson.Value](ujson.Null)(c => ujson.Num(c.toDouble))))
          kept.keep(Kind, key, FileStore.key(key, body) + body)
        model
      }
    }

  private def stamp(path: Path, parts: Int): ModelStamp =
    ModelStamp.read(path, parts).getOrElse(throw IllegalArgumentException(s"cannot identify the files of $path"))

  private def describe(file: GgufFile, id: ModelStamp): DraftDescription =
    // Lightning reads router weights while making its configuration.
    require(file[String]("general.architecture") != Architecture.NemotronHMoe.id,
      "Nemotron Lightning does not support a separate draft")
    require(file.get[String]("general.type").forall(_ == "model"), "a draft needs a text model")
    val config = ModelConfig.fromGguf(file)
    require(config.causal && config.pooling.isEmpty && config.decision.isEmpty && config.architecture.runnable,
      "separate drafts need models that generate text")
    require(!config.remembers, "a separate draft needs both models to go back to any position, which recurrent memory cannot do")
    val kind = file[String]("tokenizer.ggml.model")
    val splits = Set("gpt2", "llama", "gemma4", "t5", "bert")(kind) &&
      Tokenizer.splits(kind, file.get[String]("tokenizer.ggml.pre").getOrElse("default"))
    DraftDescription(id, file.byteSize, DraftVocabulary.fingerprint(file, config), config.architecture, config.experts.nonEmpty, config.attentionSoftCap, splits)
