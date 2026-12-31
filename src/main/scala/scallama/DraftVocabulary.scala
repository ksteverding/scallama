package scallama

import scallama.gguf.GgufFile
import scallama.model.ModelConfig
import java.security.MessageDigest
import java.util.HexFormat

/** Whether two models mean the same by their token IDs. Only the target splits the prompt and
  * decides where an answer ends, and it checks every proposal. So its tokenizer alone counts for
  * merges, scores, the chat format and the IDs for the start, padding and further ends. What has to
  * agree is the text of the ordinary tokens and the end token. Conversions of one model often name
  * a reserved or added token differently. A proposal of such a token is only a guess that fails.
  */
private[scallama] object DraftVocabulary:
  private val Eos = "tokenizer.ggml.eos_token_id"
  private val Kind = "tokenizer.ggml.model"
  private val Types = "tokenizer.ggml.token_type"
  private val Words = "tokenizer.ggml.tokens"
  private val Same = "the draft model must use the same vocabulary and EOS as the main model"

  /** The token types that stand for no ordinary text: unknown, control, added by the user, unused. */
  private val Special = Set(2, 3, 4, 5)

  /** A draft may supply no tokenizer, or a part of one. What it says must agree with the target. */
  def check(target: GgufFile, config: ModelConfig, draft: GgufFile, small: ModelConfig): Unit =
    require(small.vocabSize == config.vocabSize && draft.get[Int](Eos).forall(_ == target[Int](Eos)), Same)
    require(draft.get[String](Kind).forall(_ == target[String](Kind)), Same)
    if draft.metadata.contains(Words) then
      val count = Seq(target, draft).map(_.tokenTable.fold(0)(_.size)).min.min(config.vocabSize)
      val special = specialIn(target)
      require(count > 0 && words(target, count, special) == words(draft, count, special), Same)

  /** The same for files that are found by themselves, so each has to name all its tokens. */
  def fingerprint(file: GgufFile, config: ModelConfig): String =
    val count = file.tokenTable.fold(0)(_.size)
    require(count > 0 && count == config.vocabSize,
      s"the tokenizer lists $count tokens but the model can generate ${config.vocabSize} different IDs")
    s"${file[String](Kind)} $count ${file[Int](Eos)} ${words(file, count, specialIn(file))}"

  private def specialIn(file: GgufFile): Int => Boolean =
    val types = file.get[IArray[Int]](Types).getOrElse(IArray.empty[Int])
    id => id < types.length && Special(types(id))

  private def words(file: GgufFile, count: Int, special: Int => Boolean): String =
    val hash = MessageDigest.getInstance("SHA-256")
    file.tokenTable.foreach(_.fingerprint(hash, count, special))
    HexFormat.of().formatHex(hash.digest())
