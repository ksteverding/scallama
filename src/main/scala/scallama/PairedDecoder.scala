package scallama

import scallama.gguf.{GgufFile, GgufSummary}
import scallama.model.{Architecture, ModelStore}
import java.nio.file.Path
import scala.util.Try

/** What the decoder in a model's package is (the `application/vnd.ollama.image.draft` layer
  * of its manifest), as far as the headers of the two files say.
  */
enum PairedDecoder:
  /** A Gemma 4 assistant: it reads its target's states and proposes tokens from them. */
  case Assistant

  /** An ordinary model that writes text in the target's vocabulary: it drafts as a model named with `--draft` does. */
  case Draft

  /** Such a model where it or its target has a recurrent memory, which cannot go back to a
    * position: it is not used.
    */
  case Unfit

  /** Muse Glimmer's DFlash2 or Inkling 2 Mini's DSpark: drafts a whole block at once from hidden states of its target. */
  case Block

  /** Something else: the model runs without it. */
  case Unknown

  /** Whether the engine drafts with it by itself. */
  def usable: Boolean = this == Assistant || this == Draft || this == Block

  /** Whether it drafts for several requests at once without a cache for each of them (`Drafting`). */
  def together: Boolean = this == Assistant || this == Block

object PairedDecoder:
  private[scallama] val GemmaAssistant = "gemma4-assistant"

  /** What speculative decoding with a draft model needs to match in both vocabularies. The
    * headers give it without the words themselves (the engine's own check is of the loaded
    * models): the kind of tokenizer, how many tokens there are and which token ends a text.
    */
  private def vocabulary(file: GgufSummary) =
    (file.string("tokenizer.ggml.model"), file.lists.get("tokenizer.ggml.tokens"), file.number("tokenizer.ggml.eos_token_id"))

  /** Whether a model has layers with a memory of fixed size: linear attention or short convolutions. */
  private def remembers(file: GgufSummary): Boolean =
    file.string("general.architecture").exists(family => Seq("ssm.state_size", "shortconv.l_cache").exists(key => file.number(s"$family.$key").isDefined))

  /** Whether a file is a model the engine runs to write text: of a family it runs, and neither a decision nor an embedding model. */
  private def writes(file: GgufSummary): Boolean =
    file.string("general.architecture").exists { family =>
      Architecture.parse(family).exists(_.runnable) && file.string(s"$family.decision.type").isEmpty && file.number(s"$family.pooling_type").isEmpty
    }

  def classify(decoder: GgufSummary, target: GgufSummary): PairedDecoder =
    val family = decoder.string("general.architecture")
    if family.contains(GemmaAssistant) then Assistant
    else if family.contains(Architecture.Dflash.id) then
      if target.string("general.architecture").exists(a => a == Architecture.MuseGlimmer.id || a == Architecture.Inkling2Loop.id) then Block else Unknown
    else if !writes(decoder) || vocabulary(decoder)._2.isEmpty || vocabulary(decoder) != vocabulary(target) then Unknown
    else if remembers(decoder) || remembers(target) then Unfit
    else Draft

  /** The decoder that comes with the model `ref` names, and what it is; none for a file given
    * by its path and for a model without one. A decoder that cannot be read is unknown.
    */
  def of(ref: String): Option[(Path, PairedDecoder)] =
    for
      decoder <- ModelStore.assistant(ref).toOption
      target  <- ModelStore.resolve(ref).toOption
    yield decoder -> Try(classify(GgufFile.summary(decoder), GgufFile.summary(target))).getOrElse(Unknown)

  /** The decoder the engine takes by itself for `ref`: one it can draft with. */
  def usable(ref: String): Option[Path] = of(ref).collect { case (path, kind) if kind.usable => path }

  /** Whether the decoder `ref` comes with drafts for several requests at once. */
  def together(ref: String): Boolean = of(ref).exists(_(1).together)

  /** The decoder `--draft on` asks for, or the sentence that says why there is none to use. */
  def asked(ref: String): Either[String, Path] =
    ModelStore.assistant(ref).flatMap { path =>
      of(ref).map(_._2) match
        case Some(Unknown) => Left(Messages.unknownDecoder(ref, asked = true))
        case Some(Unfit)   => Left(Messages.unfitDecoder(ref, asked = true))
        case _             => Right(path)
    }

  /** What a user is told at load of a decoder the model runs without; nothing of one that is used or of none. */
  def line(ref: String): Option[String] = of(ref).map(_._2).collect {
    case Unknown => Messages.unknownDecoder(ref, asked = false)
    case Unfit   => Messages.unfitDecoder(ref, asked = false)
  }
