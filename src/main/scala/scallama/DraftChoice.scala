package scallama

import scallama.gguf.GgufFile
import scallama.model.ModelStore
import scala.util.Try

/** What a command line asks to draft with: `--draft on|off|MODEL|FILE`. `--assistant auto|off|FILE`
  * is the earlier spelling of the same choice.
  */
private[scallama] enum DraftChoice:
  /** Nothing was asked for: the engine decides. */
  case AsFits
  case Off
  /** What the model comes with, and a refusal where there is nothing. */
  case Packaged
  /** A model that drafts on its own, or a paired `dflash` file (DFlash2 or DSpark). */
  case Model(ref: String)
  /** A file that reads the states of its target. */
  case Assistant(file: String)

  /** Whether something has to draft. */
  def insists: Boolean = this match
    case AsFits | Off => false
    case Packaged | Model(_) | Assistant(_) => true

  def model: Option[String] = this match
    case Model(ref) => Some(ref)
    case _ => None

  def assistant: Option[String] = this match
    case Packaged => Some("auto")
    case Assistant(file) => Some(file)
    case _ => None

private[scallama] object DraftChoice:
  def of(opts: Args): DraftChoice =
    if opts.flag(CliOption.Draft) && opts.flag(CliOption.Assistant) then
      throw UsageError("--assistant is the earlier name of --draft: give only --draft.")
    else if opts.flag(CliOption.Draft) then opts.required(CliOption.Draft) match
      case "on"  => Packaged
      case "off" => Off
      case ref   => if readsTarget(ref) then Assistant(ref) else Model(ref)
    else if opts.flag(CliOption.Assistant) then opts.required(CliOption.Assistant) match
      case "auto" => Packaged
      case "off"  => Off
      case file   => Assistant(file)
    else AsFits

  /** Whether `ref` is a Gemma 4 assistant. A file that cannot be read is refused at load, with the reason. */
  private def readsTarget(ref: String): Boolean =
    ModelStore.resolve(ref).toOption.flatMap(path => Try(GgufFile.summary(path)).toOption)
      .exists(_.string("general.architecture").contains(PairedDecoder.GemmaAssistant))
