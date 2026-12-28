package scallama

import scallama.model.ModelConfig

/** The cache layout chosen at load, with the reasons for it that startup and server stats report.
  *
  * @param copies whether slots without shared pages copy the beginning that requests have in common
  *               (`PrefixForks`)
  */
private[scallama] final case class PrefixSharing(requested: Option[Boolean], unmet: Seq[String], copies: Boolean = false):
  def active: Boolean = !requested.contains(false) && unmet.isEmpty
  def afterLoad(omission: Option[String]): PrefixSharing = omission match
    case Some(why) if unmet == Seq(PrefixSharing.Paired) =>
      copy(unmet = Seq(s"the bundled decoder needed a private cache and was then left out (${why.stripSuffix(".")})"))
    case _ => this

  def mode: String = requested.fold("auto")(on => if on then "on" else "off")

private[scallama] object PrefixSharing:
  val OneSlot = "one slot"

  private val Paired = "a decoder that came with the model"

  /** `pairs`: whether the engine would take a decoder paired with the model by itself. That
    * decoder drafts on a cache in one piece. When left to choose, the engine keeps the decoder
    * and gives up the shared pages.
    */
  def choose(options: EngineOptions, config: ModelConfig, hasMedia: => Boolean, pairs: => Boolean = false): PrefixSharing =
    forLayout(options, config.sharedKvUnmet ++ Option.when(hasMedia)("a model with image input, sound input or voice output"), pairs)

  private[scallama] def forLayout(options: EngineOptions, layoutUnmet: => Seq[String], pairs: => Boolean): PrefixSharing =
    def blockers =
      Option.when(options.draftModel.nonEmpty)("a draft model").toSeq ++
        Option.when(options.assistantModel.nonEmpty)("a decoder requested with --assistant") ++
        layoutUnmet
    val unmet = options.prefixSharing match
      case Some(false) => Nil
      case Some(true)  => blockers
      case None if options.parallel == 1 => Seq(OneSlot)
      case None if options.stableBatching => Seq("stable batching")
      case None if options.pastContext => Seq("continuation past the slot context")
      case None => blockers.headOption.orElse(Option.when(pairs)(Paired)).toSeq
    PrefixSharing(options.prefixSharing, unmet)
