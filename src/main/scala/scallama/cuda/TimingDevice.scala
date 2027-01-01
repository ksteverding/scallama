package scallama.cuda

/** The name of a card as people read it. All cards of a kind have it, whatever their driver, so nothing
  * that is measured may be kept under it: that goes by `TimingDevice`.
  */
final case class ShownName(shown: String)

private[cuda] final case class TimingDevice(card: String, milliwatts: Option[Int], processors: Int, quota: String):
  def key: String = s"$card|power=${milliwatts.fold("unknown")(_.toString)}|processors=$processors|quota=$quota"
