package scallama.cuda

private[cuda] final case class TimingDevice(card: String, milliwatts: Option[Int], processors: Int, quota: String):
  def key: String = s"$card|power=${milliwatts.fold("unknown")(_.toString)}|processors=$processors|quota=$quota"
