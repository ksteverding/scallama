package scallama.model

/** Describes the mixture-of-experts feed-forward blocks of a model. Every layer has `count`
  * experts, each with `hidden` inner units. A row uses the `used` experts its router scores
  * highest.
  */
final case class ExpertShape(count: Int, used: Int, hidden: Int):
  require(used >= 1 && used <= count, s"expert_used_count is $used for $count experts")
