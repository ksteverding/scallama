package scallama.cuda

import scallama.properties.Draw

/** What an engine would time is dealt out to it instead. On the software card no way is faster than another. */
private[scallama] object DealtTrials:
  /** The first way of each comparison is the fastest. */
  def first[A](run: => A): A = having(_ => 0)(run)

  /** By a number: over many cases every way has its turn, and a case that fails takes the same ways when it runs again. */
  def during[A](number: Int)(run: => A): A =
    val draw = Draw(number)
    having(among => draw.synchronized(draw.below(among)))(run)

  private def having[A](deal: Int => Int)(run: => A): A =
    val before = Trials.dealt.getAndSet(Some(deal))
    try run finally Trials.dealt.set(before)
