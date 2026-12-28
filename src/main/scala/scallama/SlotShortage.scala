package scallama

/** Reports how many sequence slots fit after one more slot has found no memory. Every waiting
  * request tries again, so a count is printed only when it changes, not at every try. A slot
  * that fits later is printed too: the last line is the one that holds. The scheduler's thread
  * owns it.
  */
private final class SlotShortage:
  // The count printed last, or none before the first shortage.
  private var said = Option.empty[Int]

  private def say(fit: Int, line: String): Unit =
    if !said.contains(fit) then
      said = Some(fit)
      Console.err.println(line)

  private def serving(fit: Int) = s"serving $fit ${if fit == 1 then "slot" else "slots"}"

  /** A request for a slot beyond the `fit` slots found no memory. */
  def refused(fit: Int, error: Throwable): Rejection =
    say(fit, s"no memory for sequence slot ${fit + 1}, ${serving(fit)}: ${error.getMessage}")
    Rejection.NoCapacity(s"no memory for another sequence slot: ${error.getMessage}")

  /** A slot was made and there are `fit` now. */
  def made(fit: Int): Unit =
    if said.nonEmpty then say(fit, s"there is memory for sequence slot $fit now, ${serving(fit)}")
