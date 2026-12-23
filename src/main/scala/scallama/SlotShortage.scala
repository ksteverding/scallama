package scallama

/** Says how many sequence slots fit once a further one has found no memory. Every waiting
  * request tries again, so a count is said when it changes and not at each try, and a slot
  * that fits later is said too: the last line is what holds. The scheduler's thread owns it.
  */
private final class SlotShortage:
  // The count said last, none before the first shortage.
  private var said = Option.empty[Int]

  private def say(fit: Int, line: String): Unit =
    if !said.contains(fit) then
      said = Some(fit)
      Console.err.println(line)

  private def serving(fit: Int) = s"serving $fit ${if fit == 1 then "slot" else "slots"}"

  /** A slot beyond the `fit` that there are found no memory. */
  def refused(fit: Int, error: Throwable): Rejection =
    say(fit, s"no memory for sequence slot ${fit + 1}, ${serving(fit)}: ${error.getMessage}")
    Rejection.NoCapacity(s"no memory for another sequence slot: ${error.getMessage}")

  /** A slot was made and there are `fit` now. */
  def made(fit: Int): Unit =
    if said.nonEmpty then say(fit, s"there is memory for sequence slot $fit now, ${serving(fit)}")
