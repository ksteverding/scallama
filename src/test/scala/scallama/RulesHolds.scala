package scallama

/** What the suites of the rules share: a check that names every offence and the rule. */
trait RulesHolds extends NeedsInternalFiles:
  /** Fails with every offence on a line of its own and the rule above them. */
  protected def holds(rule: String, offences: Seq[String]): Unit =
    assert(offences.isEmpty, offences.mkString(s"\nRule: $rule\n", "\n", s"\n${offences.size} offence(s)\n"))
