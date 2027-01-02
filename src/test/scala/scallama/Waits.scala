package scallama

/** `assert` for a condition that waits for another thread. munit works out the condition of its own
  * `assert` while it holds a lock of the suite. A wait in there keeps every other thread of the test from its
  * next `assert`, and with that often from what is waited for. Here the wait is over before munit is asked.
  */
def assertWaited(condition: Boolean, clue: => Any = "what the test waited for did not come")(using munit.Location): Unit =
  munit.Assertions.assert(condition, clue)
