package scallama.sampling

/** The candidates have matched all bytes before `at`. Each format decides what ends a name. */
private[sampling] object ToolNames:
  type Bytes[A] = Vector[(Array[Byte], A)]

  inline def advance[A, B](names: Bytes[A], at: Int, b: Int)(inline next: Bytes[A] => B): Option[B] =
    val kept = names.filter((word, _) => at < word.length && (word(at) & 255) == b)
    Option.when(kept.nonEmpty)(next(kept))

  inline def ended[A, B](names: Bytes[A], at: Int)(inline next: A => B): Option[B] =
    names.collectFirst { case (word, value) if word.length == at => next(value) }

  /** Formats restricted to ASCII can use the original strings. */
  inline def ascii[A, B](names: Vector[(String, A)], at: Int, b: Int)(inline next: Vector[(String, A)] => B): Option[B] =
    val kept = names.filter((word, _) => at < word.length && word(at) == b)
    Option.when(kept.nonEmpty)(next(kept))

  inline def endedAscii[A, B](names: Vector[(String, A)], at: Int)(inline next: A => B): Option[B] =
    names.collectFirst { case (word, value) if word.length == at => next(value) }
