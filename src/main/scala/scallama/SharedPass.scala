package scallama

/** How a pass that shares the device with a sequence that is generating is sized. It says how
  * many rows the pass may take, and how the rows of a batch are shared among its sequences. It
  * is kept apart from the scheduler that asks, so that either can be read on its own.
  */
private object SharedPass:
  enum Pass:
    case Normal, Decode, PairFirst, PairLast
    case Prefill(rows: Int)

  /** The longest time a pass may take when it also carries a sequence that is generating. The
    * stream of that sequence pauses for that time.
    */
  val Seconds = 0.25

  /** The most rows in such a pass before the device's speed is known, and the fewest ever. */
  val Rows    = 256
  val MinRows = 32

  /** The most rows in a pass that also carries a generating sequence, given how many rows a
    * second prompts were read at so far. It takes as many rows as can be read in `Seconds`.
    */
  def sharedBatch(rowsPerSecond: Option[Double], maxPass: Int): Int =
    rowsPerSecond.fold(Math.min(Rows, maxPass))(rate => Math.clamp((rate * Seconds).toLong, Math.min(MinRows, maxPass), maxPass))

  /** A pass has to have this many rows for its speed to say something about reading prompts. */
  val RatedPassRows = 32

  /** The speed after another pass: mostly what it was, so that one slow pass changes little. */
  def smoothed(before: Option[Double], rowsPerSecond: Double): Double = before.fold(rowsPerSecond)(_ * 0.7 + rowsPerSecond * 0.3)

  /** Returns one number for each sequence: how many of its pending inputs it evaluates in the next pass.
    * Each sequence gets at least one input. The rest of `batch` goes to prompts that are still
    * being read, in order. An image goes into one pass whole, even where that makes the pass
    * longer than `batch`. If the pass cannot hold it at all (`maxPass`), its sequence waits for
    * the next pass and gets 0.
    */
  def shares(jobs: Seq[Job], batch: Int, maxPass: Int): Seq[Int] =
    val (takes, _, _) = jobs.foldLeft((Vector.empty[Int], batch - jobs.length, maxPass - jobs.length)) {
      case ((takes, spare, room), job) =>
        val wanted = job.passLength(1 + spare)
        val take   = if wanted - 1 <= room then wanted else 0
        val extra  = Math.max(0, take - 1) // beyond the one input already counted for every sequence
        (takes :+ take, Math.max(0, spare - extra), room - extra)
    }
    takes
