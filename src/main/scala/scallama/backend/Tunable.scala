package scallama.backend

import java.nio.file.Path

/** A choice that a backend made when the model was loaded and that can be tried again while
  * serving. The try is made with requests generating, which is what the choice is for and
  * what a short measurement at load is not (`scallama tune`).
  *
  * @param what   what is chosen, in words
  * @param rows   the number of requests together that the choice is for
  * @param ways   the ways worth trying, in words
  * @param chosen the one of them that is current
  */
final case class Tunable(what: String, rows: Int, ways: Seq[String], chosen: String)

/** Load-time choices for shared Q8 decode: one is tried in memory, and the final measurement
  * is published. `settled` says that a model with heads of `widths` has no choice to
  * measure: the 8-bit pages of some of its heads are read through their tables whatever a
  * trial would find.
  */
private[scallama] trait PagedQ8Tuning:
  def configure(model: Path, heads: Seq[Heads], slots: Int, positions: Int): Unit
  def settled(widths: Seq[Int]): Boolean
  def select(rows: Int, reach: Int, direct: Boolean, keep: Boolean = false): Boolean
