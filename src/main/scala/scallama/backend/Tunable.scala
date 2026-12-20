package scallama.backend

/** A choice a backend made when the model was loaded that can be tried again at work:
  * with requests generating, which is what the choice is for and what a short measurement
  * at load is not (`scallama tune`).
  *
  * @param what   what is chosen, as one would say it
  * @param rows   the number of requests together that the choice is for
  * @param ways   the ways worth trying, as one would say them
  * @param chosen the one of them that stands
  */
final case class Tunable(what: String, rows: Int, ways: Seq[String], chosen: String)

/** Load choices for shared Q8 decode, try one in memory and publish the final measurement.
  * `settled` says that a model with heads of `widths` has no choice to measure: 8-bit pages
  * of some of its heads are read through their tables whatever a trial would find.
  */
private[scallama] trait PagedQ8Tuning:
  def configure(model: java.nio.file.Path, heads: Seq[Heads], slots: Int, positions: Int): Unit
  def settled(widths: Seq[Int]): Boolean
  def select(rows: Int, reach: Int, direct: Boolean, keep: Boolean = false): Boolean
