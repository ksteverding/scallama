package scallama.backend

/** How much a backend measures when a model is loaded, of what it chooses by measuring. */
enum Measuring:
  /** What an earlier start measured and kept holds; only what is missing is measured. */
  case AsKept

  /** The same for what is chosen, and everything it could choose from is measured
    * besides, for a report of the timings: nothing that was kept changes (`scallama bench`).
    * Products and expert batches are timed so; attention has no report of timings, and its
    * kept plan is what a report shows.
    */
  case ForReport

  /** Everything is measured anew and replaces what was kept (`scallama tune`). */
  case Anew

  /** Whether everything a backend could choose from is measured. */
  def everything: Boolean = this != AsKept
