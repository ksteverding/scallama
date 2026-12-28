package scallama.backend

/** How much a backend measures when a model is loaded, of what it chooses by measuring. */
enum Measuring:
  /** Uses what an earlier start measured and kept, and measures only what is missing. */
  case AsKept

  /** Chooses as `AsKept` does, and also measures everything the backend could choose from,
    * for a report of the timings. Nothing that was kept changes (`scallama bench`). Products
    * and expert batches are timed this way. Attention has no report of timings, so a report
    * shows its kept plan.
    */
  case ForReport

  /** Everything is measured anew and replaces what was kept (`scallama tune`). */
  case Anew

  /** Whether everything a backend could choose from is measured. */
  def everything: Boolean = this != AsKept
