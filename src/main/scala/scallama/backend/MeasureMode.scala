package scallama.backend

/** How much a backend measures when a model is loaded, of what it chooses by measuring. */
enum MeasureMode:
  /** Uses what an earlier start measured and kept, and measures only what is missing. */
  case AsKept

  /** Chooses as `AsKept` does, and also measures everything the backend could choose from,
    * for a report of the timings. Nothing that was kept changes (`scallama bench`). Products
    * and expert batches are timed this way. Attention has no report of timings, so a report
    * shows its kept plan.
    */
  case ForReport

  /** A pair of normal loads for bench, with normal prompt lookup and no changes to saved routes. */
  case ForDraft
