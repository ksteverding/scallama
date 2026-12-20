package scallama

/** Wall time at the embedding request boundaries. The layer clock measures submission
  * on CUDA. Reading the pooled vectors waits for any work still on the device.
  */
private[scallama] object EncoderTiming:
  val enabled = sys.env.get("SCALLAMA_ENCODER_TIMING").contains("1")
  def start: Long = if enabled then System.nanoTime() else 0L

  def elapsed(stage: String, count: Int, start: Long): Unit =
    if enabled then
      val micros = (System.nanoTime() - start) / 1e3
      Console.err.println(f"encoder $stage count=$count us=$micros%.1f")

  inline def apply[A](inline stage: String, inline count: Int)(inline work: A): A =
    if enabled then
      val start = System.nanoTime()
      try work finally elapsed(stage, count, start)
    else work
