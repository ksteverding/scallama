package scallama

/** Limits that belong to the engine rather than to one model. */
private object EngineLimits:
  /** Most steps of a spoken answer, each a token or a frame of 80 ms. */
  val MostSpeech = 2000

  /** Rows in one pass for a model that reads a prompt as a whole and takes images: room for
    * the most tiles of a picture, the picture itself and the words about them.
    */
  val WholeWithImages = 4096
