package scallama

/** What the scheduler needs of a voice: the code head and the codec, apart from the model
  * that speaks. `Lfm3Speaker` is the one at work; a test can give a voice whose sound is
  * scripted.
  */
private[scallama] trait Voice:
  def codebooks: Int
  def codes: Int
  def endCode: Int
  def rate: Int
  def temperature: Float
  def topK: Int
  def penalty: Float
  def penaltyFrames: Int
  def propose(from: Array[Float], known: Array[Int]): Array[Float]
  def said(frame: Array[Int]): Array[Float]
  def sounding(): Voice.Sounding

private[scallama] object Voice:
  /** The sound of frames of codes, a stretch at a time. */
  trait Sounding:
    def more(frames: Array[Int], before: Int): Array[Float]
    def end(): Array[Float]
