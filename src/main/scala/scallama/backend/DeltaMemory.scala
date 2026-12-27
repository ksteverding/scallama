package scallama.backend

/** What layers that are not attention remember of a sequence, on the processor: per layer the matrices of its
  * value heads, column after column, and the rows its convolution still needs; for the sequence as a
  * whole, the rows an n-gram convolution still needs and the open index blocks.
  */
final case class DeltaMemory(maps: IArray[Array[Float]], inputs: IArray[Array[Float]], history: Array[Float] = Array.emptyFloatArray):
  def planes: Seq[Array[Float]] = (maps ++ inputs).toSeq :+ history

  /** Makes `to` begin, in every layer, with the first `part` of this. */
  def copyTo(to: DeltaMemory, part: MemorySize): Unit =
    def copy(from: IArray[Array[Float]], to: IArray[Array[Float]], n: Int): Unit =
      for (source, target) <- from.zip(to) do System.arraycopy(source, 0, target, 0, n)
    copy(maps, to.maps, part.matrices)
    copy(inputs, to.inputs, part.window)
    System.arraycopy(history, 0, to.history, 0, history.length)
