package scallama.backend

/** What layers other than attention remember of a sequence, on the CPU backend: for each
  * layer, the matrices of its value heads, column after column, and the rows its convolution
  * still needs. For the whole sequence, the rows an n-gram convolution still needs and the
  * open index blocks.
  */
final case class DeltaMemory(maps: IArray[Array[Float]], inputs: IArray[Array[Float]], history: Array[Float] = Array.emptyFloatArray,
    @scala.annotation.unroll private[backend] val after: Vector[KeptAfter[DeltaMemory]] = Vector.empty):
  private[backend] def copyTo(to: DeltaMemory): Unit =
    for (source, target) <- planes.zip(to.planes) do System.arraycopy(source, 0, target, 0, source.length)

  def planes: Seq[Array[Float]] = (maps ++ inputs).toSeq :+ history

  /** Makes `to` start, in every layer, with the first `part` of this memory. */
  def copyTo(to: DeltaMemory, part: MemorySize): Unit =
    def copy(from: IArray[Array[Float]], to: IArray[Array[Float]], n: Int): Unit =
      for (source, target) <- from.zip(to) do System.arraycopy(source, 0, target, 0, n)
    copy(maps, to.maps, part.matrices)
    copy(inputs, to.inputs, part.window)
    System.arraycopy(history, 0, to.history, 0, history.length)
