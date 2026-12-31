package scallama.model

/** Where an input is in a model with positions on several axes, and the position the input
  * after it starts from.
  */
private[model] final case class InputPosition(time: Int, row: Int, column: Int, next: Int):
  def axes: Seq[Int] = Seq(time, row, column)

private[model] object InputPosition:
  /** Before the first input. */
  val Start: InputPosition = InputPosition(0, 0, 0, 0)

  /** Text at `position`: the same on every axis. */
  def text(position: Int): InputPosition = InputPosition(position, position, position, position + 1)

  /** For models with positions on several axes, where each input is. Text advances on all
    * axes together. An image stays at one time while its rows and columns count up from
    * there. What follows the image moves on by the longer of its sides.
    */
  def of(inputs: Array[Input], sources: Sources, start: InputPosition, width: Int): IndexedSeq[InputPosition] =
    inputs.iterator.scanLeft(start) { (before, input) =>
      input.source.map(sources).filter(_.columns > 0) match
        case None => InputPosition.text(before.next)
        case Some(picture) =>
          val row  = input.fold(_ => 0)((_, row) => row)
          val rows = picture.values.length / width
          // Rows arrive in order, so every row after the first already sees its image's time
          // in the previous `InputPosition`.
          val time = if row == 0 then before.next else before.time
          val next = if row == rows - 1 then time + Math.max(picture.columns, rows / picture.columns) else time
          InputPosition(time, time + row / picture.columns, time + row % picture.columns, next)
      }.drop(1).toIndexedSeq
