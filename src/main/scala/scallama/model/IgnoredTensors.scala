package scallama.model

import scallama.gguf.GgufFile

/** Tensors of `file` that the decoder of `family` has no use for, though they can change its answers. */
private[model] final class IgnoredTensors(file: GgufFile, family: String):
  private val names = List.newBuilder[String]

  /** Notes the tensor `name` where the file has it. */
  def unused(name: String): Unit = if file.tensors.contains(name) then names += name

  /** Tells the user which tensors were noted. The same tensor of many layers takes one line. */
  def report(): Unit =
    val alike = names.result().groupBy(_.replaceFirst("""^blk\.\d+\.""", "")).values.toSeq
    for case first :: others <- alike.sortBy(_.head) do
      val more = if others.isEmpty then "" else s" and ${others.size} more like it in other layers"
      Console.err.println(s"${file.path}: the $family decoder ignores '$first'$more: this can change the answer")
