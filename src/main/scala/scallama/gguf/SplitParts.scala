package scallama.gguf

import java.nio.file.{Files, Path}
import java.util.Locale

/** One file of a model, as `SplitParts` looks at it. */
private[gguf] trait Part:
  def path: Path
  def number(key: String): Option[Long]
  def string(key: String): Option[String]
  def names: Iterable[String]

/** The files of a split model.
  *
  * llama.cpp's `gguf-split` writes a large model as files named `NAME-00001-of-00003.gguf`.
  * Each file says which part it is (`split.no`, from 0), how many parts there are
  * (`split.count`) and how many tensors they hold together (`split.tensors.count`). The first
  * part has the metadata of the model and may have no tensor. The other parts may have nothing
  * but these three numbers and their own tensors.
  */
private[scallama] object SplitParts:
  private val Named = """(?s)(.*)-(\d{5})-of-(\d{5})\.gguf""".r
  private val No      = "split.no"
  private val Count   = "split.count"
  private val Tensors = "split.tensors.count"

  /** Whether `part` is a part of a split model other than the first. */
  private[gguf] def later(part: Part): Boolean = count(part) > 1 && part.number(No).exists(_ > 0)

  // A model that was merged back into one file says 0, and one split into one file says 1.
  private def count(part: Part): Long = part.number(Count).getOrElse(0L)

  /** How the name of part `no` of `count` ends. A locale with its own digits does not change it. */
  def ending(no: Long, count: Long): String = "-%05d-of-%05d.gguf".formatLocal(Locale.ROOT, no, count)

  /** All files of the model whose first file is `first`, in order.
    *
    * A model of one file gives `first` alone. The other files lie next to `first`, and `read`
    * reads each of them.
    */
  private[gguf] def of[P <: Part](first: P)(read: Path => P): Seq[P] =
    val parts = count(first)
    if parts <= 1 then Seq(first)
    else
      val prefix = first.path.getFileName.toString match
        case Named(prefix, no, of) if of.toLong == parts =>
          numbered(first, no.toLong, parts)
          prefix
        case _ if later(first) =>
          throw GgufError(s"${first.path} is part ${said(first)} of $parts of a split model: give the model's first part, whose name ends in ${ending(1, parts)}")
        case _ =>
          throw GgufError(s"${first.path} is the first of $parts parts of a split model, and the others are found by its name, which has to end in ${ending(1, parts)}")
      def beside(no: Long): Path = first.path.resolveSibling(prefix + ending(no, parts))
      if later(first) then throw GgufError(s"${first.path} is part ${said(first)} of $parts of a split model: give its first part, ${beside(1)}")
      val all = first +: (2L to parts).map { no =>
        val path = beside(no)
        if !Files.isRegularFile(path) then throw GgufError(s"$path is not there: it is part $no of $parts of ${first.path}, and the model needs all of them")
        val part = read(path)
        if count(part) != parts || part.number(Tensors) != first.number(Tensors) then throw GgufError(s"$path is not a part of the model in ${first.path}: the two differ in $Count or $Tensors")
        numbered(part, no, parts)
        part
      }
      whole(all)
      all

  /** The number of a part, from 1 as in its name. */
  private def said(part: Part): String = part.number(No).fold("(unnumbered)")(no => (no + 1).toString)

  private def numbered(part: Part, no: Long, parts: Long): Unit =
    if !part.number(No).contains(no - 1) then
      throw GgufError(s"${part.path} holds part ${said(part)} of $parts and not part $no, which its name says: get part $no again")

  /** Checks that the parts hold each tensor once and hold as many tensors as the first part says. */
  private def whole(parts: Seq[Part]): Unit =
    for key <- Seq("general.architecture", "general.name") do
      // Some writers give the model a placeholder name of "Source".
      val declared = for
        part <- parts
        value <- part.string(key).map(_.strip) if value.nonEmpty
        if key != "general.name" || !value.equalsIgnoreCase("Source")
      yield part.path -> value
      declared.headOption.foreach { (first, value) =>
        declared.find((_, other) => !value.equalsIgnoreCase(other)).foreach { (path, _) =>
          throw GgufError(s"$path is not a part of the model in $first: the two differ in $key")
        }
      }
    parts.flatMap(part => part.names.map(_ -> part.path)).groupMap(_._1)(_._2).find(_._2.size > 1).foreach { (name, paths) =>
      throw GgufError(s"tensor '$name' is both in ${paths(0)} and in ${paths(1)}: they are not parts of one model")
    }
    val held = parts.map(_.names.size.toLong).sum
    if !parts.head.number(Tensors).contains(held) then
      throw GgufError(s"the ${parts.size} parts of ${parts.head.path} hold $held tensors, and $Tensors says ${parts.head.number(Tensors).fold("nothing")(_.toString)}: they are not parts of one model")
