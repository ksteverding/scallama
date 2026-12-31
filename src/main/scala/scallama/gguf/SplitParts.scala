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

  /** A table and its scale may be in different parts. In that case start with the
    * first part and run the usual checks, reusing the part that was already opened.
    */
  private[gguf] def forTensor[P <: Part](part: P, missingScale: => Boolean)(read: Path => P): Seq[P] =
    if !later(part) then of(part)(read)
    else if !missingScale then Seq(part)
    else
      val parts = count(part)
      val first = part.path.getFileName.toString match
        case Named(prefix, no, total) if total.toLong == parts && no.toLong <= parts =>
          numbered(part, no.toLong, parts)
          part.path.resolveSibling(prefix + ending(1, parts))
        case _ => throw GgufError(s"${part.path} has the n-gram table without its scale: give the first part ending in ${ending(1, parts)}")
      if !Files.isRegularFile(first) then throw GgufError(s"${part.path} has the n-gram table without its scale: missing first part $first")
      val head = read(first)
      if count(head) != parts then throw GgufError(s"$first and ${part.path} differ in $Count")
      of(head)(path => if path == part.path then part else read(path))

  /** All files of the model whose first file is `first`, in order.
    *
    * A model of one file gives `first` alone. The other files lie next to `first`, and `read`
    * reads each of them.
    */
  private[gguf] def of[P <: Part](first: P)(read: Path => P): Seq[P] =
    val parts = count(first)
    if parts <= 1 then Seq(first)
    else
      val prefix = prefixOf(first, parts)
      def beside(no: Long): Path = first.path.resolveSibling(prefix + ending(no, parts))
      if later(first) then
        throw GgufError(s"${first.path} is part ${said(first)} of $parts of a split model: give its first part, ${beside(1)}")
      val all = first +: (2L to parts).map(no => part(first, beside(no), no, parts)(read))
      whole(all)
      all

  private def prefixOf(first: Part, parts: Long): String =
    first.path.getFileName.toString match
      case Named(stem, no, total) if total.toLong == parts =>
        numbered(first, no.toLong, parts)
        stem
      case _ if later(first) =>
        throw GgufError(s"${first.path} is part ${said(first)} of $parts of a split model: " +
          s"give the model's first part, whose name ends in ${ending(1, parts)}")
      case _ =>
        throw GgufError(s"${first.path} is the first of $parts parts of a split model, " +
          s"and the others are found by its name, which has to end in ${ending(1, parts)}")

  private def part[P <: Part](first: P, path: Path, no: Long, parts: Long)(read: Path => P): P =
    if !Files.isRegularFile(path) then
      throw GgufError(s"$path is not there: it is part $no of $parts of ${first.path}, and the model needs all of them")
    val found = read(path)
    if count(found) != parts || found.number(Tensors) != first.number(Tensors) then
      throw GgufError(s"$path is not a part of the model in ${first.path}: the two differ in $Count or $Tensors")
    numbered(found, no, parts)
    found

  /** The number of a part, from 1 as in its name. */
  private def said(part: Part): String = part.number(No).fold("(unnumbered)")(no => (no + 1).toString)

  private def numbered(part: Part, no: Long, parts: Long): Unit =
    if !part.number(No).contains(no - 1) then
      throw GgufError(s"${part.path} holds part ${said(part)} of $parts and not part $no, which its name says: get part $no again")

  /** Checks that the parts hold each tensor once and hold as many tensors as the first part says. */
  private def whole(parts: Seq[Part]): Unit =
    agreeOnMetadata(parts, "general.architecture")
    agreeOnMetadata(parts, "general.name")
    noRepeatedTensors(parts)
    val held = parts.map(_.names.size.toLong).sum
    val declared = parts.head.number(Tensors)
    if !declared.contains(held) then
      throw GgufError(s"the ${parts.size} parts of ${parts.head.path} hold $held tensors, " +
        s"and $Tensors says ${declared.fold("nothing")(_.toString)}: they are not parts of one model")

  private def agreeOnMetadata(parts: Seq[Part], key: String): Unit =
    // Some writers give the model a placeholder name of "Source".
    val declared = for
      part <- parts
      value <- part.string(key).map(_.strip) if value.nonEmpty
      if key != "general.name" || !value.equalsIgnoreCase("Source")
    yield part.path -> value
    for
      (first, value) <- declared.headOption
      (path, _) <- declared.find((_, other) => !value.equalsIgnoreCase(other))
    do throw GgufError(s"$path is not a part of the model in $first: the two differ in $key")

  private def noRepeatedTensors(parts: Seq[Part]): Unit =
    val locations = parts.flatMap(part => part.names.map(_ -> part.path))
    val paths = locations.groupMap(_._1)(_._2)
    for (name, files) <- paths.find(_._2.size > 1) do
      throw GgufError(s"tensor '$name' is both in ${files(0)} and in ${files(1)}: they are not parts of one model")
