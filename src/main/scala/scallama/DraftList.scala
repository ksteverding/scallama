package scallama

import scallama.cuda.FileStore
import scallama.model.{Architecture, ModelStore}
import java.nio.file.Path
import scala.util.Try

/** Local models with the same vocabulary. Placement and speed depend on the device. */
private[scallama] object DraftList:
  final case class Match(name: String, bytes: Long, notes: Seq[String])
  final case class Result(matches: Seq[Match], unreadable: Seq[String])

  def run(target: String, json: Boolean): Unit =
    val result = find(target, ModelStore.roots, FileStore.byDefault)
    result.unreadable.foreach(Console.err.println)
    println(if json then ujson.write(asJson(result), indent = 2) else text(result))

  def find(target: String, roots: Seq[Path], kept: FileStore): Result =
    val path = ModelStore.resolve(target, roots).fold(why => throw UsageError(why), identity)
    val own = Try(DraftDescription.read(path, kept)).fold(e => throw UsageError(s"$target cannot use a separate draft: ${Messages.text(e)}"), identity)
    if !own.splits then throw UsageError(s"$target uses an unsupported tokenizer")
    val listing = ModelStore.listing(roots)
    val matches = for
      model <- listing.models
      if ModelStore.resolve(model.name, roots).contains(model.weights)
      other <- Try(DraftDescription.read(model.weights, kept)).toOption if own.matches(other)
    yield other.stamp -> describe(own, model.name, other)
    Result(matches.distinctBy(_._1).map(_._2).sortBy(m => (m.bytes, m.name)), listing.unreadable)

  private def describe(own: DraftDescription, name: String, other: DraftDescription): Match =
    val notes = Seq(
      Option.when(own.cap != other.cap)("different attention soft caps, so the two cannot share CUDA kernels"),
      Option.when(own.family == Architecture.Flint || other.family == Architecture.Flint)("use --exact on CUDA"),
      Option.when(other.experts)("a split target needs this mixture of experts on the CPU"),
      Option.when(own.experts || other.experts)("file size includes inactive experts"),
    ).flatten
    Match(name, other.bytes, notes)

  def text(result: Result): String =
    if result.matches.isEmpty then "No local draft model with a matching vocabulary was found."
    else
      val rows = result.matches.map(m => (Seq(m.name, ListCommand.size(m.bytes)) ++ m.notes).mkString("  "))
      val title = "Matching vocabularies for --draft, smallest file first. Fit and speed are untested."
      (Seq(title, DraftList.Memory) ++ rows).mkString("\n")

  val Memory = "A separate draft needs memory for its weights and a cache per slot. This can shorten the context."

  def asJson(result: Result): ujson.Value =
    ujson.Arr.from(result.matches.map { m =>
      ujson.Obj("name" -> m.name, "bytes" -> ujson.Num(m.bytes.toDouble), "notes" -> ujson.Arr.from(m.notes))
    })
