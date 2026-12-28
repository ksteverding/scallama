package scallama.pull

import java.nio.file.{Files, Path}
import scallama.Messages
import scala.util.Try

/** Where a fetched model is written.
  *
  * @param store      the store it is written to
  * @param passedOver the stores before it that exist and that this user may not write
  * @param others     the other stores the engine reads, in which a file may already be
  */
final case class StoreChoice(store: Path, passedOver: Seq[Path], others: Seq[Path])

/** A store that could not be written, with the reason. The reason is the error that creating it
  * failed with, or that this user may not create or write it.
  */
final case class UnusableStore(path: Path, why: String)

object StoreChoice:
  /** The first store in `roots`, in the order the engine reads them, that can be written.
    * That is one that exists and takes files, or one of `own` that does not exist and can be
    * created (it is created). An Ollama service's store is usually another user's, so it is
    * passed over.
    */
  def of(roots: Seq[Path], own: Seq[Path]): Either[PullFailure, StoreChoice] =
    val stores   = roots.distinct
    val attempts = stores.to(LazyList).map(store => (store, unusable(store, own)))
    attempts.find(_._2.isEmpty) match
      case Some((store, _)) =>
        Right(StoreChoice(store, stores.takeWhile(_ != store).filter(Files.isDirectory(_)), stores.filter(_ != store)))
      case None =>
        Left(PullFailure.NoStore(stores, attempts.collect { case (store, Some(why)) => UnusableStore(store, why) }.toSeq))

  /** Why a store cannot be written, if it cannot. Either this user may not create the store, it
    * is not writable, or creating it failed (a full filesystem, a file in its place).
    */
  private def unusable(root: Path, own: Seq[Path]): Option[String] =
    if Files.isDirectory(root) then Option.unless(writable(root))("it is not writable by this user")
    else if own.contains(root) then Try(Files.createDirectories(root)).failed.toOption.map(error => Messages.text(error))
    else Some("it is not there, and it is not this user's to make")

  /** Whether files can be put into a store: into the store itself and into its two folders. */
  private def writable(root: Path): Boolean =
    Seq(root, root.resolve("blobs"), root.resolve("manifests")).filter(Files.exists(_)).forall(Files.isWritable(_))
