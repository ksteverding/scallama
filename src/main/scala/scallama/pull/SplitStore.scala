package scallama.pull

import scallama.gguf.{GgufError, GgufFile, SplitParts}
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{FileAlreadyExistsException, Files, Path}

/** Numbered names for the GGUF reader, outside the folders that Ollama uses.
  * The prefix covers every layer. Even when part one stays the same, a new part two
  * gets a different name and a reader of the previous manifest keeps its own files.
  */
private[scallama] object SplitStore:
  def parts(root: Path, text: String, count: Int): Seq[Path] =
    val prefix = scallama.digest(text.getBytes(UTF_8))
    val blobs  = root.resolve("blobs")
    (1 to count).map(i => blobs.resolve(prefix + SplitParts.ending(i, count)))

  /** Check the first header before asking for the remaining files. */
  def first(file: Path, count: Int): Unit =
    val header = GgufFile.partSummary(file)
    if !header.number("split.count").contains(count.toLong) || !header.number("split.no").contains(0L) then
      throw GgufError(s"the first file must have split.no 0 and split.count $count")

    if !header.number("split.tensors.count").exists(_ >= header.tensors.size.toLong) then
      throw GgufError("the first file has no valid split.tensors.count")

  def assemble(root: Path, manifest: Manifest): Unit =
    val weights = manifest.weights
    val files = parts(root, manifest.text, weights.size)
    files.zip(weights).foreach { (path, layer) =>
      val blob = path.resolveSibling(layer.digest.file)
      try Files.createSymbolicLink(path, blob.getFileName): Unit
      catch
        // Two pulls of the same revision can reach this link together.
        case e: FileAlreadyExistsException => if !Files.isSameFile(path, blob) then throw e
    }
    // A header alone can list a tensor whose data is missing.
    val projectors = manifest.layers.filter(_.kind == Manifest.Projector).map(layer => root.resolve("blobs").resolve(layer.digest.file))
    for file <- files.head +: projectors do GgufFile.open(file).close()
