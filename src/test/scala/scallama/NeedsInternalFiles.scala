package scallama

import java.nio.file.{Files, Path}

/** A private-tree check can be skipped when its input is absent from the source archive. */
trait NeedsInternalFiles extends munit.FunSuite:
  protected def requireInternalFiles(paths: String*): Unit =
    val missing = paths.filterNot(file => Files.isRegularFile(Path.of(file)))
    assume(missing.isEmpty, s"requires internal files: ${missing.mkString(", ")}")
