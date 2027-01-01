package scallama.model

import scallama.Sizes
import scallama.{dot, loop, runs}
import scallama.backend.{Backend, MemoryFault}
import scallama.gguf.{Dequant, GgmlType, GgufError, GgufFile, TensorInfo}
import java.nio.file.{AccessDeniedException, Files, NoSuchFileException, Path}
import java.util.Locale
import scala.util.Try

/** Per-layer Jacobian matrices `J_l` stored in a GGUF file (`tools/jacobian/convert.py`). Each matrix maps
  * the residual stream after block `l` into the basis of `targetLayer` via `h @ J_lᵀ` before the
  * model's final normalization and output projection.
  *
  * @param width   the length of a state
  * @param madeFor the model the matrices were computed on, as the file names it
  */
final class JacobianLens private (
    file: GgufFile,
    val targetLayer: Int,
    val width: Int,
    val madeFor: Option[String],
    val matrices: Map[Int, TensorInfo],
) extends AutoCloseable:
  def path: Path = file.path
  def close(): Unit = file.close()
  def matrix(layer: Int): Option[TensorInfo] = matrices.get(layer)

  private def mismatch(config: ModelConfig): Option[String] =
    for
      name <- config.names.headOption
      source <- madeFor
      if !config.names.exists(JacobianLens.matches(source, _))
    yield s"the lens file names '$source' (${targetLayer.toLong + 1} layers) and the loaded model is '$name' (${config.layers} layers)"

  /** Once per command, including server startup. A name alone cannot establish a mismatch. */
  private[scallama] def warning(config: ModelConfig): Option[String] =
    val doubt = if madeFor.isEmpty then Some("the lens file does not name the model it was made for") else mismatch(config)
    doubt.map(_ + ". If it was made for another model, its words mean nothing")

  /** Whether the matrices are for a model like `config` and lead on from the state after each of `layers`.
    * The state after the target layer needs no matrix.
    */
  def reads(config: ModelConfig, layers: Seq[Int]): Either[String, Unit] =
    for
      _ <- mismatch(config).filter(_ => targetLayer != config.layers - 1).toLeft(())
      _ <- covers(config, layers)
    yield ()

  /** The engine has checked the names, including the one it was asked for. At the pass itself
    * the transformer has only the file and checks the dimensions and layers again.
    */
  private[model] def covers(config: ModelConfig, layers: Seq[Int]): Either[String, Unit] =
    val last         = config.layers - 1
    // Looked for only once the target is a layer of the model: until then `layers` can be as long as the file claims.
    lazy val missing = layers.distinct.filterNot(layer => matrices.contains(layer) || layer == targetLayer)
    for
      _ <- Either.cond(width == config.dim, (), s"the lens file is for states of ${width} values, and those of this model have ${config.dim}")
      _ <- Either.cond(targetLayer <= last, (), s"the lens file ends at layer ${targetLayer}, which this model does not have (0 to $last)")
      _ <- Either.cond(missing.isEmpty, (),
             s"the lens file has no matrix for layer${if missing.size > 1 then "s" else ""} ${missing.mkString(", ")} (available: ${availableLayers})")
    yield ()

  /** Replaces the states of each layer that has a matrix by `h @ J_lᵀ`, which the lens then takes
    * for the final state. One matrix at a time is on the device, so a large lens needs little
    * room on a small card. The host multiplies where the device has no room for the matrix, and
    * where the device's memory is all planned (`onHost`): on a split model, and while experts are
    * away from the device.
    */
  private[model] def carry(backend: Backend, states: IndexedSeq[Array[Float]], taps: IndexedSeq[LensTap], onHost: Boolean): Unit =
    for layer <- taps.map(_.layer).runs; tensor <- matrix(layer.value) do
      val rows = layer.from until layer.until
      // F16 needs no entry in CUDA's cache of decoded weights, so its rows go in groups. Other formats go
      // one row at a time: CUDA then stays on kernels for single rows and keeps no copy of a matrix that is about to go.
      val most = if tensor.tpe == GgmlType.F16 then rows.length.min(Transformer.MaxLogitRows) else 1
      // A state has not been through the normalization that bounds the inputs of a model's own matrices.
      def load() = Some(backend.releasable((backend.uncapped(backend.weight(tensor)), backend.alloc(Sizes.elements(most, width)), backend.alloc(Sizes.elements(most, width)))))
      val loaded = if onHost then None else try load() catch case e if MemoryFault.allocationFailed(e) => None
      loaded match
        case Some(held) =>
          val (weight, from, to) = held.value
          try
            for group <- rows.grouped(most) do
              backend.write(from, group.toArray.flatMap(states(_)), group.length * width)
              backend.matmul(from, group.length)(weight -> to)
              for i <- group do backend.read(to, (i - group.start) * width, states(i))
          finally held.release()
        case None =>
          for group <- rows.grouped(Transformer.MaxLogitRows) do
            val carried = JacobianLens.multiplyHost(tensor, states, group, width)
            for i <- group do System.arraycopy(carried, (i - group.start) * width, states(i), 0, width)

  private def availableLayers: String =
    val layers = (matrices.keysIterator ++ Iterator(targetLayer)).toSeq.distinct.sorted
    if layers.size > 1 && layers.last - layers.head + 1 == layers.size then s"${layers.head}-${layers.last}"
    else layers.mkString(", ")

object JacobianLens:
  private val Base = """general\.base_model\.\d+\.(?:name|url|repo_url)""".r

  private[model] def names(file: GgufFile): Seq[String] =
    val base = file.get[String]("general.basename").map(_ + file.get[String]("general.size_label").getOrElse(""))
    val others = file.metadata.keysIterator.filter(Base.matches).flatMap(file.get[String](_))
    (file.get[String]("general.name").toSeq ++ base ++ others).filter(s => !s.isBlank).distinct

  private def matches(source: String, name: String): Boolean =
    def key(value: String) =
      val path = value.takeWhile(c => c != '?' && c != '#').stripSuffix("/")
      path.substring(path.lastIndexOf('/') + 1).stripSuffix(".gguf").filter(_.isLetterOrDigit).toLowerCase(Locale.ROOT)
    val model = key(source)
    model.nonEmpty && model == key(name)

  /** Matrix storage formats accepted in a Jacobian lens GGUF file. */
  val SupportedTypes: Set[GgmlType] = Set(GgmlType.F16, GgmlType.F32, GgmlType.BF16, GgmlType.Q8_0)

  private val MatrixName = """^jlens\.blk\.(\d+)\.weight$""".r

  /** Opens and checks a converted Jacobian lens GGUF file. */
  def open(path: Path): Either[String, JacobianLens] =
    if Files.isDirectory(path) then Left(s"$path is a folder, not a file")
    else
      reading(path)(GgufFile.open(path)).flatMap { file =>
        val lens = reading(path)(validate(file)).flatten
        if lens.isLeft then file.close()
        lens
      }

  /** What `read` gives, or why the file at `path` cannot be read. */
  private def reading[A](path: Path)(read: => A): Either[String, A] = Try(read).toEither.left.map {
    case _: NoSuchFileException   => s"no such file: $path"
    case _: AccessDeniedException => s"no permission to read $path"
    case GgufError(message)       => if message.contains(path.toString) then message else s"$path: $message"
    case error                    => Option(error.getMessage).filter(_.nonEmpty).getOrElse(error.getClass.getSimpleName)
  }

  private def validate(file: GgufFile): Either[String, JacobianLens] =
    for
      _ <- Either.cond(file.get[String]("general.architecture").contains("jlens"), (),
        s"${file.path} is not a Jacobian lens GGUF (expected general.architecture = jlens)")
      width <- file.get[Int]("jlens.embedding_length").filter(_ > 0)
        .toRight(s"${file.path}: missing positive jlens.embedding_length")
      target <- file.get[Int]("jlens.target_layer").filter(_ >= 0)
        .toRight(s"${file.path}: missing non-negative jlens.target_layer")
      matrices <- collectMatrices(file, width, target)
    yield new JacobianLens(file, target, width, file.get[String]("jlens.source_model").filter(s => !s.isBlank), matrices)

  private def collectMatrices(file: GgufFile, width: Int, target: Int): Either[String, Map[Int, TensorInfo]] =
    val entries = file.tensors.values.toVector
    if entries.isEmpty then Left(s"${file.path}: lens file contains no matrices")
    else
      entries.foldLeft[Either[String, Map[Int, TensorInfo]]](Right(Map.empty)) { (acc, tensor) =>
        acc.flatMap { found =>
          tensor.name match
            case MatrixName(digits) =>
              digits.toIntOption.toRight(s"${file.path}: invalid layer index in '${tensor.name}'").flatMap { layer =>
                if layer >= target then Left(s"${file.path}: '${tensor.name}' is at or above target layer $target")
                else if tensor.shape.length != 2 || tensor.rows != width || tensor.cols != width then
                  Left(s"${file.path}: '${tensor.name}' has shape ${tensor.shape.mkString("[", "x", "]")}, expected [$width" + s"x$width]")
                else if !SupportedTypes(tensor.tpe) then
                  Left(s"${file.path}: '${tensor.name}' uses unsupported type ${tensor.tpe}")
                else if found.contains(layer) then
                  Left(s"${file.path}: duplicate matrix for layer $layer")
                else Right(found.updated(layer, tensor))
              }
            case other =>
              Left(s"${file.path}: unexpected tensor '$other' in Jacobian lens file")
        }
      }

  /** Why a Jacobian lens does not read a model that the logit lens reads (`Lens.refusal`): its
    * matrices describe one residual stream that passes the blocks in order.
    */
  def refusal(config: ModelConfig): Option[String] =
    if config.streams.nonEmpty || config.nemo.isDefined || config.looping.isDefined then
      Some("its layers do not pass a single residual stream in order")
    else if config.perLayerInput.isDefined || config.attention.exists(_.borrowed.isDefined) then
      Some("its layers take inputs of their own besides the state of the layer before (per-layer embeddings, borrowed keys and values)")
    else None

  /** Host float32 fallback for `states(group) @ Jᵀ`, decoding one matrix row at a time. */
  private[model] def multiplyHost(tensor: TensorInfo, states: IndexedSeq[Array[Float]], group: IndexedSeq[Int], dim: Int): Array[Float] =
    val reader = Dequant.reader(tensor)
    val weightRow = new Array[Float](dim)
    val out = new Array[Float](Sizes.elements(group.length, dim))
    loop(dim) { o =>
      reader(o, weightRow, 0)
      loop(group.length) { r =>
        val state = states(group(r))
        out(r * dim + o) = dot(state, 0, weightRow, 0, dim).toFloat
      }
    }
    out
