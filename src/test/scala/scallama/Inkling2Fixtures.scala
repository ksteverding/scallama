package scallama

import java.nio.file.{Files, Path}

/** The reader of the llama.cpp dumps under `src/test/resources/inkling2/<prompt>`, for the
  * prompts the fixtures cover: the tokens of each prompt, the flat tensors the engine saw
  * between its layers, and the reference logits and greedy choices it produced. A tensor
  * file is a shape line (`ne0 ne1 ne2 ne3`, ne0 fastest) followed by its floats split by
  * whitespace, so a `[64 x nTokens]` tensor is token-major and a Qcur is `[token][head]`
  * by channel; both are read as the one flat array they are, and `split` cuts them apart.
  */
object Inkling2Fixtures:

  /** The tiny looped model the fixtures were dumped from; a missing file is a failure, not a
    * skip, for every suite that reads it.
    */
  def tiny: Path =
    val path = Path.of("src/test/resources/inkling2/tiny.gguf")
    require(Files.exists(path), s"the tiny looped fixture is not where the tests run: $path")
    path

  /** The tokens of each fixture prompt, in order. */
  def prompt(p: String): Array[Int] = p match
    case "p1" => Array(10, 20, 30, 40, 50)
    case "p2" => Array(7, 200, 31, 299, 5, 150, 64, 9)
    case "p3" => Array(100)
    case _    => throw new IllegalArgumentException(s"no inkling2 fixture prompt '$p'")

  /** The flat floats of `<name>.txt`, with the shape line dropped; the count is checked
    * against the shape so a truncated dump cannot pass unnoticed.
    */
  def tensor(p: String, name: String): Array[Float] =
    val dump    = lines(p, name + ".txt")
    val shape   = dump(0).split("\\s+").map(_.trim.toInt)
    val rest    = dump.drop(1).mkString(" ").split("\\s+").filter(_.nonEmpty)
    require(rest.length == shape.product, s"inkling2 tensor $p/$name holds a wrong number of floats")
    rest.map(_.trim.toFloat)

  /** The logits of each prompt position, one array of 300 floats per line of the reference
    * that starts with `logits`, in prompt order: the position field is dropped with the
    * tag.
    */
  def logits(p: String): Array[Array[Float]] =
    tagged(p, "logits").map(_.drop(1).map(_.toFloat))

  /** The greedy steps of the reference: the chosen token and its top logit, per line that
    * starts with `greedy` (`greedy <step> <tokenId> <topLogit>`), in the order the steps
    * were taken.
    */
  def greedy(p: String): Array[(Int, Float)] =
    tagged(p, "greedy").map(fields => (fields(1).toInt, fields(2).toFloat))

  /** A flat tensor cut into consecutive runs of `width` floats: the per-token slices of a
    * token-major activation, or the per-row slices of a ggml matrix.
    */
  def split(flat: Array[Float], width: Int): IndexedSeq[Array[Float]] =
    Vector.tabulate(flat.length / width)(t => java.util.Arrays.copyOfRange(flat, t * width, (t + 1) * width))

  /** The whitespace-split fields after the tag of each line of the reference that starts
    * with `tag`, in file order.
    */
  private def tagged(p: String, tag: String): Array[Array[String]] =
    lines(p, "reference.txt").filter(_.startsWith(tag + " ")).map(_.split("\\s+").drop(1))

  /** The non-empty lines of a fixture file, from the classpath when it is on one,
    * otherwise from the relative resources directory the other suites open.
    */
  private def lines(p: String, file: String): Array[String] =
    val bytes = Option(getClass.getResourceAsStream(s"/inkling2/$p/$file")).map { stream =>
      val read = stream.readAllBytes()
      stream.close()
      read
    }
    val text = bytes.map(new String(_, java.nio.charset.StandardCharsets.UTF_8))
      .getOrElse(Files.readString(Path.of("src/test/resources/inkling2", p, file)))
    text.split("\\n").map(_.trim).filter(_.nonEmpty)
