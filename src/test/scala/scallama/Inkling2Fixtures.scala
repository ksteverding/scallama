package scallama

import scallama.gguf.GgufFile
import scallama.model.inkling2.{Inkling2Config, Inkling2Loop, Inkling2Ops, Inkling2Weights}
import scallama.sampling.SamplingParams
import java.lang.foreign.ValueLayout
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.file.{Files, Path}
import scala.util.Using

/** The reader of the llama.cpp dumps under `src/test/resources/inkling2/<prompt>`, for the
  * prompts the fixtures cover: the tokens of each prompt, the flat tensors the engine saw
  * between its layers, and the reference logits and greedy choices it produced. A tensor
  * file is a shape line (`ne0 ne1 ne2 ne3`, ne0 fastest) followed by its floats split by
  * whitespace, so a `[64 x nTokens]` tensor is token-major and a Qcur is `[token][head]`
  * by channel; both are read as the one flat array they are, and `split` cuts them apart.
  */
object Inkling2Fixtures extends munit.Assertions:

  /** The tiny looped model the fixtures were dumped from; a missing file is a failure, not a
    * skip, for every suite that reads it.
    */
  def tiny: Path =
    val path = Path.of("src/test/resources/inkling2/tiny.gguf")
    require(Files.exists(path), s"the tiny looped fixture is not where the tests run: $path")
    path

  /** A copy of the tiny model whose experts are chosen by the bias alone: an expert's bias is
    * two more than the next one's, in another order in every layer, where its scores lie
    * between 0 and 1. The tiny model's own bias is random and small, so that about one choice
    * in a hundred is made by less than a thousandth, and a pass in half precision makes some
    * of those the other way: against this copy it can be held to the reference row by row.
    */
  lazy val decided: Path =
    val bytes = Files.readAllBytes(tiny)
    Using.resource(GgufFile.open(tiny)) { file =>
      val c = Inkling2Config.fromGguf(file).fold(msg => fail(msg), identity)
      loop(c.nLayer) { l =>
        val was = file.tensor(s"blk.$l.exp_probs_b.bias").data.toArray(ValueLayout.JAVA_BYTE)
        val at  = bytes.indexOfSlice(was)
        require(was.length == 4 * c.nExpert && at >= 0 && bytes.indexOfSlice(was, at + 1) < 0, s"the bias of layer $l is not found once in the file")
        val now = ByteBuffer.wrap(bytes, at, was.length).order(ByteOrder.LITTLE_ENDIAN)
        loop(c.nExpert)(e => now.putFloat(2f * ((e + l) % c.nExpert)): Unit)
      }
    }
    val copy = Files.createTempFile("inkling2-decided", ".gguf")
    copy.toFile.deleteOnExit()
    Files.write(copy, bytes)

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

  /** The config and the weights of the tiny fixture, read once for one test. */
  def withTiny[A](body: (Inkling2Config, Inkling2Weights) => A): A =
    Using.resource(GgufFile.open(tiny)) { file =>
      val config  = Inkling2Config.fromGguf(file).fold(msg => fail(msg), identity)
      val weights = Inkling2Weights.load(file, config).fold(msg => fail(msg), identity)
      body(config, weights)
    }

  /** The per-token input of layer 0 for a prompt: the embedding row of each token,
    * normalized and scaled by the embedding norm, channel by channel.
    */
  def embeddings(c: Inkling2Config, w: Inkling2Weights, prompt: String): IndexedSeq[Array[Float]] =
    val tokens = Inkling2Fixtures.prompt(prompt)
    tokens.indices.map { t =>
      val id   = tokens(t)
      val row  = java.util.Arrays.copyOfRange(w.tokEmbd, id * c.nEmbd, id * c.nEmbd + c.nEmbd)
      val norm = Inkling2Ops.rmsNorm(row, None, c.rmsEps)
      Array.tabulate(c.nEmbd)(i => norm(i) * w.tokNorm(i))
    }

  /** The tokens the engine on `device` goes on with after `text`, the likeliest each time, `steps` of them. */
  def continued(device: Device, text: String, steps: Int): Seq[Int] =
    Using.resource(Engine.load(tiny.toString, EngineOptions(device = device))) { engine =>
      val seen    = Vector.newBuilder[Int]
      val request = CompletionRequest(Prompt.Raw(text), SamplingParams(temperature = 0f), maxTokens = steps, pastEnd = true, logProbs = Some(0))
      val result  = engine.complete(request)(onTokens = _.foreach(seen += _.token))
      assert(result.isRight, s"the engine on ${device.id} says $result")
      seen.result()
    }

  /** The same by the reference pass, from the tokens the engine's tokenizer makes of `text`. */
  def continuedByReference(device: Device, text: String, steps: Int): Seq[Int] =
    val prompt = Using.resource(Engine.load(tiny.toString, EngineOptions(device = device)))(engine => engine.tokenizer.bos.toArray ++ engine.tokenizer.encode(text))
    withTiny((_, w) => Inkling2Loop.greedy(w, prompt.toIndexedSeq, steps).map(_.token))

  /** The largest distance between the vectors of `actual` and `expected`, checked to be of
    * the same shape first.
    */
  def worstDistance(stage: String, actual: Seq[Array[Float]], expected: Seq[Array[Float]]): Double =
    assertEquals(actual.length, expected.length, s"$stage: a different number of tokens")
    actual.zip(expected).map { (a, b) =>
      assertEquals(a.length, b.length, s"$stage: a different number of floats")
      a.zip(b).map((u, v) => Math.abs(u.toDouble - v)).max
    }.max

  /** That `actual` and `expected` hold the same vectors, within the absolute `tol`
    * everywhere; the worst distance of the comparison is printed so a mismatch says where
    * to look.
    */
  def assertClose(stage: String, actual: Seq[Array[Float]], expected: Seq[Array[Float]],
      tol: Double): Unit =
    val worst = worstDistance(stage, actual, expected)
    println(s"$stage: max abs diff $worst")
    assert(worst <= tol, s"$stage differs from the dump by $worst (over ${expected.length} tokens)")
