package scallama.backend

import scala.io.Source
import scala.util.Using

/** The formulas of Mistral 5 Flash as its publisher computes them, in double precision
  * (`tools/reference/nemo_flash.py`).
  */
object FlashMath:
  private val json = Using.resource(Source.fromResource("nemochonk/flash_math.json", getClass.getClassLoader))(s => ujson.read(s.mkString))

  def floats(v: ujson.Value): Array[Float] = v.arr.iterator.map(_.num.toFloat).toArray

  /** One run of the recurrence, with the lower bound of the log decay and without. */
  val decay: ujson.Value = json("decay")

  /** Router scores, the bias to choose by, and what each rule makes of them. */
  final case class Routed(name: String, rows: Int, count: Int, used: Int, scale: Float, scores: Array[Float], bias: IArray[Float],
      expected: Map[RouterBiasSpace, Routes]):
    def policy(space: RouterBiasSpace): ExpertRouting = ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = scale, biasSpace = space)
    def selected(space: RouterBiasSpace): Routes =
      Routing.select(scores, rows, count, used, policy(space), Some(bias), NemoOps.leastSum(space))

  val routing: Vector[Routed] = json("routing").arr.toVector.map { entry =>
    def number(key: String) = entry(key).num.toInt
    Routed(entry("name").str, number("rows"), number("count"), number("used"), entry("scale").num.toFloat, floats(entry("logits")),
      IArray.unsafeFromArray(floats(entry("bias"))), RouterBiasSpace.values.map { space =>
        space -> Routes(entry(space.id)("experts").arr.iterator.map(_.num.toInt).toArray, floats(entry(space.id)("weights")))
      }.toMap)
  }
