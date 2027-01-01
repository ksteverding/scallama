package scallama.cuda

import java.lang.foreign.{Arena, ValueLayout}
import scala.util.Using
import scallama.{CardSuite, Fixtures}
import scallama.backend.{ExpertGating, ExpertRouting, Routing}

/** The sigmoid router shared by LFM2.5 and Inkling. Each row has candidates in two warps. */
class Lfm2MoeRoutingSuite extends CardSuite:
  // The first card of a run compiles every kernel.
  override val cardLimit = scala.concurrent.duration.Duration(3, "min")
  private val width = 64
  private val used = 3
  private val scale = 1.75f
  private val choice = Array.tabulate(width) {
    case 33 => 0.625f
    case 55 => -0.25f
    case i if i < 5 => 0f
    case _ => -1f
  }
  private def row(first: Seq[Float], a: Float, b: Float) =
    first.padTo(width, Float.NegativeInfinity).updated(33, a).updated(55, b)
  private val rows = Seq(
    row(Seq(2f, 1f, 1f, -2f, 0f), -1f, -2f),
    row(Seq(-1f, 0f, 2f, 0f, 3f), -4f, 4f),
    row(Seq(-1f, Float.PositiveInfinity, -2f, 0f, Float.NaN), -2f, 1f),
  )
  // First row: 33 displaces 2, which loses its tie with 1 at the cutoff.
  // Second row: 55 has the highest raw score, but takes only the third slot.
  private val winners = Seq(Seq(33, 0, 1), Seq(4, 2, 55), Seq(1, 33, 3))
  private val input = rows.flatten.toArray
  private def select(normalize: Boolean) =
    val policy = ExpertRouting(ExpertGating.Sigmoid, normalize, scale)
    Routing.select(input, rows.size, width, used, policy, Some(IArray.from(choice)))

  for normalize <- Seq(true, false) do
    test(s"selection corrections change winners and leave the sigmoid shares alone, normalize=$normalize"):
      val expected = rows.zip(winners).flatMap { (scores, ids) =>
        val shares = ids.map(i => 1.0 / (1.0 + math.exp(-scores(i).toDouble)))
        val total = if normalize then shares.sum else 1.0
        shares.map(p => (p / total * scale).toFloat)
      }
      val selected = select(normalize)
      assertEquals(selected.experts.toSeq, winners.flatten)
      assertEquals(selected.weights.toSeq, expected)

    for resident <- Seq(true, false) do
      test(s"CUDA chooses the same experts and shares as the processor, normalize=$normalize resident=$resident"):
        assume(Fixtures.hasCuda, "requires CUDA")
        val expected = select(normalize)
        Using.resource(CudaBackend()) { gpu =>
          val driver = gpu.setup.driver
          val slots = rows.size * used
          val scores = gpu.alloc(input.length)
          gpu.write(scores, input, input.length)
          val correction = gpu.alloc(width)
          gpu.write(correction, choice, width)
          val shares = gpu.alloc(slots)
          val ids = gpu.alloc(slots)
          val table = gpu.alloc(width * 2)
          val bases = gpu.alloc(slots * 2)
          val addresses = Array.tabulate(width)(i => table.ptr.address + i * 8L)
          if resident then driver.upload(table.ptr, addresses)
          gpu.setup.kernels.sigmoidRoute.launch(1, rows.size, width)(scores.ptr,
            if resident then table.ptr else DevPtr.Null, if resident then bases.ptr else DevPtr.Null,
            shares.ptr, ids.ptr, width, used, DevPtr.Null, if normalize then 1 else 0, scale, correction.ptr)
          val indices = new Array[Int](slots)
          val weights = new Array[Float](slots)
          driver.download(ids.ptr, indices)
          driver.download(shares.ptr, weights)
          assertEquals(indices.toSeq, expected.experts.toSeq)
          assertEquals(weights.toSeq, expected.weights.toSeq)
          if resident then
            val selected = Arena.ofAuto().allocate(ValueLayout.JAVA_LONG, slots)
            driver.download(bases.ptr, selected)
            assertEquals(selected.toArray(ValueLayout.JAVA_LONG).toSeq, winners.flatten.map(addresses))
        }
