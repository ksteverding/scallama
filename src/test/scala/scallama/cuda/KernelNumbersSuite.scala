package scallama.cuda

import scallama.backend.KvPages
import scala.io.Source

/** A kernel and the Scala code that launches it have some numbers in common, such as the rows
  * of a block. Scala cannot read them from the kernel, so both files state them, and this
  * suite compares the two.
  */
class KernelNumbersSuite extends munit.FunSuite:
  private def stated(file: String, name: String): Option[Int] =
    val lines = scala.util.Using.resource(Source.fromInputStream(getClass.getResourceAsStream(s"/kernels/$file")))(_.getLines().toVector)
    val form  = s"\\s*(?:#define $name|constexpr \\w+ $name =)\\s+(\\d+)\\b.*".r
    lines.collectFirst { case form(number) => number.toInt }

  Seq(
    ("common.cu", "WARP", Kernels.Warp),
    ("kernels.cu", "ROWS", Kernels.RowsPerBlock),
    ("kernels.cu", "NMAX", Kernels.MaxRowsPerPass),
    ("kernels.cu", "ROUTE_MAX", ExpertFfn.MostExperts),
    ("kernels.cu", "ROUTE_USED", ExpertFfn.MostUsed),
    ("kernels.cu", "EXPERT_SLOTS", ExpertFfn.MostSlots),
    ("kernels.cu", "REACH_MAX", Kernels.MaxReach),
    ("kernels.cu", "TOP_CHUNK", TopRows.TopChunk),
    ("kernels.cu", "TOP_CHUNKS", TopRows.TopChunks),
    ("spectrogram.cuh", "FRAME_MAX", Kernels.MaxFrame),
    ("tensor.cu", "TILE_ROWS", Kernels.TileRows),
    ("tensor.cu", "WS", Kernels.tileWords(1)),
    ("recurrent.cu", "LANES", Kernels.DeltaLanes),
    ("recurrent.cu", "DELTA_CHUNK", Recurrent.DeltaChunk),
    ("attention.cu", "CHUNK", Attention.FusedChunk),
    ("attention_once.cuh", "ONCE_WARPS", Kernels.OnceWarps),
    ("loop_attend.cu", "LOOP_ROW_WARPS", LoopAttention.RowWarps),
    ("loop_attend.cu", "LOOP_MOST_SLICES", LoopAttention.MostSlices),
    ("loop_attend.cu", "LOOP_CHUNK", LoopAttention.Chunk),
    ("loop_attend.cu", "LOOP_MAX_RUNS", LoopAttention.MaxRuns),
    ("chosen.cu", "CHOOSE_BINS", CudaStreams.ChoiceSteps),
    ("kv_q8_paged.cu", "Q8_POSITION_CHUNK", Q8Geometry.Q8PositionChunk),
    ("paged_rows.cuh", "KV_PAGE_ROWS", KvPages.BlockSize),
  ).foreach { (file, name, inScala) =>
    test(s"$name of $file is the number Scala uses"):
      assertEquals(stated(file, name), Some(inScala))
  }
