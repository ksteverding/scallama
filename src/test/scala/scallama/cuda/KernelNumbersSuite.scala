package scallama.cuda

import scallama.backend.{ExpertGating, ExpertRouting, KvCacheType, KvOut, KvPages, Routing}
import scallama.gguf.GgmlType
import scala.io.Source

/** A kernel and the Scala code that launches it have some numbers in common, such as the rows
  * of a block. Scala cannot read them from the kernel, so both files state them, and this
  * suite compares the two.
  */
class KernelNumbersSuite extends munit.FunSuite:
  // Read the files separately so declarations in included headers cannot mask a missing entry.
  private def source(file: String): String =
    val text = scala.util.Using.resource(Source.fromResource(s"kernels/$file", getClass.getClassLoader))(_.mkString)
    text.replaceAll("""(?s)/\*.*?\*/|//[^\n]*""", " ")

  private def numbers(file: String, pattern: String): Seq[Int] =
    pattern.r.findAllMatchIn(source(file)).map(_.group(1).toInt).toList

  private def number(file: String, pattern: String): Int =
    numbers(file, pattern) match
      case Seq(n) => n
      case found => fail(s"$file expected one match for $pattern, found $found")

  private def stated(file: String, name: String): Int =
    number(file, raw"""(?m)^\h*(?:#\h*define\h+$name\h+|constexpr\h+\w+\h+$name\h*=\h*)(\d+)\h*;?\h*$$""")

  Seq(
    ("common.cu", "WARP", Kernels.Warp),
    ("kernels.cu", "ROWS", Kernels.RowsPerBlock),
    ("kernels.cu", "side", Cublas.FallbackSide),
    ("kernels.cu", "NMAX", Kernels.MaxRowsPerPass),
    ("expert_route.cuh", "ROUTE_MAX", ExpertRouting.MostExperts),
    ("expert_route.cuh", "ROUTE_USED", ExpertRouting.MostUsed),
    ("kernels.cu", "EXPERT_SLOTS", ExpertFfn.MostSlots),
    ("kernels.cu", "REACH_MAX", Kernels.MaxReach),
    ("kernels.cu", "TOP_CHUNK", TopRows.TopChunk),
    ("kernels.cu", "TOP_CHUNKS", TopRows.TopChunks),
    ("spectrogram.cuh", "FRAME_MAX", Kernels.MaxFrame),
    ("tensor.cu", "TILE_ROWS", Kernels.TileRows),
    ("recurrent.cu", "LANES", Kernels.DeltaLanes),
    ("recurrent.cu", "DELTA_CHUNK", Recurrent.DeltaChunk),
    ("attention.cu", "CHUNK", Attention.FusedChunk),
    ("attention_once.cuh", "ONCE_WARPS", Kernels.OnceWarps),
    ("loop.cu", "MIX_STATES", CudaLoop.MixStates),
    ("loop_attend.cu", "LOOP_ROW_WARPS", LoopAttention.RowWarps),
    ("loop_attend.cu", "LOOP_MOST_SLICES", LoopAttention.MostSlices),
    ("loop_attend.cu", "LOOP_CHUNK", LoopAttention.Chunk),
    ("loop_attend.cu", "LOOP_MAX_RUNS", LoopAttention.MaxRuns),
    ("chosen.cu", "SCORE_ROWS", CudaStreams.TileRows),
    ("chosen.cu", "CHOSEN_TILE", CudaStreams.ChosenTile),
    ("chosen.cu", "UNION_ROWS", CudaStreams.UnionRows),
    ("kv_pool.cu", "EIGHTHS", KvOut.Eighths),
    ("chosen.cu", "CHOOSE_BINS", CudaStreams.ChoiceSteps),
    ("kv_q8_paged.cu", "Q8_POSITION_CHUNK", Q8Geometry.Q8PositionChunk),
    ("paged_rows.cuh", "KV_PAGE_ROWS", KvPages.BlockSize),
  ).foreach { (file, name, inScala) =>
    test(s"$name of $file is the number Scala uses"):
      assertEquals(stated(file, name), inScala, s"$file $name (expected from Scala)")
  }

  test("verification fits one row-wise launch"):
    assertEquals(scallama.model.CheckStates.Rows, Kernels.MaxRowsPerPass)

  private def entries(file: String, name: String, expected: Seq[Int]): Unit =
    test(s"$file $name entry points agree with Scala"):
      assertEquals(numbers(file, raw"""\b$name\s*\(\s*(\d+)\s*\)""").sorted, expected.sorted, s"$file $name")

  entries("attention_entrypoints.cuh", "ATTEND_BATCH", Kernels.BatchHeadWidths)
  entries("attention_entrypoints.cuh", "ATTEND_WIDE", Kernels.WideHeadWidths)
  entries("attention_entrypoints.cuh", "ATTEND_BATCH_WIDE", Seq(WideBatch.HeadDim))
  entries("attention_entrypoints.cuh", "ENCODER", CudaEncoderOps.TiledWidths.toSeq)
  entries("kv_q8.cu", "ATTEND_KV_Q8", Q8Geometry.Q8HeadDims.toSeq)
  entries("kv_q8_paged.cu", "ATTEND_PAGED_KV_Q8", Q8Geometry.Q8HeadDims.toSeq)
  entries("recurrent.cu", "DELTA_RULE", Kernels.DeltaLaneValues)
  entries("loop.cu", "LOOP_CTRL_KERNELS", CudaLoop.ctrlRows.toSeq)
  entries("loop.cu", "LOOP_ROUTER_KERNEL", CudaLoop.ctrlRows.toSeq)
  entries("kernels.cu", "F16_ROWS_ENTRY", 2 to Kernels.MaxRowsPerPass)
  entries("bf16_rows.cuh", "BF16_ROWS_ENTRY", 2 to Kernels.MaxRowsPerPass)
  for name <- Seq("WIDE_KERNELS", "WIDE_UNEVEN", "WIDE_CODEBOOK") do
    entries("kernels.cu", name, 1 to Kernels.MaxRowsPerPass)

  test("attention rows per warp and Q8 key width"):
    val narrow = Kernels.Fused((), (), wide = false).tile
    val wide = Kernels.Fused((), (), wide = true).tile
    val rows = numbers("attention.cu", """rows\s*=\s*alone\s*\?\s*1\s*:\s*tq\s*\*\s*(\d+)""")
    assertEquals(rows, Seq(narrow, wide, WideBatch.TileRows), "attention.cu batch, wide and batch_wide")
    assertEquals(number("attention_q8.cu", """rows\s*=\s*tq\s*\*\s*(\d+)"""), WideBatch.TileRows)
    assertEquals(number("attention_q8.cu", """void\s+attend_q8k_d(\d+)\("""), WideBatch.HeadDim)
    assertEquals(numbers("attention_q8.cu", """\bD\s*=\s*(\d+),"""), List.fill(2)(WideBatch.HeadDim))
    val strides = numbers("attention_q8.cu", """(?:rowBytes|headOff)\s*=\s*\(size_t\)kvHeads?\s*\*\s*(\d+)""")
    assertEquals(strides.map(_.toLong), List.fill(2)(KvCacheType.q8RowBytes(WideBatch.HeadDim)), "Q8 key strides")

  test("kv_q8_heads.cu accepts the key widths and takes the same number of positions per slice"):
    val file = "kv_q8_heads.cu"
    val allowed = """static_assert\((D\s*==[^,]+),""".r.findFirstMatchIn(source(file)).getOrElse(fail(s"$file missing D assertion"))
    def widths(text: String) = """D\s*==\s*(\d+)""".r.findAllMatchIn(text).map(_.group(1).toInt).toList
    assertEquals(widths(allowed.group(1)).sorted, Q8Geometry.Q8KeyHeadWidths.toList.sorted, s"$file Q8_WIDTH")
    val threads = number(file, """THREADS\s*=\s*(\d+),""")
    assertEquals(threads, Q8Geometry.ReadThreads, s"$file THREADS")
    val bounds = numbers(file, """__launch_bounds__\((\d+)""")
    assert(bounds.nonEmpty && bounds.forall(_ >= threads), clues(file, bounds, threads))
    val maxHeads = number(file, """NQ\s*<=\s*(\d+)""")
    assert((1 to maxHeads * 2).forall(n => Q8Geometry.q8BlockHeads(n) <= maxHeads), clues(file, maxHeads))
    val triple = source(file).linesIterator.find(_.contains("bool TRIPLE")).map(widths).getOrElse(fail(s"$file missing TRIPLE"))
    val small = number(file, """C\s*=\s*TRIPLE\s*\?\s*(\d+)\s*:\s*THREADS\s*/\s*PARTS""")
    val part = number(file, """PARTS\s*=\s*TRIPLE\s*\?\s*\d+\s*:\s*D\s*/\s*(\d+)""")
    for d <- Q8Geometry.Q8KeyHeadWidths do
      assertEquals(if triple.contains(d) then small else threads / (d / part), Q8Geometry.q8KeyHeadChunk(d), s"$file C for D=$d")

  test("Q8 reader warps and fused preparation buffers"):
    assertEquals(number("kv_q8_online.cuh", """warps\s*=\s*(\d+),""") * Kernels.Warp, Q8Geometry.ReadThreads)
    val width = KvCacheType.MaxPreparedWidth
    for (file, count) <- Seq("kv_q8.cu" -> 3, "prepare_paged.cuh" -> 2) do
      assertEquals(numbers(file, """__shared__\s+float\s+prepared\[(\d+)\]"""), List.fill(count)(width), s"$file prepared")
      val partial = numbers(file, """__shared__\s+float\s+partial\[(\d+)\]""")
      assertEquals(partial.size, count, s"$file partial arrays")
      assert(partial.forall(_ * Kernels.Warp >= CudaRotation.headThreads(width)), clues(file, width, partial))

  test("chosen.cu covers a score tile and compiles the union kernels for the advertised limits"):
    val file = "chosen.cu"
    assertEquals(number(file, """qs\[SCORE_ROWS\s*\*\s*(\d+)\s*\*\s*V\]"""), CudaStreams.ScoreHeads)
    assertEquals(number(file, """STEPS\s*=\s*CHOSEN_INDEX\s*/\s*(\d+)"""), CudaStreams.ScoreStep)
    assertEquals(stated(file, "SCORE_KEYS") * stated(file, "SCORE_TILES"), CudaStreams.TileBlocks, "score blocks per tile")
    assertEquals(numbers(file, """e\s*<\s*SCORE_\w+[^;]+;\s*e\s*\+=\s*(\d+)"""), List.fill(2)(CudaStreams.ScoreThreads), "score copy strides")
    assertEquals(number(file, """CHOSEN_MOST\s*<=\s*(\d+)"""), CudaStreams.UnionMost)
    assertEquals(number(file, """CHOSEN_GROUP\s*<=\s*(\d+)\s*&&\s*CHOSEN_WIDTH\s*>="""), CudaStreams.UnionMaxGroup)
    assertEquals(number(file, """CHOSEN_WIDTH\s*>=\s*(\d+)"""), CudaStreams.UnionMinWidth)
    assertEquals(number(file, """(\d+)\s*%\s*CHOSEN_WIDTH"""), CudaStreams.UnionRows * Kernels.Warp)

  test("streams.cu mix_up_q4_k reads one down product per thread and one stream per eight lanes"):
    val file = "streams.cu"
    assertEquals(number(file, """raw\s*\+=\s*blockIdx\.y\s*\*\s*(\d+)"""), CudaStreams.MixRank)
    assertEquals(number(file, """RowCode\s+s_lq\[(\d+)\]"""), CudaStreams.MixRank)
    assertEquals(number(file, """blockIdx\.x\s*\*\s*(\d+)\s*\+\s*warp"""), CudaStreams.MixWarps)
    assertEquals(number(file, """t\s*<\s*(\d+);\s*t\+\+"""), CudaStreams.MixStreams)

  test("encoder.cu and table.cu have space for the reductions launched by Scala"):
    assertEquals(Integer.bitCount(CudaEncoderOps.PoolThreads), 1, "pooling halves the reduction stride")
    for name <- Seq("partial", "squares") do
      val capacity = number("encoder.cu", raw"""double\s+$name\[(\d+)\]""")
      assert(CudaEncoderOps.PoolThreads <= capacity, clues(name, capacity, CudaEncoderOps.PoolThreads))
    val sums = number("table.cu", """double\s+sums\[(\d+)\]""")
    assertEquals(number("table.cu", """i\s*<\s*here\s*\*\s*dim;\s*i\s*\+=\s*(\d+)"""), Kernels.Warp)
    val rows = number("table.cu", """float\s+scales\[(\d+)\]""")
    val lanes = number("table.cu", """r\s*=\s*threadIdx\.x\s*/\s*(\d+)""")
    assert(TableRows.WarpRows <= rows && TableRows.WarpRows * lanes <= sums.min(Kernels.Warp), clues(rows, lanes, sums, TableRows.WarpRows))

  test("loop.cu has room for the mixed states, queries, normalized rows and head vectors"):
    val file = "loop.cu"
    val outputs = """void\s+loop_mix\(([^)]*)\)""".r.findFirstMatchIn(source(file)).getOrElse(fail("missing loop_mix"))
    assertEquals("""\bout\d+\b""".r.findAllIn(outputs.group(1)).size, CudaLoop.MixQueries, "loop_mix output arguments")
    val partials = numbers(file, """partial\[2\s*\*\s*MIX_STATES\]\[(\d+)\]""")
    assert(partials.nonEmpty && partials.forall(_ * Kernels.Warp >= CudaLoop.MixThreads), clues(partials, CudaLoop.MixThreads))
    assertEquals(stated(file, "MIX_REG_CHUNKS") * 4 * CudaLoop.MixThreads, CudaLoop.MaxRegNormDim, "MIX_REG_CHUNKS float4s per thread")
    assertEquals(numbers(file, """float\s+vals\[(\d+)\]""").map(_ * Kernels.Warp), List.fill(2)(CudaLoop.MaxHeadDim), "loop_prepare_qkv vals")

  test("loop_attend.cu uses whole lanes per head and the same number of rows per tile"):
    val file = LoopAttention.File
    val lanes = """LANES\s*=\s*D\s*>=\s*(\d+)\s*\?\s*(\d+)\s*:\s*D\s*>=\s*(\d+)\s*\?\s*(\d+)\s*:\s*(\d+)""".r
    val rule = lanes.findFirstMatchIn(source(file)).getOrElse(fail(s"$file missing LANES"))
    for d <- 1 to Kernels.MaxBlockThreads do
      val expected = if d >= rule.group(1).toInt then 2 else if d >= rule.group(3).toInt then 4 else 5
      assertEquals(LoopAttention.Heads(d, 1, 1).lanes, rule.group(expected).toInt, s"$file LANES for D=$d")
    assertEquals(number(file, """rows\s*=\s*tiles\s*\*\s*(\d+)"""), LoopAttention.TileOf)

  test("expert tables preserve both bias orders and pack odd slot counts without padding"):
    import GroupedSlots.Group
    val a = 0x12345678abcdef00L
    val b = 0x76543210abcdef00L
    val ids = Array(1, 0, 1)
    val layout = GroupedSlots(ids, ids.indices.toArray, 1)
    val groups = Seq(Group(DevPtr(a), 0, 1), Group(DevPtr(b), 1, 2))
    val expected = List(a, 1L << 32, b, (2L << 32) | 1L)
    assertEquals(layout.descriptors(groups, false).toList, expected)
    assertEquals(layout.descriptors(groups, true).toList, expected ++ List(a, b, b, b, a, b))
    val packed = ExpertRouter.packed(ids, Array(0.5f, 0.25f, 1f), e => DevPtr(if e == 0 then a else b))
    assertEquals(packed.toList, List(b, a, b, 0x3e8000003f000000L, 0x13f800000L, 1L << 32))
    val shares = ExpertRouter.weightsAt(DevPtr(0), ids.length)
    assertEquals(shares.address, 24L)
    assertEquals(ExpertRouter.idsAt(shares, ids.length).address, 36L)

  test("expert, loop and recurrent table strides"):
    // These layouts have no padding. A pointer or size_t occupies one word, two ints share a word.
    def fields(file: String, name: String) =
      val body = raw"""struct\s+$name\s*\{([^}]+)\}""".r.findFirstMatchIn(source(file)).getOrElse(fail(s"$file missing $name"))
      body.group(1).split(';').map(_.trim).filter(_.nonEmpty).toList
    def bytes(file: String, name: String) = fields(file, name).map {
      case field if field.startsWith("int ") => 4L
      case field if field.contains("*") || field.startsWith("size_t ") => 8L
      case other => fail(s"unknown $name field $other")
    }.sum
    assertEquals(fields("expert_group.cuh", "ExpertGroup"), List("const u8* base", "int first", "int count"))
    assertEquals(bytes("expert_group.cuh", "ExpertGroup"), GroupedSlots.Group.Bytes)
    import GroupedSlots.Group
    assertEquals(List(Group.Base, Group.First, Group.Count), List(0, 8, 12))
    assertEquals(bytes("loop.cu", "LoopRun"), CudaLoop.RunBytes, "LoopRun bytes")
    assertEquals(bytes("loop_attend.cu", "LoopAttendRun"), LoopAttention.RunBytes, "LoopAttendRun bytes")
    val decay = fields("recurrent.cu", "DeltaChunkDecay")
    val floats = decay.map {
      case s"float $name[DELTA_CHUNK]" if name.nonEmpty => Recurrent.DeltaChunk
      case s"float $name" if name.matches("\\w+") => 1
      case s"int $name" if name.matches("\\w+") => 1
      case other => fail(s"unknown DeltaChunkDecay field $other")
    }.sum
    assertEquals(4L * floats, Recurrent.ChunkDecayBytes, "DeltaChunkDecay bytes")
    assertEquals(stated("recurrent.cu", "D"), Recurrent.ChunkHeadDim, "delta_scan_tc head width")

  test("loop.cu STATE_EPS and streams.cu gate floors agree with the processor on small inputs"):
    import scallama.backend.{CpuBackend, MemorySize, NgramWeights, Span, StreamSize, Within}
    scala.util.Using.resource(CpuBackend()) { cpu =>
      def scalar(x: Float) = CpuBackend.Matrix(Array(x), 1, 1)
      val epsilon = """#define\s+STATE_EPS\s+([\deE.+-]+)f""".r.findFirstMatchIn(source("loop.cu"))
        .getOrElse(fail("missing STATE_EPS")).group(1).toDouble
      val x = 0.001f
      val state = Within(Array(x), 1, 0)
      val out = cpu.alloc(1)
      cpu.loopOps.get.mix(state, 0, state, 1, 1, scalar(0f), Seq(out))
      assertEquals((x / Math.sqrt(x.toDouble * x + epsilon)).toFloat, out.head, clues(epsilon))

      // A tiny positive key selects the floor. Zero taps leave only the gated value.
      val floors = """fmaxf?\(fabsf?\(s\),\s*([\deE.+-]+)f?\)""".r.findAllMatchIn(source("streams.cu")).map(_.group(1).toDouble).toList
      assertEquals(floors.size, 2, "ngram_gate float and double paths")
      val one = scalar(1f)
      val weights = NgramWeights(one, one, scalar(1e-10f), one, one, scalar(0f))
      val rows = Array(1f)
      val run = cpu.Continued(cpu.memory(0, MemorySize(0, 0)), Span(0, 1, 0))
      cpu.ngramInput(rows, Array(1f), 1, Seq(run), StreamSize(1, 1), 0f, weights, 1, 1)
      for floor <- floors do assertEquals(1f + (1 / (1 + Math.exp(-Math.sqrt(floor)))).toFloat, rows.head, clues(floor))
    }

  test("expert_route.cuh sigmoid normalization agrees with the processor for a tiny score"):
    val epsilon = """Sigmoid\s*\?\s*sum\s*\+\s*([\deE.+-]+)""".r.findFirstMatchIn(source("expert_route.cuh"))
      .getOrElse(fail("missing sigmoid denominator in route_experts")).group(1).toDouble
    // A sigmoid of this size makes the extra term visible after rounding the share to float.
    val score = -46f
    val weight = 1.0 / (1.0 + Math.exp(-score.toDouble))
    val routes = Routing.select(Array(score), 1, 1, 1, ExpertRouting(ExpertGating.Sigmoid))
    assertEquals((weight / (weight + epsilon)).toFloat, routes.weights.head, clues(epsilon))

  test("kernels.cu paired products take the same numbers of input and output rows"):
    val pairs = """void\s+(matmul_\w+_pairs)\([^)]*\)\s*\{\s*matmul_k_rows<\d+,\s*(\d+),\s*(\d+)>""".r
    val found = pairs.findAllMatchIn(source("kernels.cu")).toList
    assert(found.nonEmpty, "missing paired products")
    for m <- found do
      assertEquals(m.group(2).toInt, Kernels.PairInputs, m.group(1))
      assertEquals(m.group(3).toInt, Kernels.PairOutputs, m.group(1))
      assert(KernelRows.PairFormats.keysIterator.exists(t => m.group(1) == s"matmul_${KernelRows.symbol(t)}_pairs"), m.group(1))

  test("expert_pairs.cu names the formats and rows that its launches expect"):
    val file = "expert_pairs.cu"
    assertEquals(number(file, """FORMAT == (\d+) \? 4 :"""), GgmlType.Q4_K.id)
    assertEquals(number(file, """FORMAT == (\d+) \? 6 :"""), GgmlType.Q6_K.id)
    assertEquals(number(file, """outputs = FORMAT == (\d+) \? 1 :"""), GgmlType.MXFP4.id)
    assertEquals(number(file, """outputs = FORMAT == \d+ \? 1 : (\d+);"""), Kernels.PairOutputs)
    assertEquals(numbers(file, """matmul_k_rows<bits, (\d+), outputs, true>"""), (1 to Kernels.PairInputs).toList)

  test("integer and stacked products have an entry for every row count"):
    assertEquals(numbers("kernels.cu", """I8_FOR_ROWS\(NAME,\s*(\d+)\)""").sorted, (1 to Kernels.MaxRowsPerPass).toList, "kernels.cu I8_FOR_ROWS")
    val file = "rows_stacked.cu"
    assertEquals(numbers(file, """I8_FOR_ROWS\(NAME##_r##R_,\s*(\d+)\)""").sorted, (2 to Kernels.MaxRowsPerPass).toList, file)
    val shape = """I8_STACKED_ENTRY_POINTS\((\w+),\s*(\d+)\)""".r
    val found = shape.findAllMatchIn(source(file)).map(m => "matmul_" + m.group(1) + "_r" + m.group(2) + "_n2").toList
    val expected = KernelRows.standard[String](identity, Some(identity), Kernels.Q4SingleRow.Stock, Set.empty)
      .values.flatMap(_.stacked.values.map(_(0))).toList
    assertEquals(found.sorted, expected.sorted, "rows_stacked.cu weight rows per group")

  test("tensor.cu GEMM and laid tiles cover every input count"):
    val file = "tensor.cu"
    val group = number(file, """TN\s*=\s*(\d+)\s*\*\s*CG""")
    val step = number(file, """J\s*=\s*(\d+)\s*\*\s*NJ""")
    val inputs = Kernels.TileInputs.toList
    for name <- Seq("GEMM_FOR", "GEMM_LEVELED_FOR") do
      val groups = numbers(file, raw"""\b$name\((?:\w+,\s*)*(\d+)\)""")
      assertEquals(groups.sorted.map(_ * group), inputs, name)
    val laid = Kernels.LaidInputs.toList
    for name <- Seq("TILED_AS", "TILED_LEVELED_AS") do
      val form = raw"""\b$name\((?:\w+,\s*)*?(j\d+|short),\s*(\d+),\s*(true|false)\)""".r
      val found = form.findAllMatchIn(source(file)).map(m => (m.group(1), m.group(2).toInt * step)).toList
      val expected = laid.map(n => ("j" + n / Kernels.Warp, n)) :+ ("short", laid.last)
      assertEquals(found.sorted, expected.sorted, name)

  test("tensor.cu input storage, column steps, copy stride and split tile sums"):
    val file = "tensor.cu"
    val words = number(file, """#define\s+TILE_WORDS\(J\)\s+\((\d+)\s*\*\s*\(J\)\)""")
    for n <- Kernels.LaidInputs do assertEquals(words * n, Kernels.tileWords(n), s"TILE_WORDS($n)")
    val step = """steps\s*=\s*\(cols\s*\+\s*(\d+)\)\s*/\s*(\d+)""".r
    val steps = step.findAllMatchIn(source(file)).map(m => (m.group(1).toInt, m.group(2).toInt)).toList
    assertEquals(steps, List.fill(3)((Kernels.LaidColumns - 1, Kernels.LaidColumns)), "to_tiles, tiled products and split tiles")
    assertEquals(numbers(file, """tid\s*\+\s*(\d+)\s*\*\s*k\b"""), List.fill(3)(TileSplit.Threads), "tile copy stride")
    assertEquals(number(file, """TILE_WORDS\((\d+)\)"""), Kernels.LaidInputs.last, "split tile input buffer")
    assertEquals(numbers(file, """(?:each\s*=\s*|\(\s*)(\d+)\s*\*\s*TILE_ROWS\b""").map(_ * Kernels.TileRows), List.fill(2)(TileSplit.TileSums), "partial sums")

  test("async tile names, shapes and block sizes in tensor.cu"):
    val form = """ASYNC_(?:NIB_)?ENTRY\((\w+),\s*(?:\d+,\s*)?(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*\d+\)""".r
    val found = form.findAllMatchIn(source("tensor.cu")).map { m =>
      val (rows, inputs) = (m.group(2).toInt, m.group(3).toInt)
      ("async_" + m.group(1) + "_" + rows + "x" + inputs, rows, inputs, m.group(4).toInt * m.group(5).toInt * Kernels.Warp)
    }.toList
    val expected = for prefix <- AsyncTiles.Formats.values.toList; t <- AsyncTiles.Shapes yield (prefix + "_" + t.suffix, t.bm, t.bn, t.threads)
    assertEquals(found.sorted, expected.sorted, "ASYNC_ENTRY and ASYNC_NIB_ENTRY")

  test("Q8 crew entry points and maximum threads in q8_crew.cuh"):
    val form = """CREW_ENTRY\((\d+),\s*(\d+),\s*\w+,\s*(\d+)\)""".r
    val found = form.findAllMatchIn(source("q8_crew.cuh")).map(m => ("crew_q8_0_" + m.group(1) + "x" + m.group(2), m.group(3).toInt)).toList
    val crews = Q8TileShapes.TileCount.values.toList
    assertEquals(found.map(_._1).sorted, crews.map(_.kernel).sorted, "CREW_ENTRY")
    for crew <- crews do
      val maximum = found.toMap.apply(crew.kernel)
      assert(crew.warps * Kernels.Warp <= maximum, clues(crew, maximum))

  test("packed Q4_K and grouped expert tiles use matching grid strides"):
    assertEquals(number("q4_half.cuh", """m0\s*=\s*blockIdx.y\s*\*\s*(\d+)"""), KernelRows.HalfTileInputs)
    assertEquals(number("q4_half.cuh", """r0\s*=\s*blockIdx.x\s*\*\s*(\d+)"""), KernelRows.HalfTileRows)
    assertEquals(number("q4_half.cuh", """i\s*<\s*\d+\s*\*\s*8;\s*i\s*\+=\s*(\d+)"""), Products.TileThreads)
    assertEquals(stated("tensor.cu", "CG") * Kernels.Warp, ExpertTiles.KInputs, "grouped_k")
    val grouped = """async_nib<(\d+),\s*(\d+),""".r.findFirstMatchIn(source("tensor.cu")).getOrElse(fail("grouped_mxfp4 tile"))
    assertEquals(grouped.group(1).toInt, Kernels.TileRows, "grouped_mxfp4 weights")
    assertEquals(grouped.group(2).toInt, ExpertTiles.MxInputs, "grouped_mxfp4 slots")

  test("experts.cu half tile entry points and their input capacities"):
    val form = """EXPERTS_ENTRY\((experts_\d+),\s*EXPERT_WEIGHTS,\s*(\d+)\)""".r
    val per = number("half_experts.cuh", """g.count\s*>\s*(\d+)\s*\*\s*MT""")
    val found = form.findAllMatchIn(source("experts.cu")).map(m => (m.group(1), m.group(2).toInt * per)).toList
    assertEquals(found.sorted, KernelRows.halfExperts[String](identity).byRows.toList.map(_.swap).sorted, "EXPERTS_ENTRY")
    assertEquals(number("half_experts.cuh", """r0\s*=\s*block\s*\*\s*(\d+)"""), Kernels.TileRows, "weight rows")

  test("few-row products fit the shared array and have every input tile size"):
    val warps = stated("few_q4.cuh", "FEW_WARPS")
    assert(Kernels.RowsPerBlock <= warps, clues(warps, Kernels.RowsPerBlock))
    assertEquals(number("few_q4.cuh", """r0\s*=[^\n;]+\)\s*\*\s*(\d+);"""), RowProducts.TileRows)
    assertEquals(number("few_q4.cuh", """in\s*=\s*(\d+)\s*\*\s*k\s*\+\s*2\s*\*\s*t"""), KernelRows.FewInputs)
    val half = """FEW_HALF_ENTRY\((\w+),\s*(\d+)\)""".r
    val found = half.findAllMatchIn(source("tensor.cu")).map(m => (m.group(1), m.group(2).toInt)).toList
    def tiles(base: String) = KernelRows.few[String](identity, base).byTiles.toList.zip(Kernels.TileInputTiles.toList)
    assertEquals(found.sorted, tiles("few_f16").sorted, "FEW_HALF_ENTRY")
    for file <- Seq("tensor.cu", "kernels.cu") do
      val bounds = numbers(file, """(?m)^(?:#define FEW_\w+_BLOCKS|FEW_ENTRY_BOUNDED.*|GROUPED_AS.*)\s*__launch_bounds__\((\d+),""")
      val threads = Kernels.RowsPerBlock * Kernels.Warp
      assert(bounds.nonEmpty && bounds.forall(_ >= threads), clues(file, bounds, threads))
      val form = """FEW_(?:ENTRY|GROUPED)(?:_AS|_BOUNDED)?\((few_[\w#]+),\s*([\w#]+)(?:<(\w+)>)?(?:,\s*\w+,\s*(\d+))?""".r
      val variants = form.findAllMatchIn(source(file)).map { m =>
        val name = m.group(1)
        val count = Option(m.group(3)).flatMap(_.toIntOption).getOrElse(1)
        Option(m.group(4)).foreach(stride => assertEquals(stride.toInt, count * KernelRows.FewInputs, s"$file $name input stride"))
        name -> count
      }.toList
      val families = variants.groupBy(_._1.replaceFirst("_t[0-9]+$", ""))
      val expected = if file == "tensor.cu" then
        val names = KernelRows.FewNames.values.toSet
        names ++ (names - KernelRows.FewNames(scallama.gguf.GgmlType.MXFP4)).map(_ + "_grouped")
      else
        val names = KernelRows.ExtendedWideFormats.values.map("few_" + _ + "_i16").toSet + "few_##NAME##_i16"
        names ++ (names - "few_q4_0_i16").map(_ + "_grouped")
      assertEquals(families.keySet, expected, file)
      for (base, actual) <- families do
        assertEquals(actual.sorted, tiles(base).sorted, s"$file $base")
