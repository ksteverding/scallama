package scallama.cpu

import java.lang.foreign.{Arena, FunctionDescriptor, Linker, MemorySegment, SymbolLookup, ValueLayout}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_BYTE, JAVA_FLOAT, JAVA_INT, JAVA_LONG}
import java.nio.ByteOrder.LITTLE_ENDIAN
import java.nio.file.Path
import java.lang.management.ManagementFactory
import com.sun.management.ThreadMXBean
import jdk.incubator.vector.{ByteVector, FloatVector, IntVector, VectorOperators as Op, VectorShuffle}
import scala.annotation.tailrec
import scala.util.{Random, Using}
import scallama.{loop, sumOf}
import scallama.gguf.{Dequant, GgufFile, TensorInfo}
import scallama.model.ModelStore

/** Single-worker counterfactuals on 64 repeated mapped rows. Each version consumes all
  * lanes. Leaving operations out changes scheduling, so differences are not additive.
  */
object ExpertRowProfile:
  private val floats = ExpertRows.floats
  private val lanes = floats.length()
  private val bytes = if lanes == 16 then ByteVector.SPECIES_128 else ByteVector.SPECIES_64
  private val half = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(LITTLE_ENDIAN)
  private val rows = 64

  private inline def widen(q: ByteVector): FloatVector = q.convertShape(Op.B2F, floats, 0).reinterpretAsFloats()
  private inline def load(s: MemorySegment, at: Long): ByteVector = ByteVector.fromMemorySegment(bytes, s, at, LITTLE_ENDIAN)

  private inline def consume(acc: FloatVector, x: Array[Float], inline q4: Boolean, inline scale: Boolean, inline fma: Boolean,
      q: ByteVector, d: Float, m: Float, i: Int): FloatVector =
    val w = if scale then
      if q4 then widen(q).mul(d).sub(m) else widen(q).mul(d)
    else widen(q)
    if fma then w.fma(FloatVector.fromArray(floats, x, i), acc) else w.add(acc)

  private inline def six(p: ByteVector, h: ByteVector, inline shift: Int, inline unpack: Boolean): ByteVector =
    if unpack then
      val lo = if shift < 4 then p.and(15.toByte) else p.lanewise(Op.LSHR, 4)
      lo.or(h.lanewise(Op.LSHR, shift).and(3.toByte).lanewise(Op.LSHL, 4)).sub(32.toByte)
    else p

  private inline def trial(t: TensorInfo, r: Int, x: Array[Float], store: Array[Float], inline q4: Boolean,
      inline unpack: Boolean, inline scale: Boolean, inline fma: Boolean, inline reduce: Boolean, inline split: Boolean = false): Float =
    val s = t.data
    val cols = x.length
    val stride = t.tpe.byteSize(cols)
    var acc = FloatVector.zero(floats)
    var second = FloatVector.zero(floats)
    loop(cols / 256) { block =>
      val b = r * stride + block * (if q4 then 144L else 210L)
      if q4 then
        Dequant.groupsK4(s, java.lang.Float.float16ToFloat(s.get(half, b)), java.lang.Float.float16ToFloat(s.get(half, b + 2)), b + 4) {
          (g, d0, m0, d1, m1) => loop(0, 32, lanes) { i =>
            val p = load(s, b + 16 + g * 32 + i)
            val col = block * 256 + g * 64 + i
            acc = consume(acc, x, q4, scale, fma, if unpack then p.and(15.toByte) else p, d0, m0, col)
            if split then second = consume(second, x, q4, scale, fma, if unpack then p.lanewise(Op.LSHR, 4) else p, d1, m1, col + 32)
            else acc = consume(acc, x, q4, scale, fma, if unpack then p.lanewise(Op.LSHR, 4) else p, d1, m1, col + 32)
          }
        }
      else
        val d = java.lang.Float.float16ToFloat(s.get(half, b + 208))
        loop(2) { side => loop(0, 32, lanes) { i =>
          val a = load(s, b + side * 64 + i)
          val c = load(s, b + side * 64 + 32 + i)
          val h = load(s, b + 128 + side * 32 + i)
          val col = block * 256 + side * 128 + i
          val sc = b + 192 + side * 8 + i / 16
          acc = consume(acc, x, q4, scale, fma, six(a, h, 0, unpack), d * s.get(JAVA_BYTE, sc), 0f, col)
          if split then second = consume(second, x, q4, scale, fma, six(c, h, 2, unpack), d * s.get(JAVA_BYTE, sc + 2), 0f, col + 32)
          else acc = consume(acc, x, q4, scale, fma, six(c, h, 2, unpack), d * s.get(JAVA_BYTE, sc + 2), 0f, col + 32)
          acc = consume(acc, x, q4, scale, fma, six(a, h, 4, unpack), d * s.get(JAVA_BYTE, sc + 4), 0f, col + 64)
          if split then second = consume(second, x, q4, scale, fma, six(c, h, 6, unpack), d * s.get(JAVA_BYTE, sc + 6), 0f, col + 96)
          else acc = consume(acc, x, q4, scale, fma, six(c, h, 6, unpack), d * s.get(JAVA_BYTE, sc + 6), 0f, col + 96)
        }}
    }
    if split then acc = acc.add(second)
    if reduce then acc.reduceLanes(Op.ADD)
    else
      acc.intoArray(store, r * lanes)
      0f

  private def time(label: String, cols: Int, end: () => Double = () => 0.0)(f: Int => Float): Unit =
    val bean = Option(ManagementFactory.getPlatformMXBean(classOf[ThreadMXBean])).filter(_.isThreadAllocatedMemoryEnabled)
    def allocated = bean.fold(0L)(_.getCurrentThreadAllocatedBytes)
    def sample(limit: Long): (Double, Double, Double) =
      val before = allocated
      val start = System.nanoTime()
      @tailrec def passes(n: Int, sum: Double): (Double, Double, Double) =
        val value = sumOf(rows)(r => f(r).toDouble)
        val checksum = sum + value + end()
        val elapsed = System.nanoTime() - start
        if elapsed < limit then passes(n + 1, checksum)
        else (elapsed.toDouble / (n.toLong * rows), checksum / n, (allocated - before).toDouble / (n.toLong * rows))
      passes(1, 0)
    sample(600000000L): Unit
    val (ns, sum, bytesPerRow) = Array.fill(5)(sample(100000000L)).sortBy(_._1).apply(2)
    require(sum.isFinite)
    println(f"$label%-18s $ns%9.2f ns/row ${ns * 32 / cols}%7.3f ns/32 $bytesPerRow%7.2f allocated B/row checksum=$sum%.7g")

  private inline def profile(t: TensorInfo, inline q4: Boolean): Unit =
    val cols = t.shape.last
    val rng = Random(31)
    val x = Array.fill(cols)(rng.nextGaussian().toFloat)
    val store = new Array[Float](rows * lanes)
    val original = ExpertRows(cols, true)
    println(t)
    time("original", cols)(r => original.single(t, r, cols, x, 0))
    time("full probe", cols)(r => trial(t, r, x, store, q4, true, true, true, true))
    time("two sums", cols)(r => trial(t, r, x, store, q4, true, true, true, true, true))
    time("without scales", cols)(r => trial(t, r, x, store, q4, true, false, true, true))
    time("without unpack", cols)(r => trial(t, r, x, store, q4, false, true, true, true))
    time("add without x", cols)(r => trial(t, r, x, store, q4, true, true, false, true))
    time("store lanes", cols, () => store.sum.toDouble)(r => trial(t, r, x, store, q4, true, true, true, false))

    val integer = Q8VectorRow(cols)
    integer.pack(x, 0)
    time("Scala Q8", cols)(r => integer.dot(t, r, 0))

    val levels = Array.fill(rows * cols)((rng.nextInt(64) - 32).toByte)
    val expanded = levels.map(_.toFloat)
    time("byte -> f32 + FMA", cols) { r =>
      var sum = FloatVector.zero(floats)
      loop(0, cols, lanes)(i => sum = widen(ByteVector.fromArray(bytes, levels, r * cols + i)).fma(FloatVector.fromArray(floats, x, i), sum))
      sum.reduceLanes(Op.ADD)
    }
    time("f32 FMA", cols) { r =>
      var sum = FloatVector.zero(floats)
      loop(0, cols, lanes)(i => sum = FloatVector.fromArray(floats, expanded, r * cols + i).fma(FloatVector.fromArray(floats, x, i), sum))
      sum.reduceLanes(Op.ADD)
    }

  // This operation does not occur in the float kernel. A permutation across the two
  // 128-bit halves distinguishes a full AVX2 byte rearrangement from a lane-local shuffle.
  private val shuffleSpecies = ByteVector.SPECIES_256
  private val reverse = VectorShuffle.fromOp(shuffleSpecies, i => 31 - i)
  private def shuffle(s: MemorySegment, x: Array[Byte], r: Int): Float =
    ByteVector.fromMemorySegment(shuffleSpecies, s, r * 32L, LITTLE_ENDIAN).rearrange(reverse).intoArray(x, r * 32)
    0f

  private def compress(x: Array[Int], masks: Array[Int], into: Array[Int], r: Int): Float =
    val species = IntVector.SPECIES_256
    val at = r * species.length()
    IntVector.fromArray(species, x, at).lanewise(Op.COMPRESS_BITS, IntVector.fromArray(species, masks, at)).intoArray(into, at)
    0f

  private def calls(library: Path, t: TensorInfo): Unit =
    val arena = Arena.ofAuto()
    val cols = t.shape.last
    val native = GgmlExpertRows.inputs(library, cols, 1)(cols)
    val x = Array.tabulate(cols)(i => Math.cos(i).toFloat)
    native.pack(x, 0)
    val lookup = SymbolLookup.libraryLookup(library, Arena.global())
    val name = if t.tpe == scallama.gguf.GgmlType.Q4_K then "ggml_vec_dot_q4_K_q8_K" else "ggml_vec_dot_q6_K_q8_K"
    val handle = Linker.nativeLinker().downcallHandle(lookup.find(name).orElseThrow(),
      FunctionDescriptor.ofVoid(JAVA_INT, ADDRESS, JAVA_LONG, ADDRESS, JAVA_LONG, ADDRESS, JAVA_LONG, JAVA_INT))
    val dst = arena.allocate(JAVA_FLOAT)
    val data = arena.allocate(cols / 256 * 292L, 64)
    GgmlExpertRows.pack(data, x, 0, cols)
    val weights = arena.allocate(t.tpe.byteSize(cols), 64)
    MemorySegment.copy(t.data, 0, weights, 0, weights.byteSize())
    def row(n: Int): Float =
      handle.invokeExact(n, dst, 0L, weights, 0L, data, 0L, 1): Unit
      dst.get(JAVA_FLOAT, 0)
    println(s"$name, $cols columns")
    time("FFM zero columns", cols)(_ => row(0))
    time("FFM one hot row", cols)(_ => row(cols))
    time("FFM 64 staged", cols)(r => native.dot(t, r, 0))

  private def measuredRows(file: GgufFile, methods: Seq[String]): Unit =
    for kind <- Seq(scallama.gguf.GgmlType.Q4_K, scallama.gguf.GgmlType.Q6_K) do
      val candidates = file.tensors.toSeq.sortBy(_._1).collect {
        case (name, t) if name.endsWith("_exps.weight") && t.tpe == kind && t.shape(1) >= rows => t
      }
      candidates.find(_.name.contains(if kind == scallama.gguf.GgmlType.Q4_K then "gate_exps" else "down_exps"))
        .orElse(candidates.headOption).foreach { t =>
          val cols = t.shape.last
          val rng = Random(31)
          val x = Array.fill(cols)(rng.nextGaussian().toFloat)
          lazy val recoded =
            val blocks = rows.toLong * (cols / 256)
            val buffer = Arena.ofAuto().allocate(blocks * ExpertPacking.stride(kind), 64)
            ExpertPacking.blocks(t, 0, blocks, buffer)
            t.copy(data = buffer)
          println(s"row ${t.name} $kind width=$cols original address mod 64=${t.data.address() % 64}")
          for method <- methods do
            val prepared = method.startsWith("--packed")
            val weights = if prepared then recoded else t
            method match
              case "--float" =>
                val input = ExpertRows(cols, true)
                time(s"$kind float", cols)(r => input.single(t, r, cols, x, 0))
              case "--read" | "--packed-read" =>
                val stride = weights.data.byteSize() / (if prepared then rows.toLong else t.elems / cols)
                time(s"$kind $method", cols) { r =>
                  @tailrec def tail(at: Long, sum: Long): Long =
                    if at == stride then sum else tail(at + 1, sum + weights.data.get(JAVA_BYTE, r * stride + at))
                  @tailrec def read(at: Long, sum: Long): Long =
                    if at + 8 <= stride then read(at + 8, sum + weights.data.get(ValueLayout.JAVA_LONG_UNALIGNED, r * stride + at))
                    else tail(at, sum)
                  read(0, 0L).toFloat
                }
              case _ =>
                val size = if method == "--packed32" || method == "--q8-32" then 32 else 256
                val input: QuantizedInput =
                  if method == "--ggml" then GgmlExpertRows.inputs(Path.of(sys.env("SCALLAMA_GGML_CPU")), cols, 1)(cols)
                  else if prepared then Q8LaneRow(cols, size) else Q8VectorRow(cols, size)
                input.pack(x, 0)
                time(s"$kind $method", cols)(r => input.dot(weights, r, 0))
        }

  def main(args: Array[String]): Unit =
    if args.headOption.contains("--rows") then
      val path = ModelStore.resolve(args(1)).fold(msg => throw IllegalArgumentException(msg), identity)
      Using.resource(GgufFile.open(path))(measuredRows(_, args.drop(2).toSeq))
    else fullProfile()

  private def fullProfile(): Unit =
    require(lanes == 8 || lanes == 16)
    val path = ModelStore.resolve("qwen3:30b").fold(msg => throw IllegalArgumentException(msg), identity)
    Using.resource(GgufFile.open(path)) { file =>
      val gate = file.tensor("blk.45.ffn_gate_exps.weight")
      val up = file.tensor("blk.45.ffn_up_exps.weight")
      val down = file.tensor("blk.45.ffn_down_exps.weight")
      profile(gate, true)
      val original = ExpertRows(up.shape.last, true)
      val x = Array.fill(up.shape.last)(1f)
      time("up original", x.length)(r => original.single(up, r, x.length, x, 0))
      profile(down, false)
      val permuted = new Array[Byte](rows * 32)
      time("shuffle 32", 32, () => permuted.iterator.map(_.toDouble).sum)(r => shuffle(gate.data, permuted, r))
      val words = Array.tabulate(rows * 8)(i => Integer.reverse(i * 239))
      val masks = words.reverse
      val bits = new Array[Int](words.length)
      time("compress bits", 8, () => bits.sum.toDouble)(r => compress(words, masks, bits, r))
      sys.env.get("SCALLAMA_GGML_CPU").filter(_.nonEmpty).foreach { p =>
        calls(Path.of(p), gate)
        calls(Path.of(p), down)
      }
    }
