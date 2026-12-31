package scallama.backend

import scallama.SlotFit
import scala.annotation.unroll

/** The format the caches are made in, and what the engine says about it. This is nothing when
  * the native format was asked for or fits; otherwise it says why the 8-bit cache was taken
  * or the native one kept.
  */
final case class KvChoice(format: KvCacheType, note: Option[String])

object KvChoice:
  /** The native format, with nothing to say about it. */
  val Native: KvChoice = KvChoice(KvCacheType.Native, None)

  /** The format that the user asked for. `Auto` is the native format here, because this
    * does not know what the engine would have the caches hold (`KvFormatNeeds`).
    */
  def asked(format: KvCacheType): KvChoice = if format == KvCacheType.Q8 then KvChoice(KvCacheType.Q8, None) else Native

/** What the engine would have the caches hold, for a backend to choose their format when it
  * was not told (`KvCacheType.Auto`). The engine makes the choice once, at load, for every
  * cache alike. It takes the 8-bit cache when `sequences` sequences of `positions` do not fit
  * the device's memory next to the model in the native format, so that they fit, or fit
  * further, in 8 bits (one byte and a sixteenth for a value, where float16 takes two). It
  * takes the native format when they fit, or when something asked for needs it
  * (`needsNative`). One sequence may take all that is free next to the model. Several share
  * what `SlotFit.room` leaves the caches: all but the scratch and what the sequences remember,
  * and at least half.
  *
  * The memory next to the model is what is free before the model is loaded, less its weights
  * and the scratch of a pass, which `Footprint` counts as a lower bound. What `Footprint` does
  * not count (cuBLAS, the kernels, the trials at load) is a few hundred megabytes. So a context
  * that fits by less than that keeps the native format, and the sequence pages its last part
  * out (`model.SessionCache`).
  *
  * The native format is kept also when the device reads the 8-bit cache fast only for some
  * widths of head and the model has other widths. There the 8-bit cache would cost every
  * answer a good part of its speed at long contexts. Heads of 512 with eight or sixteen query
  * heads to a key head are read 2.1 to 2.6 times slower than float16's
  * (`docs/internal/speed/every-model.md`, "Caches"). The same
  * cost falls on short conversations, because the choice is made for every cache.
  *
  * When the engine chooses the context, it keeps native precision as long as each sequence
  * gets at least `floor` positions. A longer context that was asked for explicitly can use
  * the 8-bit cache even above that floor.
  *
  * @param native      what the model needs of the device with a native cache
  * @param packed      the same with the 8-bit cache
  * @param heads       the widths of the heads of the layers that keep keys
  * @param needsNative the reason something that was asked for needs the native format, if
  *                    something does
  * @param called      the name of the native format: float16, or float32 for exact inference
  * @param floor       the positions a sequence keeps in the native format before the 8-bit cache
  *                    is taken, when the engine picks the context; none when the context was
  *                    asked for
  * @param remembered  the bytes a sequence of so many positions keeps beside its keys and values
  */
final case class KvFormatNeeds(positions: Int, sequences: Int, native: Footprint, packed: Footprint, heads: Set[Int], needsNative: Option[String],
    called: String = "float16", floor: Option[Int] = None, @unroll remembered: Int => Long = _ => 0L):
  require(positions > 0 && sequences > 0, "a cache for a position of a sequence at least")

  def footprint(format: KvCacheType): Footprint = if format == KvCacheType.Q8 then packed else native

  /** Widths as a message lists them: "64, 128 and 256". */
  private def listed(widths: Seq[Int]): String =
    if widths.sizeIs < 2 then widths.mkString else s"${widths.init.mkString(", ")} and ${widths.last}"

  /** The format for a device with `free` bytes free before the model is loaded. The device
    * reads the 8-bit cache fast for heads of the widths in `fast`.
    */
  def choose(free: Long, fast: Set[Int]): KvChoice =
    val beside = free - native.weights - native.scratch - Math.multiplyExact(native.state, sequences.toLong)
    def share(n: Int): Long =
      if sequences == 1 then beside
      else SlotFit.room(beside, Math.multiplyExact((remembered(n) - native.state).max(0L), sequences.toLong))
    def bytes(of: Footprint, upTo: Int = positions): Long = of.cache(upTo, sequences)
    def fits(n: Int): Boolean = bytes(native, n) <= share(n) && floor.forall { _ =>
      native.recurrent.forall { r =>
        val growing = if n > r.growsAbove then native.cache(n) else 0L
        bytes(native, n) + growing <= beside - r.reserve - native.state * sequences * r.marks
      }
    }
    val held = floor.map(_.min(positions)).filter(fits)
    if fits(positions) then KvChoice.Native
    else if held.isDefined && needsNative.isEmpty then
      KvChoice(KvCacheType.Native, held.map(least => s"The keys and values stay in $called, with the context that fits it (at least $least positions " +
        s"${if sequences == 1 then "" else "each "}of the $positions the model takes; --kv-cache q8 gives a longer one)."))
    else
      def gb(n: Long): String = f"${Math.max(0L, n) / 1e9}%.1f GB"
      val counted = s"${if sequences == 1 then "a context" else s"$sequences contexts"} of $positions positions " +
        s"take${if sequences == 1 then "s" else ""} ${gb(bytes(native))} in $called and ${gb(bytes(packed))} in 8 bits, " +
        s"and ${gb(share(positions))} ${if sequences == 1 then "are" else "is their share of what is"} free beside the model"
      val slow = heads.diff(fast).toSeq.sorted
      needsNative match
        case Some(why) => KvChoice(KvCacheType.Native, Some(s"The keys and values stay in $called for $why, though $counted."))
        case None if slow.nonEmpty =>
          KvChoice(KvCacheType.Native, Some(s"The keys and values stay in $called, though $counted: the 8-bit cache is read fast for heads of " +
            s"${listed(fast.toSeq.sorted)} only, and this model's are ${listed(slow)} (--kv-cache q8 takes it all the same)."))
        case None => KvChoice(KvCacheType.Q8, Some(s"The keys and values are kept in 8 bits: $counted (--kv-cache native keeps $called)."))

object KvFormatNeeds:
  /** The positions a sequence keeps in the native format when the engine picks the context,
    * before the 8-bit cache is taken for a longer context.
    */
  val NativeFloor: Int = 8192
