package scallama.backend

/** The format the caches are made in, and what the engine says of it: nothing where the
  * native format was asked for or fits, else why the 8-bit cache was taken or the native one
  * kept.
  */
final case class KvChoice(format: KvCacheType, said: Option[String])

object KvChoice:
  /** The native format, of which there is nothing to say. */
  val Native: KvChoice = KvChoice(KvCacheType.Native, None)

  /** What was asked for: `Auto` without what the engine would have the caches hold is the native format. */
  def asked(format: KvCacheType): KvChoice = if format == KvCacheType.Q8 then KvChoice(KvCacheType.Q8, None) else Native

/** What the engine would have the caches hold, for a backend to choose their format by where it
  * was not told (`KvCacheType.Auto`; `TODO.md` A14: the 8-bit cache before anything is given
  * up). The choice is made once, at load, for every cache alike: the 8-bit cache where
  * `sequences` sequences of `positions` do not fit the device's memory beside the model in
  * the native format, so that they fit, or fit further, in 8 bits (half the bytes and a
  * sixteenth); the native format where they fit, or where something asked for needs it
  * (`needsNative`). The caches take the share of memory `Engine.slotContext` gives them: all
  * that is free beside the model for one sequence, half of it for several.
  *
  * The memory beside the model is what is free before it is loaded less its weights and the
  * scratch of a pass as `Footprint` counts them, low: what it does not count (cuBLAS, the
  * kernels, the trials at load) is a few hundred megabytes, so a context that fits by less
  * keeps the native format and its sequence pages out its last part (`model.SessionCache`).
  *
  * Where the device reads the 8-bit cache fast only for some widths of head and the model has
  * others, the native format is kept as well: there the 8-bit cache would cost every answer
  * a good part of its speed at long contexts (heads of 512 with eight or sixteen query heads to
  * a key head are read 2.1 to 2.6 times slower than float16's: `docs/performance.md`, "The
  * 8-bit decode attention for heads of 64 and 256"), short conversations too, as the choice is
  * made for every cache.
  *
  * When the engine picks the context, it keeps native precision if each sequence still
  * gets at least `floor` positions. An explicit request for a longer context can use the
  * 8-bit cache even above that floor.
  *
  * @param native      what the model needs of the device with a native cache
  * @param packed      the same with the 8-bit cache
  * @param heads       the widths of the heads of the layers that keep keys
  * @param needsNative what asked for keeps the native format, where something does
  * @param called      the native format's name: float16, or float32 for exact inference
  * @param floor       the positions a sequence keeps in the native format before the 8-bit cache
  *                    is taken, where the engine picks the context; none where it was asked for
  */
final case class KvWanted(positions: Int, sequences: Int, native: Footprint, packed: Footprint, heads: Set[Int], needsNative: Option[String],
    called: String = "float16", floor: Option[Int] = None):
  require(positions > 0 && sequences > 0, "a cache for a position of a sequence at least")

  def footprint(format: KvCacheType): Footprint = if format == KvCacheType.Q8 then packed else native

  /** Widths as they are said: "64, 128 and 256". */
  private def listed(widths: Seq[Int]): String =
    if widths.sizeIs < 2 then widths.mkString else s"${widths.init.mkString(", ")} and ${widths.last}"

  /** The format for a device with `free` bytes free before the model is loaded, which reads
    * the 8-bit cache fast for heads of the widths `fast`.
    */
  def choose(free: Long, fast: Set[Int]): KvChoice =
    val beside = free - native.weights - native.scratch - Math.multiplyExact(native.state, sequences.toLong)
    val share  = if sequences == 1 then beside else beside / 2
    def bytes(of: Footprint, upTo: Int = positions): Long = of.cache(upTo, sequences)
    def fits(n: Int): Boolean = bytes(native, n) <= share && floor.forall { _ =>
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
        s"and ${gb(share)} ${if sequences == 1 then "are" else "is their share of what is"} free beside the model"
      val slow = heads.diff(fast).toSeq.sorted
      needsNative match
        case Some(why) => KvChoice(KvCacheType.Native, Some(s"The keys and values stay in $called for $why, though $counted."))
        case None if slow.nonEmpty =>
          KvChoice(KvCacheType.Native, Some(s"The keys and values stay in $called, though $counted: the 8-bit cache is read fast for heads of " +
            s"${listed(fast.toSeq.sorted)} only, and this model's are ${listed(slow)} (--kv-cache q8 takes it all the same)."))
        case None => KvChoice(KvCacheType.Q8, Some(s"The keys and values are kept in 8 bits: $counted (--kv-cache native keeps $called)."))

object KvWanted:
  /** The positions a sequence keeps in the native format, where the engine picks the context,
    * before the 8-bit cache is taken for a longer one.
    */
  val NativeFloor: Int = 8192
