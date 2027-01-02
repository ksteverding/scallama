package scallama.cuda

/** The compute capability of a card, as 8.6. It has no order, so that nothing asks whether a card is at least of some
  * generation: what a kernel may use follows from what the kernels are compiled for (`CompileTarget.atLeast`), which
  * can be older than the card.
  */
final case class CardCapability(major: Int, minor: Int):
  override def toString: String = s"$major.$minor"

/** What the kernels are compiled for: a compute capability that the compiler has a target for.
  *
  * PTX for one compute capability runs on every card of that capability or a later one. The
  * driver translates it for the card when it loads it. So a card newer than the installed
  * toolkit (an RTX 50 card, compute capability 12.0, next to a toolkit of 12.4, whose newest
  * target is `sm_90`) is served by the newest target the toolkit has. What the kernels may
  * use then follows the target and not the card: code compiled for `sm_90` has the
  * instructions of 9.0, whatever the card could do beyond them.
  *
  * Device code is another matter. Code for 9.0 does not run on 12.0 at all, as no card runs
  * the device code of another major version, so such a card gets PTX (`ownedBy`).
  */
final case class CompileTarget(major: Int, minor: Int):
  /** The compiler's name for this target as a card, in the form `--gpu-architecture` takes.
    * With it the compiler makes PTX and device code.
    */
  def arch: String = s"sm_$major$minor"

  /** Its name as a virtual architecture: PTX only. It is the same text as for `arch` without the
    * device code, which NVRTC then does not take the time to make.
    */
  def virtualArch: String = s"compute_$major$minor"

  /** Whether a card of compute capability `card` is given device code compiled for this
    * target: only where the target is the card's own. A card runs device code of its own
    * major version and an older or equal minor version ("Binary Compatibility" in the CUDA
    * Programming Guide). So 8.6 code would run on an 8.9 card. But that card is given PTX
    * for 8.6, which the driver translates for 8.9 itself, as it was before device code was
    * kept. No card is given code that was made for another card.
    */
  def ownedBy(card: CardCapability): Boolean = card == CardCapability(major, minor)

  /** The compute capability as a pair. */
  def capability: (Int, Int) = (major, minor)

  def atLeast(other: (Int, Int)): Boolean = Ordering[(Int, Int)].gteq(capability, other)

  /** Whether code for this target multiplies 8-bit integer matrices on tensor cores in the
    * shapes the kernels use: 16 rows by 16 or 32 columns. This holds for Ampere and later.
    * Turing has the instruction only in a shape of 8 rows, and the assembler refuses the
    * other shapes for it: "requires .target sm_80 or higher".
    */
  def hasIntegerTensorCores: Boolean = atLeast((8, 0))

  /** Whether code for this target can copy device memory to shared memory while it computes. */
  def hasAsyncCopies: Boolean = atLeast((8, 0))

  override def toString: String = s"$major.$minor"

object CompileTarget:
  /** The target for a card of compute capability `card`: the newest target the compiler has
    * that is not newer than the card.
    *
    * @param compilerHas the targets the compiler lists, as NVRTC numbers them (75 for `sm_75`,
    *                    120 for `sm_120`), in any order; `None` where the compiler cannot say
    *                    (NVRTC before CUDA 11.2), and then the card's own capability is asked for
    * @return the target, or why there is none: every target the compiler has is newer than
    *         the card, as with a toolkit of CUDA 13 and a card before Turing
    */
  def choose(card: CardCapability, compilerHas: Option[Seq[Int]]): Either[String, CompileTarget] =
    val own = CompileTarget(card.major, card.minor)
    compilerHas.filter(_.nonEmpty) match
      case None => Right(own)
      case Some(numbers) =>
        val targets = numbers.map(n => CompileTarget(n / 10, n % 10))
        targets
          .filter(t => own.atLeast(t.capability))
          .maxByOption(_.capability)
          .toRight(
            s"the CUDA toolkit's compiler has no target for compute capability $own: its oldest is " +
              s"${targets.minBy(_.capability).arch}. A toolkit that still compiles for this card is needed."
          )

  /** The message shown at the start when the target is not the card's own: nothing when it is. */
  def note(card: CardCapability, target: CompileTarget, compiler: String): Option[String] =
    Option.when(!target.ownedBy(card))(
      s"The CUDA compiler (NVRTC $compiler) has no target for compute capability $card: " +
        s"the kernels are compiled for ${target.arch}, which the driver translates for this card. " +
        "A first start takes longer that way, and the kernels use only what that target has; " +
        "a CUDA toolkit at least as new as the card avoids both."
    )
