package scallama.cuda

/** What the kernels are compiled for, from the card's compute capability and the targets the
  * compiler lists. Needs no card: the choice is a function of the two.
  */
class CompileTargetSuite extends munit.FunSuite:
  /** What NVRTC 12.4 lists (`nvrtcGetSupportedArchs`): nothing after Hopper. */
  private val Cuda124 = Seq(50, 52, 53, 60, 61, 62, 70, 72, 75, 80, 86, 87, 89, 90)

  /** A list that begins at Turing, as that of CUDA 13 does, and knows the RTX 50 cards. */
  private val Cuda13 = Seq(75, 80, 86, 87, 88, 89, 90, 100, 103, 110, 120, 121)

  private def target(card: CardCapability, compilerHas: Seq[Int]): CompileTarget =
    CompileTarget.choose(card, Some(compilerHas)).fold(reason => fail(reason), identity)

  test("a card the compiler knows is compiled for as it is") {
    assertEquals(target(CardCapability(8, 6), Cuda124), CompileTarget(8, 6))
    assertEquals(target(CardCapability(6, 1), Cuda124), CompileTarget(6, 1))
    assertEquals(target(CardCapability(12, 0), Cuda13), CompileTarget(12, 0))
    assertEquals(target(CardCapability(8, 6), Cuda124).arch, "sm_86")
  }

  test("a card newer than the toolkit gets the newest target that is not newer than the card") {
    assertEquals(target(CardCapability(12, 0), Cuda124), CompileTarget(9, 0)) // an RTX 50 card beside CUDA 12.4
    assertEquals(target(CardCapability(12, 1), Cuda124).arch, "sm_90")
    assertEquals(target(CardCapability(10, 0), Seq(75, 80, 86, 89, 90)), CompileTarget(9, 0))
    // A capability the list skips takes the one below it, not the next one up.
    assertEquals(target(CardCapability(8, 8), Seq(80, 86, 87, 89, 90)), CompileTarget(8, 7))
    assertEquals(target(CardCapability(12, 1), Cuda13.filterNot(_ == 121)), CompileTarget(12, 0))
  }

  test("the order of the list does not matter, and a number is read as major and minor") {
    assertEquals(target(CardCapability(12, 0), Cuda124.reverse), CompileTarget(9, 0))
    assertEquals(target(CardCapability(11, 0), Seq(121, 110, 103, 100, 90)), CompileTarget(11, 0))
    assertEquals(target(CardCapability(10, 3), Seq(100, 103, 110)).arch, "sm_103")
  }

  test("where the compiler cannot list its targets, the card's own is asked for") {
    assertEquals(CompileTarget.choose(CardCapability(12, 0), None), Right(CompileTarget(12, 0)))
    assertEquals(CompileTarget.choose(CardCapability(7, 5), Some(Seq.empty)), Right(CompileTarget(7, 5)))
  }

  test("a card older than every target the compiler has is refused, and the refusal says why") {
    CompileTarget.choose(CardCapability(6, 1), Some(Cuda13)) match
      case Left(reason) => assert(reason.contains("6.1") && reason.contains("sm_75"), reason)
      case Right(chosen) => fail(s"chose $chosen for a card older than every target")
  }

  test("what the kernels may use follows the target, not the card") {
    // A card of 8.6 with a compiler whose newest target is 7.5: no integer tiles, no async copies.
    val older = target(CardCapability(8, 6), Seq(70, 72, 75))
    assertEquals(older, CompileTarget(7, 5))
    assert(!older.hasIntegerTensorCores && !older.hasAsyncCopies)
    val blackwell = target(CardCapability(12, 0), Cuda124)
    assert(blackwell.hasIntegerTensorCores && blackwell.hasAsyncCopies)
    assert(!CompileTarget(7, 0).hasIntegerTensorCores)
    assert(CompileTarget(8, 0).hasIntegerTensorCores)
    // Nothing can ask it of the card by mistake: a card's capability has no order.
    assert(compileErrors("Ordering[CardCapability].gteq(CardCapability(12, 0), CardCapability(8, 0))").contains("Ordering"))
  }

  test("the start says it only where the target is not the card's own") {
    assertEquals(CompileTarget.note(CardCapability(8, 6), CompileTarget(8, 6), "12.4"), None)
    val said = CompileTarget.note(CardCapability(12, 0), CompileTarget(9, 0), "12.4")
    assert(said.exists(s => s.contains("12.0") && s.contains("sm_90") && s.contains("NVRTC 12.4")), said)
  }

  test("kernels compiled for a target are kept under the name a card of that capability has") {
    val card = (8, 6)
    val source = "kernel source"
    val version = "12.4"
    // The name of a card's own kernels: source, capability, compiler and the compiler's options.
    val legacy = FileStore.key(Seq(source, card.toString, version) ++ Nvrtc.Options*)
    assertEquals(KernelCache.keptName(source, target(CardCapability(8, 6), Cuda124), version, device = false, Map.empty, None), legacy)
  }

  // Which of the installed NVRTC libraries compiles: the first that has a target for the card
  // and makes code the driver loads (`CompilerChoice`), not the first that loads at all.
  private def compiler(name: String, version: (Int, Int), targets: Seq[Int]) =
    Compiler(name, CudaVersion(version(0), version(1)), Some(targets))
  private val toolkit13  = compiler("libnvrtc.so.13", (13, 0), Cuda13)
  private val toolkit128 = compiler("libnvrtc.so.12 of 12.8", (12, 8), Cuda124 :+ 100 :+ 120)
  private val toolkit124 = compiler("libnvrtc.so.12 of 12.4", (12, 4), Cuda124)

  private def picked(compilers: Seq[Compiler[String]], card: (Int, Int), driver: (Int, Int)) =
    CompilerChoice.pick(compilers, CardCapability(card(0), card(1)), CudaVersion(driver(0), driver(1))).map(fit => (fit.compiler.library, fit.target))

  test("a Pascal card is compiled by the CUDA 12 toolkit where CUDA 13, which has no target for it, is found first") {
    assertEquals(picked(Seq(toolkit13, toolkit124), (6, 1), (13, 0)), Right(("libnvrtc.so.12 of 12.4", CompileTarget(6, 1))))
  }

  test("the code is made by a compiler of the driver's major CUDA version or older, even where a newer one has the card's target") {
    // An R570 driver (CUDA 12.8): CUDA 13 lists sm_86, but the driver rejects what it makes.
    assertEquals(picked(Seq(toolkit13, toolkit128), (8, 6), (12, 8)), Right(("libnvrtc.so.12 of 12.8", CompileTarget(8, 6))))
    // A newer minor version of the driver's major one is taken: NVRTC 13.1 beside a driver of CUDA 13.0 (the RTX A4000 here).
    assertEquals(picked(Seq(compiler("libnvrtc.so.13 of 13.1", (13, 1), Cuda13)), (8, 6), (13, 0)), Right(("libnvrtc.so.13 of 13.1", CompileTarget(8, 6))))
    assertEquals(picked(Seq(toolkit128), (8, 6), (12, 4)), Right(("libnvrtc.so.12 of 12.8", CompileTarget(8, 6))))
  }

  test("a compiler with the card's own target comes before one that only has an older target") {
    assertEquals(picked(Seq(toolkit124, toolkit128), (12, 0), (12, 8)), Right(("libnvrtc.so.12 of 12.8", CompileTarget(12, 0))))
    assertEquals(picked(Seq(toolkit124), (12, 0), (12, 8)), Right(("libnvrtc.so.12 of 12.4", CompileTarget(9, 0))))
  }

  test("where no compiler fits, the refusal names each and why") {
    val refused = picked(Seq(toolkit13), (6, 1), (12, 4)).left.getOrElse(fail("a choice was made"))
    assert(refused.contains("libnvrtc.so.13 (NVRTC 13.0)") && refused.contains("no target for compute capability 6.1"), refused)
    val tooNew = picked(Seq(toolkit13), (8, 6), (12, 4)).left.getOrElse(fail("a choice was made"))
    assert(tooNew.contains("newer than the driver's CUDA 12.4"), tooNew)
  }
