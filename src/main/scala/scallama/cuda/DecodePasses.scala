package scallama.cuda

import CudaBackend.DevKv

/** What makes two decode steps equal apart from their sequences: whether rows go on
  * their own, and the sets being compared.
  */
private[cuda] final case class PassKind(independent: Boolean, profiles: Option[Map[Int, Profile]])

/** Graph lookup and throttle observation use the same profile bound for this pass. */
private final class DecodePasses(driver: Driver, products: Products, pageReads: PagedAttention, expertStore: ExpertCache,
                                 remembering: Recurrent, powerLimit: Option[PowerLimit], adaptive: Option[Adaptive], foreseeing: Boolean):

  def foreseen[A](of: Any, sequences: Seq[(DevKv, Int)], meanwhile: () => Unit, memories: Seq[Recurrent.State] = Seq.empty)(pass: => A): A =
    // (Only a step of one request counts: the power the card draws for several requests depends
    // on what is chosen for them.)
    if sequences.sizeIs == 1 then powerLimit.foreach(_.pass(products.cappedPass))
    // A ring's write address advances one row at a time between seams. Run the pass at a
    // seam without a prediction, so that predicting starts again on the new turn of the
    // ring. Pool pages can change between passes and have no such predictable interval.
    def predictable(cache: DevKv, position: Int): Boolean = cache.pool.isEmpty && !cache.layout.atSeam(position)
    val paged = if foreseeing && expertStore.whole && sequences.forall(predictable) then pageReads.earlyPages(sequences) else None
    val guarded = paged.flatMap(pages => remembering.guarding(memories).map(pages -> _))
    def step = products.stepping(sequences.size)(pass)
    guarded match
      case Some((pages, (save, restore))) =>
        val kind = (of, products.passKind, sequences.map((cache, _) => cache), memories)
        driver.withForesight(kind, sequences.map((_, position) => position), meanwhile, pages, save, restore)(step)
      case None =>
        meanwhile()
        step

  def passed(sequences: Int, rows: Int, nanos: Long): Unit =
    if sequences != 1 || rows != 1 then powerLimit.foreach(_.interrupted())
    adaptive.foreach(_.passed(sequences, rows, nanos))
