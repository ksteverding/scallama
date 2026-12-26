package scallama.model

import scallama.{Fixtures, Inkling2Fixtures}
import scallama.backend.{Backend, CpuBackend, KvLayout, Span}
import scallama.gguf.GgufFile
import scallama.model.inkling2.{Inkling2Config, Inkling2Loop, Inkling2Mix, Inkling2Ops, Inkling2Weights, LoopState}

/** The engine's pass through a looped model on a backend against the reference pass
  * (`scallama.model.inkling2`) and against what llama.cpp printed of the tiny model. A check
  * returns its largest difference, relative to the largest value the reference gives unless
  * it says otherwise. The processor's suite and the card's run the same checks.
  *
  * @param clear the least by which the reference has to choose its experts in what a check
  *              compares (`Inkling2Ffn.clearance`): a backend of less precision can choose
  *              otherwise where that is next to nothing, and all that follows differs then
  */
final class LoopPassChecks[B <: Backend & Singleton](val backend: B, file: GgufFile, clear: Float = 0f):
  val c: Inkling2Config  = Inkling2Config.fromGguf(file).fold(why => throw AssertionError(why), identity)
  val w: Inkling2Weights = Inkling2Weights.load(file, c).fold(why => throw AssertionError(why), identity)
  val config: ModelConfig = ModelConfig.fromGguf(file)
  import c.{coreEnd, coreStart, nEmbd, nLayer, nPasses}
  private val span = coreEnd - coreStart

  /** The reference's slot of the engine's visit `l`: the engine counts the visits as they run,
    * the reference the layers first and then the visits of the passes above the first.
    */
  def slot(l: Int): Int =
    if l < coreStart + span then l else if l < coreStart + nPasses * span then nLayer + (l - coreStart - span) else l - (nPasses - 1) * span

  /** Where the passes of a sequence of `length` tokens begin and end, cut at `cuts`. */
  private def pieces(length: Int, cuts: Seq[Int]): Seq[(Int, Int)] =
    val bounds = (0 +: cuts.filter(_ < length)) :+ length
    bounds.zip(bounds.tail)

  /** What the reference makes of a sequence read in passes cut at `cuts`: the rows after every
    * visit in the engine's order, the last as the output reads them, the logits of every row,
    * and by how much every row chose its experts in every visit.
    */
  final case class Expected(visits: IndexedSeq[Array[Float]], logits: IndexedSeq[Array[Float]], clearance: IndexedSeq[IndexedSeq[Float]]):
    /** The least by which any row chose its experts in any visit. */
    def clearest: Float = clearance.flatten.min

  def expected(ids: Array[Int], cuts: Seq[Int] = Nil): Expected =
    val passes = pieces(ids.length, cuts).scanLeft((LoopState.empty(c), Option.empty[Expected])) { case ((state, _), (from, until)) =>
      val tokens = ids.slice(from, until).toIndexedSeq
      val result = Inkling2Loop.forward(w, tokens, (from until until).toVector, state)
      def flat(rows: Seq[Array[Float]]) = Array.concat(rows*)
      // What the output reads: the inputs of the layers that begin a block, on the way of the last pass, and the last state.
      def before(layer: Int): IndexedSeq[Array[Float]] =
        if layer == 0 then tokens.map(embedded)
        else result.layerOut(if layer - 1 >= coreStart && layer - 1 < coreEnd then slot(layer - 1 + (nPasses - 1) * span) else layer - 1)
      val blocks = (0 until nLayer by c.attnResBlockSize).map(before)
      val read   = tokens.indices.map(t => Inkling2Mix.mix(blocks.map(_(t)), before(nLayer)(t), w.outputResQuery, 1)(0))
      val visits = (0 until config.layers).map(l => if l == config.layers - 1 then flat(read) else flat(result.layerOut(slot(l))))
      (result.state, Some(Expected(visits, result.logits, (0 until config.layers).map(l => result.clearance(slot(l))))))
    }.flatMap(_(1))
    val all = Expected((0 until config.layers).map(l => Array.concat(passes.map(_.visits(l))*)), passes.flatMap(_.logits).toIndexedSeq,
      (0 until config.layers).map(l => passes.flatMap(_.clearance(l)).toIndexedSeq))
    if all.clearest < clear then throw AssertionError(s"the reference chooses experts by ${all.clearest}, where the check needs $clear")
    all

  private def embedded(token: Int): Array[Float] =
    val unit = Inkling2Ops.rmsNorm(java.util.Arrays.copyOfRange(w.tokEmbd, token * nEmbd, (token + 1) * nEmbd), None, c.rmsEps)
    Array.tabulate(nEmbd)(i => unit(i) * w.tokNorm(i))

  /** The rows after every visit by the engine's layers, for sequences read side by side in
    * passes cut at `cuts`: for every sequence, per visit, the rows of all its passes.
    */
  def visits(sequences: Seq[Array[Int]], cuts: Seq[Int] = Nil): Seq[IndexedSeq[Array[Float]]] =
    val weights  = Weights[backend.type](backend, file, config)
    val longest  = sequences.map(_.length).max
    val stack    = Layers[backend.type](weights, config, sequences.map(_.length).sum)
    val caches   = sequences.map(_ => backend.kvCache(KvLayout.dense(longest, config.kvWidths.toIndexedSeq)))
    val memories = sequences.map(_ => backend.memory(config.recurrent.count(identity), config.memory.get))
    memories.foreach(backend.clear)
    val x = backend.alloc(sequences.map(_.length).sum * nEmbd)
    val passes = pieces(longest, cuts).map { (from, until) =>
      val parts = sequences.map(_.slice(from, until))
      val rows  = parts.scanLeft(0)(_ + _.length)
      val n     = rows.last
      val ids   = parts.flatten.toArray
      val host  = new Array[Float](n * nEmbd)
      ids.indices.foreach(i => weights.embed(ids(i), host, i * nEmbd))
      backend.write(x, host, n * nEmbd)
      stack.begin(x, n, i => Some(ids(i)))
      val runs = for s <- sequences.indices if parts(s).nonEmpty yield stack.Run(caches(s), Some(memories(s)), Span(rows(s), parts(s).length, from), None)
      (0 until config.layers).map { l =>
        stack(l, x, n, runs)
        val after = new Array[Float](n * nEmbd)
        backend.read(x, 0, after)
        sequences.indices.map(s => after.slice(rows(s) * nEmbd, rows(s + 1) * nEmbd))
      }
    }
    sequences.indices.map(s => (0 until config.layers).map(l => Array.concat(passes.map(_(l)(s))*)))

  /** The largest difference after each visit between the engine's layers and the reference, for sequences read side by side. */
  def againstReference(sequences: Seq[Array[Int]], cuts: Seq[Int] = Nil): IndexedSeq[Double] =
    val found  = visits(sequences, cuts)
    val wanted = sequences.map(expected(_, cuts))
    val errors = (0 until config.layers).map(l => sequences.indices.map(s => Fixtures.relativeError(found(s)(l), wanted(s).visits(l))).max)
    // Where the visits part from the reference says which of them it is.
    if errors.max > 1e-2 then println(errors.map(e => f"$e%.2g").mkString("after each visit: ", " ", ""))
    errors

  /** The largest absolute difference after each visit but the last between the engine's layers
    * and what llama.cpp printed for a prompt of the fixtures: after the last the engine has
    * what the output reads, which llama.cpp does not print.
    */
  def againstDumps(prompt: String): IndexedSeq[Double] =
    val found = visits(Seq(Inkling2Fixtures.prompt(prompt))).head
    (0 until config.layers - 1).map { l =>
      val dumped = Inkling2Fixtures.tensor(prompt, s"l_out-${slot(l)}")
      require(dumped.length == found(l).length, s"l_out-${slot(l)} of $prompt has ${dumped.length} values for ${found(l).length}")
      found(l).indices.map(i => Math.abs(found(l)(i).toDouble - dumped(i))).max
    }

  /** `n` tokens of the model's vocabulary, the same for the same `seed`. */
  def tokens(n: Int, seed: Int): Array[Int] =
    val random = scala.util.Random(seed)
    Array.fill(n)(random.nextInt(c.vocabUnpadded))

  /** The logits a model built with batches of `maxBatch` rows gives after each pass of
    * sequences read together in passes cut at `cuts`, against the reference's of the same
    * rows.
    */
  def logits(sequences: Seq[Array[Int]], cuts: Seq[Int] = Nil, maxBatch: Int = 64): Double =
    val model    = Transformer(backend, file, maxBatch = maxBatch)
    val sessions = sequences.map(_ => model.newSession(64))
    val wanted   = sequences.map(expected(_, cuts).logits)
    pieces(sequences.map(_.length).max, cuts).flatMap { (from, until) =>
      val reading = sequences.indices.filter(s => sequences(s).length > from)
      val found   = model.evalTogether(reading.map(s => sessions(s) -> Input.tokens(sequences(s).slice(from, until))))
      reading.zip(found).map((s, logits) => Fixtures.relativeError(logits, wanted(s)(Math.min(until, sequences(s).length) - 1)))
    }.max

  /** The logits after a prompt that the session itself has to read in several passes, of a model with batches of
    * `maxBatch` rows, against the reference's.
    */
  def inPasses(prompt: Array[Int], maxBatch: Int): Double =
    val model = Transformer(backend, file, maxBatch = maxBatch)
    require(prompt.length > model.maxPass && model.maxPass > maxBatch, s"${prompt.length} rows are one pass of ${model.maxPass}")
    Fixtures.relativeError(model.newSession(64).eval(Input.tokens(prompt)), expected(prompt, Nil).logits.last)

  /** The logits after a prompt some of whose rows a source provides, as a picture's encoder does: the finished
    * embeddings of the tokens that stand there for the reference. `shown` are the places of those rows.
    */
  def withRows(prompt: Array[Int], shown: Range, cuts: Seq[Int] = Nil): Double =
    val source  = SourceId(0, Reading.InOrder)
    val rows    = Rows(Array.concat(shown.map(i => embedded(prompt(i)))*), columns = 2)
    val session = Transformer(backend, file, maxBatch = 64).newSession(64)
    val inputs  = prompt.indices.map(i => if shown.contains(i) then Input.row(source, i - shown.head) else Input.token(prompt(i))).toArray
    val wanted  = expected(prompt, cuts).logits
    pieces(prompt.length, cuts).map((from, until) => Fixtures.relativeError(session.eval(inputs.slice(from, until), _ => rows), wanted(until - 1))).max

  /** The logits of a sequence that goes through `steps`, after everything it reads, against the reference's of the
    * text it holds then: in a model with batches of `maxBatch` rows, whose layers with a window keep a ring of that
    * and a batch, and in a cache that begins with room for `first` positions.
    */
  def stepped(steps: Seq[LoopPassChecks.Step], maxBatch: Int, first: Int = 64): Double =
    import LoopPassChecks.Step
    val model   = Transformer(backend, file, maxBatch = maxBatch)
    val session = model.newSession(64, paged = false, first = first, cuts = false, pages = false)
    require(ParkedStates.ringed(model, 64), s"batches of $maxBatch rows leave the layers with a window no ring in 64 positions")
    try
      steps.foldLeft((Vector.empty[Int], 0.0)) { case ((held, worst), step) =>
        step match
          case Step.Read(tokens) =>
            val text = held ++ tokens
            (text, worst.max(Fixtures.relativeError(session.eval(Input.tokens(tokens)), expected(text.toArray).logits.last)))
          case Step.Mark =>
            session.mark()
            (held, worst)
          case Step.Rest =>
            // The processor has no memory to give back; a card that kept the sequence would prove nothing here.
            if !session.capacity.stow() && !backend.isInstanceOf[CpuBackend] then throw AssertionError(s"a sequence of ${held.length} positions kept its memory")
            (held, worst)
          case Step.Back(keep, to) =>
            val left = session.truncate(keep)
            if left != to then throw AssertionError(s"asked to keep $keep of ${held.length} positions the sequence came to $left, not to $to")
            (held.take(to), worst)
      }(1)
    finally session.close()

  /** A sequence that begins with what another has read (`Fork`): the first reads `common`, is marked there and reads
    * `own`; the second, which held another text, takes the place over and reads `other`, and a third takes it from
    * the second. The largest difference of their logits from the reference's of the text each holds.
    */
  def forked(common: Array[Int], own: Array[Int], other: Array[Int], maxBatch: Int): Double =
    val model = Transformer(backend, file, maxBatch = maxBatch)
    require(ParkedStates.ringed(model, 64), s"batches of $maxBatch rows leave the layers with a window no ring in 64 positions")
    def session() = model.newSession(64, paged = false, first = 8, cuts = false, pages = false)
    def against(logits: Array[Float], text: Array[Int]): Double = Fixtures.relativeError(logits, expected(text).logits.last)
    val (source, fork, next) = (session(), session(), session())
    try
      val prompt = common ++ other
      val read = Seq.newBuilder[Double]
      source.eval(Input.tokens(common)): Unit
      source.mark()
      read += against(source.eval(Input.tokens(own)), common ++ own)
      // What the slot held before is gone.
      fork.eval(Input.tokens(tokens(21, 99))): Unit
      fork.mark()
      for (target, from) <- Seq(fork -> source, next -> fork) do
        val begun = Fork(model)(from, target, Input.tokens(prompt), common.length)
        if begun != common.length then throw AssertionError(s"a sequence that was given ${common.length} positions holds $begun")
        read += against(target.eval(Input.tokens(other)), prompt)
      // The first never noticed, and the second goes back to the place it was given.
      read += against(source.eval(Input.tokens(other.take(3))), common ++ own ++ other.take(3))
      if fork.truncate(common.length) != common.length then throw AssertionError("the place a sequence began at is gone")
      read += against(fork.eval(Input.tokens(own)), common ++ own)
      read.result().max
    finally Seq(source, fork, next).foreach(_.close())

  /** Checks of proposals in a sequence that was marked `back` positions before `at` and has gone round its rings
    * since: `known` tokens and the one before the proposals, and `proposed` tokens of which the first `kept` are
    * right. What a check says of the rows that hold, what the sequence reads after it went back to a place the check
    * kept, and after it went back to the mark, against plain steps: the largest difference.
    */
  def drafted(text: Array[Int], at: Int, back: Int, maxBatch: Int)(checks: Seq[(Int, Int, Int)]): Double =
    val model = Transformer(backend, file, maxBatch = maxBatch)
    val from  = at - back
    require(ParkedStates.ringed(model, 64) && back > maxBatch && at > maxBatch + c.slidingWindow, s"batches of $maxBatch rows leave a place $back positions back what it reads")
    val plain = scala.util.Using.resource(model.newSession(64)) { session =>
      session.eval(Input.tokens(text.take(from))): Unit
      (from until text.length).map(i => session.eval(Input.tokens(Array(text(i)))).clone())
    }
    def against(logits: Array[Float], position: Int): Double = Fixtures.relativeError(logits, plain(position - from))
    checks.map { (known, proposed, kept) =>
      scala.util.Using.resource(model.newSession(64)) { session =>
        session.eval(Input.tokens(text.take(from))): Unit
        session.mark()
        session.eval(Input.tokens(text.slice(from, at))): Unit
        val rows   = known + 1 + proposed
        val inputs = Array.tabulate(rows)(i => if i <= known + kept then text(at + i) else (text(at + i) + 9) % c.vocabUnpadded)
        val seen   = model.evalRows(Seq(session -> Input.tokens(inputs)), _ => Sources.none, LogitRows(Seq(rows), known), None, () => (), retryable = true, decode = false, scheduled = false).head
        val held   = (0 to known + kept).map(i => seen(i) match
          case all: Array[Float] => against(all, at + i)
          case _: scallama.Top   => throw AssertionError("every logit was asked for"))
        // After the pending token, half-way through the proposals, or at the end.
        val places = Seq(1, 1 + (proposed + 1) / 2, 1 + proposed).map(known + _)
        val left   = session.truncate(at + known + 1 + kept)
        if left - at != places.filter(_ <= known + 1 + kept).max then throw AssertionError(s"a check that kept $kept of $proposed proposals behind $known left the sequence at ${left - at}")
        val after  = (left until left + 3).map(i => against(session.eval(Input.tokens(Array(text(i)))), i))
        if session.truncate(at - 1) != from then throw AssertionError("the place before the check is gone")
        val again  = (from until at + 2).map(i => against(session.eval(Input.tokens(Array(text(i)))), i))
        (held ++ after ++ again).max
      }
    }.max

  /** The logits after a prompt of the fixtures against what llama.cpp printed of its last row. */
  def logitsAgainstDump(prompt: String): Double =
    val model = Transformer(backend, file, maxBatch = 64)
    Fixtures.relativeError(model.newSession(64).eval(Input.tokens(Inkling2Fixtures.prompt(prompt))), Inkling2Fixtures.logits(prompt).last)

object LoopPassChecks:
  /** What a sequence does between the logits a check compares. */
  enum Step:
    /** Reads `tokens`. */
    case Read(tokens: Array[Int])
    /** Marks the place where it stands. */
    case Mark
    /** Gives its device memory back while nobody continues it, where the backend keeps the rows of such a sequence in host memory. */
    case Rest
    /** Is asked to keep `keep` positions and comes to `to`, the last place marked within them. */
    case Back(keep: Int, to: Int)
