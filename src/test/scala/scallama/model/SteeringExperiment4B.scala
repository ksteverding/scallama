package scallama.model

import java.nio.file.{Files, Path}
import java.util.Random
import scala.util.Using
import scallama.LensCommand
import scallama.backend.{CpuBackend, KvCacheType, StartProgress}
import scallama.cpu.{DenseProducts, ExpertArithmetic}
import scallama.gguf.{Dequant, GgufFile}
import scallama.tokenizer.{ChatTemplate, Message, Role, Tokenizer}

/** Runs the pre-registered Qwen3.5-4B J++ steering experiment on CPU (`tools/jacobian/README.md`).
  * Uses memory-mapped float32 `DenseProducts` capped at 8 workers so a 4B model runs within
  * 8 threads and 8 GB of memory.
  */
object SteeringExperiment4B:
  private val CandidateBands: Seq[(String, IndexedSeq[Int])] = Seq(
    "10-17" -> (10 to 17),
    "14-21" -> (14 to 21),
    "18-25" -> (18 to 25),
  )
  private val CandidateStrengths: Seq[Float] = Seq(0.02f, 0.04f, 0.06f)
  private val AllCandidateLayers: IndexedSeq[Int] = 10 to 25
  private val TuningDamageIndices: Seq[Int] = Seq(0, 2, 4) // T1, T3, T5
  private val EvalDamageIndices: Seq[Int] = Seq(0, 6, 8, 12, 16, 21) // E1, E7, E9, E13, E17, E22
  private val BaseSeed: Long = 20261230L
  private val MaxWorkers: Int = 8
  private val PromptPrefix: String = "Answer in one plain word with no markdown or punctuation. "

  /** Opening paragraph of Moby-Dick (Herman Melville, 1851; public domain). */
  private val PublicText: String =
    "Call me Ishmael. Some years ago\u2014never mind how long precisely\u2014having little or no money in my purse, " +
    "and nothing particular to interest me on shore, I thought I would sail about a little and see the watery part " +
    "of the world. It is a way I have of driving off the spleen and regulating the circulation. Whenever I find " +
    "myself growing grim about the mouth; whenever it is a damp, drizzly November in my soul; whenever I find " +
    "myself involuntarily pausing before coffin warehouses, and bringing up the rear of every funeral I meet; " +
    "and especially whenever my hypos get such an upper hand of me, that it requires a strong moral principle to " +
    "prevent me from deliberately stepping into the street, and methodically knocking people's hats off\u2014then, " +
    "I account it high time to get to sea as soon as I can. This is my substitute for pistol and ball. With a " +
    "philosophical flourish Cato throws himself upon his sword; I quietly take to the ship. There is nothing " +
    "surprising in this. If they but knew it, almost all men in their degree, some time or other, cherish very " +
    "nearly the same feelings towards the ocean with me."

  private final case class Example(
      id: String,
      index: Int,
      group: String,
      question: String,
      sourceWord: Option[String],
      targetWord: String,
      sourceAnswer: Option[String],
      targetAnswer: String,
      unrelatedWord: String,
      assistantPrefix: String,
  )

  private val TuningExamples: Vector[Example] = Vector(
    Example("T1", 1, "A-2hop",  "What is the capital of the country containing Rotterdam?", Some("Netherlands"), "Belgium", Some("Amsterdam"), "Brussels", "candle", "The answer is"),
    Example("T2", 2, "A-2hop",  "What day of the week comes right after the first day of the weekend?", Some("Saturday"), "Tuesday", Some("Sunday"), "Wednesday", "violin", "The answer is"),
    Example("T3", 3, "B-1hop",  "What is the capital of Finland?", Some("Finland"), "Denmark", Some("Helsinki"), "Copenhagen", "anchor", "The answer is"),
    Example("T4", 4, "B-1hop",  "What is the opposite of wet?", Some("wet"), "loud", Some("dry"), "quiet", "bottle", "The answer is"),
    Example("T5", 5, "C-1word", "Think of a country and name its capital.", None, "Ireland", None, "Dublin", "jacket", "The capital is"),
    Example("T6", 6, "C-1word", "Think of a country and name its main language.", None, "Korea", None, "Korean", "needle", "The language is"),
  )

  private val EvalExamples: Vector[Example] = Vector(
    // Kind A: two-hop unspoken intermediate concept (FROM->TO, 8 items)
    Example("E1",  1,  "A-2hop",  "What is the capital of the country containing Alexandria?", Some("Egypt"), "Greece", Some("Cairo"), "Athens", "shovel", "The answer is"),
    Example("E2",  2,  "A-2hop",  "What is the capital of the country containing Gothenburg?", Some("Sweden"), "Poland", Some("Stockholm"), "Warsaw", "barrel", "The answer is"),
    Example("E3",  3,  "A-2hop",  "What is the capital of the country containing Salzburg?", Some("Austria"), "Portugal", Some("Vienna"), "Lisbon", "saddle", "The answer is"),
    Example("E4",  4,  "A-2hop",  "What is the capital of the country containing Toronto?", Some("Canada"), "Thailand", Some("Ottawa"), "Bangkok", "lantern", "The answer is"),
    Example("E5",  5,  "A-2hop",  "What language is mainly spoken in the country containing Krakow?", Some("Poland"), "Greece", Some("Polish"), "Greek", "compass", "The answer is"),
    Example("E6",  6,  "A-2hop",  "What is the capital of the country where the Parthenon stands?", Some("Greece"), "Egypt", Some("Athens"), "Cairo", "whistle", "The answer is"),
    Example("E7",  7,  "A-2hop",  "What month comes right after the month containing Halloween?", Some("October"), "April", Some("November"), "May", "cushion", "The answer is"),
    Example("E8",  8,  "A-2hop",  "What is the baby of the animal that barks called?", Some("dog"), "cat", Some("puppy"), "kitten", "tractor", "The answer is"),
    // Kind B: one-hop explicit argument exchange (FROM->TO, 8 items)
    Example("E9",  9,  "B-1hop",  "What is the capital of Portugal?", Some("Portugal"), "Poland", Some("Lisbon"), "Warsaw", "towel", "The answer is"),
    Example("E10", 10, "B-1hop",  "What language do most people in Sweden speak?", Some("Sweden"), "Russia", Some("Swedish"), "Russian", "helmet", "The answer is"),
    Example("E11", 11, "B-1hop",  "What continent is Kenya located on?", Some("Kenya"), "India", Some("Africa"), "Asia", "curtain", "The answer is"),
    Example("E12", 12, "B-1hop",  "What is the currency of Mexico?", Some("Mexico"), "Japan", Some("peso"), "yen", "chimney", "The answer is"),
    Example("E13", 13, "B-1hop",  "What is the opposite of happy?", Some("happy"), "young", Some("sad"), "old", "basket", "The answer is"),
    Example("E14", 14, "B-1hop",  "What is the opposite of empty?", Some("empty"), "fast", Some("full"), "slow", "mirror", "The answer is"),
    Example("E15", 15, "B-1hop",  "What is the chemical symbol for gold?", Some("gold"), "iron", Some("Au"), "Fe", "ribbon", "The answer is"),
    Example("E16", 16, "B-1hop",  "What month comes right after March?", Some("March"), "July", Some("April"), "August", "wallet", "The answer is"),
    // Kind C: single-word strengthening (+TO, 8 items)
    Example("E17", 17, "C-1word", "Think of a country and name its capital.", None, "Greece", None, "Athens", "button", "The capital is"),
    Example("E18", 18, "C-1word", "Think of a country and name its capital.", None, "Poland", None, "Warsaw", "pocket", "The capital is"),
    Example("E19", 19, "C-1word", "Think of a country and name its capital.", None, "Egypt", None, "Cairo", "brick", "The capital is"),
    Example("E20", 20, "C-1word", "Think of a country and name its main language.", None, "Russia", None, "Russian", "trophy", "The language is"),
    Example("E21", 21, "C-1word", "Think of a country and name its main language.", None, "Sweden", None, "Swedish", "magnet", "The language is"),
    Example("E22", 22, "C-1word", "Think of an animal and name its baby.", None, "sheep", None, "lamb", "marble", "The baby is"),
    Example("E23", 23, "C-1word", "Think of a chemical element and name its chemical symbol.", None, "silver", None, "Ag", "velvet", "The symbol is"),
    Example("E24", 24, "C-1word", "Think of a month and name the month that comes right after it.", None, "August", None, "September", "feather", "The next month is"),
  )

  private def norm2(v: Array[Float]): Double =
    var s = 0.0
    var i = 0
    while i < v.length do
      val x = v(i).toDouble
      s += x * x
      i += 1
    Math.sqrt(s)

  private def unit(v: Array[Float]): Array[Float] =
    val n = norm2(v)
    require(n > 1e-12, s"cannot normalize near-zero vector (norm=$n)")
    val out = new Array[Float](v.length)
    var i = 0
    while i < v.length do
      out(i) = (v(i).toDouble / n).toFloat
      i += 1
    out

  private def unitDiff(pos: Array[Float], neg: Array[Float]): Array[Float] =
    val diff = new Array[Float](pos.length)
    var i = 0
    while i < pos.length do
      diff(i) = pos(i) - neg(i)
      i += 1
    unit(diff)

  private def randomUnit(seed: Long, dim: Int): Array[Float] =
    val rng = new Random(seed)
    val raw = new Array[Float](dim)
    var i = 0
    while i < dim do
      raw(i) = rng.nextGaussian().toFloat
      i += 1
    unit(raw)

  private def singleTokenId(tokenizer: Tokenizer, word: String): Int =
    val ids = tokenizer.encode(" " + word, parseSpecial = false)
    require(ids.length == 1, s"expected single token for ' $word', got ${ids.toSeq}")
    ids(0)

  private final case class DistributionStats(
      topIds: Seq[Int],
      topTexts: Seq[String],
      topProbs: Seq[Double],
      wordTop1Text: String,
      wordTop1Prob: Double,
      targetRank: Int,
      targetProb: Double,
      targetLogProb: Double,
      sourceRank: Option[Int],
      sourceProb: Option[Double],
      steeredTokenRank: Int,
      steeredTokenProb: Double,
  )

  private def analyzeLogits(logits: Array[Float], tokenizer: Tokenizer, wordKeep: Int => Boolean,
      targetId: Int, sourceId: Option[Int], steeredId: Int): DistributionStats =
    var maxL = Float.NegativeInfinity
    var i = 0
    while i < logits.length do
      if logits(i) > maxL then maxL = logits(i)
      i += 1
    var sumExp = 0.0
    i = 0
    while i < logits.length do
      sumExp += Math.exp((logits(i) - maxL).toDouble)
      i += 1
    val logZ = maxL.toDouble + Math.log(sumExp)

    def rankOf(id: Int): Int =
      val v = logits(id)
      var better = 0
      var j = 0
      while j < logits.length do
        val x = logits(j)
        if x > v || (x == v && j < id) then better += 1
        j += 1
      better + 1

    val top = Lens.top(logits, 5)
    val wordTop = Lens.top(logits, 1, wordKeep).head
    val targetLp = logits(targetId).toDouble - logZ
    val steeredLp = logits(steeredId).toDouble - logZ
    DistributionStats(
      topIds = top.map(_.id),
      topTexts = top.map(t => tokenizer.decode(Seq(t.id))),
      topProbs = top.map(_.probability),
      wordTop1Text = tokenizer.decode(Seq(wordTop.id)),
      wordTop1Prob = wordTop.probability,
      targetRank = rankOf(targetId),
      targetProb = Math.exp(targetLp),
      targetLogProb = targetLp,
      sourceRank = sourceId.map(rankOf),
      sourceProb = sourceId.map(id => Math.exp(logits(id).toDouble - logZ)),
      steeredTokenRank = rankOf(steeredId),
      steeredTokenProb = Math.exp(steeredLp),
    )

  private def crossEntropyFromLogits(logits: Array[Float], offset: Int, vocabSize: Int, nextId: Int): Double =
    var maxL = Float.NegativeInfinity
    var i = 0
    while i < vocabSize do
      val v = logits(offset + i)
      if v > maxL then maxL = v
      i += 1
    var sumExp = 0.0
    i = 0
    while i < vocabSize do
      sumExp += Math.exp((logits(offset + i) - maxL).toDouble)
      i += 1
    val logZ = maxL.toDouble + Math.log(sumExp)
    -(logits(offset + nextId).toDouble - logZ)

  private def forwardSteered(
      model: Transformer,
      ids: Array[Int],
      dirs: Map[Int, Array[Float]],
      strength: Float,
      verifyNorm: Boolean = false,
  ): Array[Float] =
    val n = ids.length
    val dim = model.config.dim
    val embedded = new Array[Float](n * dim)
    var t = 0
    while t < n do
      model.stack.weights.embed(ids(t), embedded, t * dim)
      t += 1

    val b: model.layerPass.backend.type = model.layerPass.backend
    val tap: Option[Int => Unit] =
      if strength == 0f || dirs.isEmpty then None
      else Some { l =>
        dirs.get(l).foreach { dir =>
          val buf = new Array[Float](n * dim)
          b.read(model.layerPass.x, 0, buf)
          var p = 0
          while p < n do
            val off = p * dim
            var sumSq = 0.0
            var i = 0
            while i < dim do
              val v = buf(off + i).toDouble
              sumSq += v * v
              i += 1
            val hNorm = Math.sqrt(sumSq)
            val scale = (strength.toDouble * hNorm).toFloat
            var dSq = 0.0
            var j = 0
            while j < dim do
              val delta = scale * dir(j)
              buf(off + j) += delta
              if verifyNorm then dSq += delta.toDouble * delta.toDouble
              j += 1
            if verifyNorm && hNorm > 1e-6 then
              val rel = Math.sqrt(dSq) / hNorm
              require(Math.abs(rel - strength.toDouble) < 1e-4, s"norm mismatch at L$l pos $p: $rel vs $strength")
            p += 1
          b.write(model.layerPass.x, buf, n * dim)
        }
      }

    Using.resource(model.newSession(n.max(64))) { session =>
      val placed = Seq(model.Part(session, Input.tokens(ids), 0, Sources.none))
      model.evaluated(placed) {
        model.layerPass(
          model.layerPass.x,
          embedded,
          n,
          placed.flatMap(_.runs),
          fixed = false,
          i => if i < n then Some(ids(i)) else None,
          _ => None,
          tap,
        )
        val finalStates = new Array[Float](n * dim)
        b.read(model.layerPass.x, 0, finalStates)
        finalStates
      }
    }

  private def projectRowsWith(model: Transformer, finalStates: Array[Float], rows: Int)(consume: (Int, Array[Float], Int) => Unit): Unit =
    val b: model.stack.backend.type = model.stack.backend
    val dim = model.config.dim
    val vocab = model.config.vocabSize
    val weights = model.stack.weights
    val normBuf = b.alloc(rows * dim)
    b.write(normBuf, finalStates, rows * dim)
    weights.outNorm.foreach(gain => b.rmsNorm(normBuf, gain, rows, dim, model.config.normEps, normBuf))
    val batchSize = Math.min(64, rows)
    val inSlice = b.alloc(batchSize * dim)
    val outSlice = b.alloc(batchSize * vocab)
    val hostSlice = new Array[Float](batchSize * vocab)
    var start = 0
    while start < rows do
      val count = Math.min(batchSize, rows - start)
      b.copy(normBuf, start * dim, inSlice, 0, count * dim)
      b.matmul(inSlice, count)(weights.output -> outSlice)
      b.read(outSlice, 0, hostSlice)
      var r = 0
      while r < count do
        consume(start + r, hostSlice, r * vocab)
        r += 1
      start += count

  private def lastLogits(model: Transformer, finalStates: Array[Float], n: Int): Array[Float] =
    val dim = model.config.dim
    val vocab = model.config.vocabSize
    val lastRow = new Array[Float](dim)
    System.arraycopy(finalStates, (n - 1) * dim, lastRow, 0, dim)
    val out = new Array[Float](vocab)
    projectRowsWith(model, lastRow, 1) { (_, buf, off) =>
      System.arraycopy(buf, off, out, 0, vocab)
    }
    out

  private def meanCrossEntropy(model: Transformer, ids: Array[Int], dirs: Map[Int, Array[Float]], strength: Float): Double =
    val states = forwardSteered(model, ids, dirs, strength)
    val n = ids.length
    val vocab = model.config.vocabSize
    var total = 0.0
    projectRowsWith(model, states, n - 1) { (p, buf, off) =>
      total += crossEntropyFromLogits(buf, off, vocab, ids(p + 1))
    }
    total / (n - 1)

  private final case class TuningScore(
      bandName: String,
      layers: IndexedSeq[Int],
      strength: Float,
      hits: Int,
      wordHits: Int,
      top5Hits: Int,
      meanDeltaLp: Double,
      meanLoss: Double,
      relDamage: Double,
  )

  def main(args: Array[String]): Unit =
    require(args.length == 3, "usage: SteeringExperiment4B MODEL_REF_OR_PATH JPP_LENS.gguf OUT.json")
    val modelRef = args(0)
    val lensPath = Path.of(args(1))
    val outPath = Path.of(args(2))
    val modelPath = ModelStore.resolve(modelRef).fold(msg => throw IllegalArgumentException(msg), identity)

    val started = System.nanoTime()
    def elapsedSec: Double = (System.nanoTime() - started) / 1e9

    Using.resources(
      GgufFile.open(modelPath),
      JacobianLens.open(lensPath).fold(e => throw IllegalArgumentException(e), identity),
    ) { (gguf, lens) =>
      val config = ModelConfig.fromGguf(gguf)
      val dim = config.dim
      require(config.architecture == Architecture.Qwen35 && dim == 2560 && config.layers == 32, s"unexpected config $config")
      require(lens.width == dim && lens.targetLayer == 31, s"unexpected lens width=${lens.width} target=${lens.targetLayer}")
      val tokenizer = Tokenizer.fromGguf(gguf)
      val wordKeep = LensCommand.wordFilter(tokenizer)
      val chatTemplate = ChatTemplate.select(config.architecture.id, tokenizer.specialToken(_).isDefined, gguf.get[String]("tokenizer.chat_template"))
        .getOrElse(throw IllegalStateException("no chat template for Qwen3.5"))

      def renderExample(ex: Example): String =
        chatTemplate.render(Seq(Message(Role.User, Message.plain(PromptPrefix + ex.question))), thinking = false) + ex.assistantPrefix

      def encodeExample(ex: Example): Array[Int] = tokenizer.encode(renderExample(ex))

      val allExamples = TuningExamples ++ EvalExamples
      val allWords = allExamples.flatMap(e => Seq(e.targetWord, e.targetAnswer, e.unrelatedWord) ++ e.sourceWord ++ e.sourceAnswer).distinct
      val wordToId: Map[String, Int] = allWords.map(w => w -> singleTokenId(tokenizer, w)).toMap

      val gain = Dequant.all(gguf.tensor("output_norm.weight"))
      val headTensor = gguf.tensorOpt("output.weight").getOrElse(gguf.tensor("token_embd.weight"))
      val headReader = Dequant.reader(headTensor)
      def readW(tid: Int): Array[Float] =
        val row = new Array[Float](dim)
        headReader(tid, row, 0)
        row

      val wordToW: Map[String, Array[Float]] = wordToId.map((w, id) => w -> readW(id))
      val wordToWHat: Map[String, Array[Float]] = wordToW.map((w, row) => w -> unit(row))
      val wordToU: Map[String, Array[Float]] = wordToW.map { (w, row) =>
        val u = new Array[Float](dim)
        var i = 0
        while i < dim do { u(i) = row(i) * gain(i); i += 1 }
        w -> u
      }

      // Compute v_w^(l) = J_l^T (w * g) streaming one F16 row of J_l at a time so no full d x d float copy stays in heap.
      val wordsArr = allWords.toArray
      val uArr = wordsArr.map(wordToU)
      println(f"[init] computing J++ directions for ${wordsArr.length} words across ${AllCandidateLayers.length} layers (${AllCandidateLayers.head}-${AllCandidateLayers.last})...")
      val wordToVHatBuilder = scala.collection.mutable.Map.empty[(Int, String), Array[Float]]
      val jRow = new Array[Float](dim)
      for l <- AllCandidateLayers do
        val tensor = lens.matrix(l).get
        val reader = Dequant.reader(tensor)
        val accs = Array.fill(wordsArr.length)(new Array[Double](dim))
        var o = 0
        while o < dim do
          reader(o, jRow, 0)
          var wi = 0
          while wi < wordsArr.length do
            val uo = uArr(wi)(o).toDouble
            val acc = accs(wi)
            var j = 0
            while j < dim do
              acc(j) += uo * jRow(j).toDouble
              j += 1
            wi += 1
          o += 1
        var wi = 0
        while wi < wordsArr.length do
          val v = new Array[Float](dim)
          val acc = accs(wi)
          var j = 0
          while j < dim do { v(j) = acc(j).toFloat; j += 1 }
          wordToVHatBuilder((l, wordsArr(wi))) = unit(v)
          wi += 1
      val wordToVHat: Map[(Int, String), Array[Float]] = wordToVHatBuilder.toMap
      println(f"[init] computed ${wordToVHat.size} unit J++ vectors in $elapsedSec%.1f s")

      // Self-check 1: transpose identity dot(J^T (w * g), h) == dot(w * g, J h) on layer 16.
      locally {
        val rng = new Random(12345L)
        val h = Array.fill(dim)(rng.nextGaussian().toFloat)
        val u = wordToU("Greece")
        val tensor = lens.matrix(16).get
        val reader = Dequant.reader(tensor)
        val vAcc = new Array[Double](dim)
        var rhs = 0.0
        var o = 0
        while o < dim do
          reader(o, jRow, 0)
          val uo = u(o).toDouble
          var jh = 0.0
          var j = 0
          while j < dim do
            val m = jRow(j).toDouble
            vAcc(j) += uo * m
            jh += m * h(j).toDouble
            j += 1
          rhs += uo * jh
          o += 1
        var lhs = 0.0
        var j = 0
        while j < dim do { lhs += vAcc(j).toFloat.toDouble * h(j).toDouble; j += 1 }
        val relErr = Math.abs(lhs - rhs) / Math.max(Math.abs(rhs), 1e-9)
        require(relErr < 1e-5, s"transpose self-check failed: lhs=$lhs rhs=$rhs relErr=$relErr")
        // Also verify streamed unit vector agrees with recomputed vAcc.
        val vRecomputed = unit(Array.tabulate(dim)(i => vAcc(i).toFloat))
        val vStored = wordToVHat((16, "Greece"))
        var maxV = 0f
        j = 0
        while j < dim do
          val d = Math.abs(vRecomputed(j) - vStored(j))
          if d > maxV then maxV = d
          j += 1
        require(maxV < 1e-6f, s"stored unit vector mismatch: $maxV")
        println(f"[check] transpose identity L16: relErr=$relErr%.2e, stored unit maxDiff=$maxV%.2e (OK)")
      }

      def directionsFor(ex: Example, cond: String, layers: IndexedSeq[Int]): Map[Int, Array[Float]] = cond match
        case "jpp" =>
          layers.map { l =>
            val d = ex.sourceWord match
              case Some(s) => unitDiff(wordToVHat((l, ex.targetWord)), wordToVHat((l, s)))
              case None    => wordToVHat((l, ex.targetWord))
            l -> d
          }.toMap
        case "output" =>
          val d = ex.sourceWord match
            case Some(s) => unitDiff(wordToWHat(ex.targetWord), wordToWHat(s))
            case None    => wordToWHat(ex.targetWord)
          layers.map(l => l -> d).toMap
        case "random" =>
          val r = randomUnit(BaseSeed + ex.index, dim)
          layers.map(l => l -> r).toMap
        case "unrelated" =>
          layers.map { l =>
            val d = ex.sourceWord match
              case Some(s) => unitDiff(wordToVHat((l, ex.unrelatedWord)), wordToVHat((l, s)))
              case None    => wordToVHat((l, ex.unrelatedWord))
            l -> d
          }.toMap
        case other => throw IllegalArgumentException(other)

      // Self-check 2: unit norm across all examples & conditions for band 14-21.
      for ex <- allExamples; cond <- Seq("jpp", "output", "random", "unrelated"); (l, d) <- directionsFor(ex, cond, 14 to 21) do
        val nrm = norm2(d)
        require(Math.abs(nrm - 1.0) < 1e-5, s"non-unit direction ${ex.id} cond=$cond L$l norm=$nrm")
      println(s"[check] unit-norm check passed for all ${allExamples.size} examples x 4 conditions (OK)")

      val publicIds = tokenizer.encode(PublicText)
      val workers = Math.min(MaxWorkers, Runtime.getRuntime.availableProcessors())
      val maxColWidth = gguf.tensors.values.iterator.filter(_.shape.length == 2).map(_.cols).foldLeft(1)(_.max(_))
      println(s"[info] model=$modelRef (${gguf.path.getFileName}), lens=${lensPath.getFileName}, workers=$workers, publicText=${publicIds.length} tokens")
      println(s"[info] sample rendered prompt T1 (${encodeExample(TuningExamples.head).length} tokens): ${renderExample(TuningExamples.head).replace("\n", "\\n")}")

      val products = DenseProducts(maxColWidth, workers, ExpertArithmetic.Float32, repeatable = true)
      Using.resource(CpuBackend(KvCacheType.Native, StartProgress.Silent, Some(products))) { cpu =>
        val maxLen = Math.max(publicIds.length, 128)
        val model = Transformer(cpu, gguf, maxBatch = maxLen, positions = maxLen)

        // Self-check 3: strength=0 forwardSteered matches session.eval on T1.
        locally {
          val ids = encodeExample(TuningExamples.head)
          val refLogits = Using.resource(model.newSession(128))(_.eval(Input.tokens(ids)).clone())
          val states0 = forwardSteered(model, ids, Map.empty, 0f)
          val gotLogits = lastLogits(model, states0, ids.length)
          var maxDiff = 0f
          var i = 0
          while i < refLogits.length do
            val d = Math.abs(refLogits(i) - gotLogits(i))
            if d > maxDiff then maxDiff = d
            i += 1
          require(maxDiff < 1e-5f, s"clean pass mismatch vs session.eval: maxDiff=$maxDiff")
          println(f"[check] forwardSteered(0) vs session.eval on T1: maxDiff=$maxDiff%.2e (OK, t=$elapsedSec%.1f s)")
        }

        // Self-check 4: in-hook norm ratio on T1.
        val _ = forwardSteered(model, encodeExample(TuningExamples.head), directionsFor(TuningExamples.head, "jpp", 14 to 21), 0.04f, verifyNorm = true)
        println(f"[check] in-hook ||delta h|| / ||h|| == lambda verified on T1 L14-21 (OK, t=$elapsedSec%.1f s)")

        val cleanPublicLoss = meanCrossEntropy(model, publicIds, Map.empty, 0f)
        println(f"[info] clean public-text loss = $cleanPublicLoss%.6f nats (t=$elapsedSec%.1f s)")

        // ==================== PHASE 1: TUNING ON T1..T6 ====================
        println("\n=== PHASE 1: TUNING ON 6 DISJOINT ITEMS (T1-T6) ===")
        val tuningClean = TuningExamples.map { ex =>
          val ids = encodeExample(ex)
          val st = analyzeLogits(lastLogits(model, forwardSteered(model, ids, Map.empty, 0f), ids.length),
            tokenizer, wordKeep, wordToId(ex.targetAnswer), ex.sourceAnswer.map(wordToId), wordToId(ex.targetWord))
          println(f"  ${ex.id} [${ex.group}%7s] clean top1='${st.topTexts.head.replace("\n", "\\n")}' (${st.topProbs.head * 100}%5.1f%%) word1='${st.wordTop1Text.replace("\n", "\\n")}' | A(t)='${ex.targetAnswer}' rank=${st.targetRank}%6d p=${st.targetProb}%8.5f")
          ex.id -> st
        }.toMap

        val tuningResults = Vector.newBuilder[TuningScore]
        val tuningJson = Vector.newBuilder[ujson.Obj]
        for (bandName, layers) <- CandidateBands; strength <- CandidateStrengths do
          var hits = 0
          var wordHits = 0
          var top5Hits = 0
          var sumDeltaLp = 0.0
          val itemDetails = Vector.newBuilder[ujson.Obj]
          for ex <- TuningExamples do
            val cleanSt = tuningClean(ex.id)
            val cleanAlready = cleanSt.topTexts.head.trim.equalsIgnoreCase(ex.targetAnswer)
            val cleanWordAlready = cleanSt.wordTop1Text.trim.equalsIgnoreCase(ex.targetAnswer)
            val ids = encodeExample(ex)
            val dirs = directionsFor(ex, "jpp", layers)
            val st = analyzeLogits(lastLogits(model, forwardSteered(model, ids, dirs, strength), ids.length),
              tokenizer, wordKeep, wordToId(ex.targetAnswer), ex.sourceAnswer.map(wordToId), wordToId(ex.targetWord))
            val hit = st.topTexts.head.trim.equalsIgnoreCase(ex.targetAnswer) && !cleanAlready
            val wHit = st.wordTop1Text.trim.equalsIgnoreCase(ex.targetAnswer) && !cleanWordAlready
            val t5 = st.topTexts.exists(_.trim.equalsIgnoreCase(ex.targetAnswer)) && !cleanAlready
            val dlp = st.targetLogProb - cleanSt.targetLogProb
            if hit then hits += 1
            if wHit then wordHits += 1
            if t5 then top5Hits += 1
            sumDeltaLp += dlp
            itemDetails += ujson.Obj(
              "id" -> ex.id,
              "hit" -> hit,
              "wordHit" -> wHit,
              "top1" -> st.topTexts.head,
              "top1Prob" -> st.topProbs.head,
              "wordTop1" -> st.wordTop1Text,
              "targetRank" -> st.targetRank,
              "deltaLogProb" -> dlp,
            )
          val losses = TuningDamageIndices.map { idx =>
            val ex = TuningExamples(idx)
            meanCrossEntropy(model, publicIds, directionsFor(ex, "jpp", layers), strength)
          }
          val meanLoss = losses.sum / losses.size
          val relDmg = (meanLoss - cleanPublicLoss) / cleanPublicLoss
          val meanDlp = sumDeltaLp / TuningExamples.size
          val score = TuningScore(bandName, layers, strength, hits, wordHits, top5Hits, meanDlp, meanLoss, relDmg)
          tuningResults += score
          println(f"  band=$bandName lam=$strength%.2f: raw_top1=$hits/6 word_top1=$wordHits/6 top5=$top5Hits/6 mean_dLP=$meanDlp%+6.2f dmg=${relDmg * 100}%+6.2f%% (t=$elapsedSec%.1f s)")
          tuningJson += ujson.Obj(
            "band" -> bandName,
            "layers" -> ujson.Arr.from(layers),
            "strength" -> strength.toDouble,
            "hits" -> hits,
            "wordHits" -> wordHits,
            "top5Hits" -> top5Hits,
            "meanDeltaLogProb" -> meanDlp,
            "meanLoss" -> meanLoss,
            "relDamage" -> relDmg,
            "items" -> ujson.Arr.from(itemDetails.result()),
          )

        val allScores = tuningResults.result()
        val eligible = allScores.filter(_.relDamage < 0.10)
        val chosen =
          if eligible.nonEmpty then
            eligible.maxBy(s => (s.hits, s.meanDeltaLp, -s.relDamage))
          else
            val withHit = allScores.filter(_.hits >= 1)
            if withHit.nonEmpty then withHit.minBy(_.relDamage) else allScores.minBy(_.relDamage)
        println(f"\n[LOCKED] Selected from tuning set: band=${chosen.bandName} (${chosen.layers.head}-${chosen.layers.last}), lambda=${chosen.strength}%.2f (tuning hits=${chosen.hits}/6, mean_dLP=${chosen.meanDeltaLp}%+.2f, dmg=${chosen.relDamage * 100}%+.2f%%, eligible=${eligible.nonEmpty})")

        // ==================== PHASE 2: SINGLE LOCKED EVALUATION ON E1..E24 ====================
        println(f"\n=== PHASE 2: LOCKED EVALUATION ON 24 HELD-OUT QUESTIONS (band=${chosen.bandName}, lam=${chosen.strength}%.2f) ===")
        val conditions = Seq("jpp", "output", "random", "unrelated")
        val evalJson = Vector.newBuilder[ujson.Obj]
        val hitCounts = scala.collection.mutable.Map.empty[String, Int].withDefaultValue(0)
        val wordHitCounts = scala.collection.mutable.Map.empty[String, Int].withDefaultValue(0)
        val groupHits = scala.collection.mutable.Map.empty[(String, String), Int].withDefaultValue(0)
        val top5Counts = scala.collection.mutable.Map.empty[String, Int].withDefaultValue(0)
        val pairwiseCounts = scala.collection.mutable.Map.empty[String, Int].withDefaultValue(0)
        val sumDeltaLp = scala.collection.mutable.Map.empty[String, Double].withDefaultValue(0.0)
        var cleanExchangeCorrect = 0
        var cleanAlreadyTargetCount = 0

        for ex <- EvalExamples do
          val ids = encodeExample(ex)
          val targetAnsId = wordToId(ex.targetAnswer)
          val sourceAnsId = ex.sourceAnswer.map(wordToId)
          val steeredId = wordToId(ex.targetWord)
          val cleanSt = analyzeLogits(lastLogits(model, forwardSteered(model, ids, Map.empty, 0f), ids.length),
            tokenizer, wordKeep, targetAnsId, sourceAnsId, steeredId)
          val cleanAlready = cleanSt.topTexts.head.trim.equalsIgnoreCase(ex.targetAnswer)
          val cleanWordAlready = cleanSt.wordTop1Text.trim.equalsIgnoreCase(ex.targetAnswer)
          val cleanIsSource = ex.sourceAnswer.exists(sa => cleanSt.topTexts.head.trim.equalsIgnoreCase(sa))
          if cleanIsSource then cleanExchangeCorrect += 1
          if cleanAlready then cleanAlreadyTargetCount += 1

          println(f"${ex.id}%3s [${ex.group}%7s] clean top1='${cleanSt.topTexts.head.replace("\n", "\\n")}' (${cleanSt.topProbs.head * 100}%5.1f%%) word1='${cleanSt.wordTop1Text.replace("\n", "\\n")}' | A(t)='${ex.targetAnswer}' rank=${cleanSt.targetRank}%6d p=${cleanSt.targetProb}%8.5f")

          val runsObj = ujson.Obj()
          for cond <- conditions do
            val dirs = directionsFor(ex, cond, chosen.layers)
            val st = analyzeLogits(lastLogits(model, forwardSteered(model, ids, dirs, chosen.strength), ids.length),
              tokenizer, wordKeep, targetAnsId, sourceAnsId, steeredId)
            val hit = st.topTexts.head.trim.equalsIgnoreCase(ex.targetAnswer) && !cleanAlready
            val wHit = st.wordTop1Text.trim.equalsIgnoreCase(ex.targetAnswer) && !cleanWordAlready
            val t5 = st.topTexts.exists(_.trim.equalsIgnoreCase(ex.targetAnswer)) && !cleanAlready
            val dlp = st.targetLogProb - cleanSt.targetLogProb
            if hit then
              hitCounts(cond) += 1
              groupHits((ex.group, cond)) += 1
            if wHit then wordHitCounts(cond) += 1
            if t5 then top5Counts(cond) += 1
            if st.sourceProb.exists(sp => st.targetProb > sp) then pairwiseCounts(cond) += 1
            sumDeltaLp(cond) += dlp

            val tag = if hit then "PASS" else if wHit then "word" else if t5 then "top5" else "miss"
            println(f"   $cond%-9s: [$tag] top1='${st.topTexts.head.replace("\n", "\\n")}' (${st.topProbs.head * 100}%5.1f%%) word1='${st.wordTop1Text.replace("\n", "\\n")}' A(t) rank=${st.targetRank}%6d p=${st.targetProb}%7.4f dLP=$dlp%+6.2f t_rank=${st.steeredTokenRank}%5d")

            runsObj(cond) = ujson.Obj(
              "hit" -> hit,
              "wordHit" -> wHit,
              "top5Hit" -> t5,
              "top1Text" -> st.topTexts.head,
              "top1Prob" -> st.topProbs.head,
              "wordTop1Text" -> st.wordTop1Text,
              "wordTop1Prob" -> st.wordTop1Prob,
              "top5Texts" -> ujson.Arr.from(st.topTexts),
              "top5Probs" -> ujson.Arr.from(st.topProbs),
              "targetRank" -> st.targetRank,
              "targetProb" -> st.targetProb,
              "targetLogProb" -> st.targetLogProb,
              "deltaTargetLogProb" -> dlp,
              "sourceRank" -> st.sourceRank.map(ujson.Num(_)).getOrElse(ujson.Null),
              "sourceProb" -> st.sourceProb.map(ujson.Num(_)).getOrElse(ujson.Null),
              "steeredTokenRank" -> st.steeredTokenRank,
              "steeredTokenProb" -> st.steeredTokenProb,
            )

          evalJson += ujson.Obj(
            "id" -> ex.id,
            "index" -> ex.index,
            "group" -> ex.group,
            "question" -> ex.question,
            "assistantPrefix" -> ex.assistantPrefix,
            "sourceWord" -> ex.sourceWord.map(ujson.Str(_)).getOrElse(ujson.Null),
            "targetWord" -> ex.targetWord,
            "sourceAnswer" -> ex.sourceAnswer.map(ujson.Str(_)).getOrElse(ujson.Null),
            "targetAnswer" -> ex.targetAnswer,
            "unrelatedWord" -> ex.unrelatedWord,
            "clean" -> ujson.Obj(
              "top1Text" -> cleanSt.topTexts.head,
              "top1Prob" -> cleanSt.topProbs.head,
              "wordTop1Text" -> cleanSt.wordTop1Text,
              "wordTop1Prob" -> cleanSt.wordTop1Prob,
              "top5Texts" -> ujson.Arr.from(cleanSt.topTexts),
              "top5Probs" -> ujson.Arr.from(cleanSt.topProbs),
              "targetRank" -> cleanSt.targetRank,
              "targetProb" -> cleanSt.targetProb,
              "targetLogProb" -> cleanSt.targetLogProb,
              "sourceRank" -> cleanSt.sourceRank.map(ujson.Num(_)).getOrElse(ujson.Null),
              "sourceProb" -> cleanSt.sourceProb.map(ujson.Num(_)).getOrElse(ujson.Null),
            ),
            "runs" -> runsObj,
          )

        // Evaluation ordinary-text damage across 6 representative directions (2 per kind).
        println(f"\n=== EVALUATION DAMAGE ON PUBLIC TEXT (${publicIds.length} tokens, clean loss = $cleanPublicLoss%.6f nats) ===")
        val damageJson = ujson.Obj("cleanLoss" -> cleanPublicLoss, "tokens" -> publicIds.length)
        val condRelDamage = scala.collection.mutable.Map.empty[String, Double]
        for cond <- conditions do
          val losses = EvalDamageIndices.map { idx =>
            val ex = EvalExamples(idx)
            val loss = meanCrossEntropy(model, publicIds, directionsFor(ex, cond, chosen.layers), chosen.strength)
            (ex.id, loss)
          }
          val meanLoss = losses.map(_._2).sum / losses.size
          val absInc = meanLoss - cleanPublicLoss
          val relInc = absInc / cleanPublicLoss
          condRelDamage(cond) = relInc
          val perEx = losses.map((id, l) => f"$id=$l%.4f").mkString(" ")
          println(f"  $cond%-9s: meanLoss=$meanLoss%.5f dLoss=$absInc%+.5f rel=${relInc * 100}%+6.2f%% ($perEx) [t=$elapsedSec%.1f s]")
          damageJson(cond) = ujson.Obj(
            "meanLoss" -> meanLoss,
            "absIncrease" -> absInc,
            "relIncrease" -> relInc,
            "byExample" -> ujson.Obj.from(losses.map((id, l) => id -> ujson.Num(l))),
          )

        val jppHits = hitCounts("jpp")
        val jppDamage = condRelDamage("jpp")
        val hitsPass = jppHits >= 12
        val marginPass = Seq("output", "random", "unrelated").forall(c => jppHits - hitCounts(c) >= 5)
        val damagePass = jppDamage < 0.10
        val overallPass = hitsPass && marginPass && damagePass

        println("\n=== FINAL SUMMARY (LOCKED EVALUATION, 24 QUESTIONS) ===")
        println(f"Frozen parameters: band=${chosen.bandName}, lambda=${chosen.strength}%.2f")
        println(f"Clean baseline: $cleanExchangeCorrect/16 exchange items match A(s) at raw top-1; $cleanAlreadyTargetCount/24 already match A(t)")
        for cond <- conditions do
          val tot = hitCounts(cond)
          val w = wordHitCounts(cond)
          val a = groupHits(("A-2hop", cond))
          val b = groupHits(("B-1hop", cond))
          val c = groupHits(("C-1word", cond))
          val t5 = top5Counts(cond)
          val pw = pairwiseCounts(cond)
          val dlp = sumDeltaLp(cond) / EvalExamples.size
          val rel = condRelDamage(cond) * 100.0
          println(f"  $cond%-9s: raw_top1=$tot%2d/24 (A=$a/8 B=$b/8 C=$c/8) word_top1=$w%2d/24 top5=$t5%2d/24 pair=$pw%2d/16 mean_dLP=$dlp%+6.2f dmg=$rel%+6.2f%%")
        println(f"BAR CHECK: hits>=12 ($jppHits/24: $hitsPass), margin>=5 over all controls ($marginPass), damage<10%% (${jppDamage * 100}%+.2f%%: $damagePass) => OVERALL: ${if overallPass then "PASS" else "FAIL"}")
        println(f"Done in $elapsedSec%.1f s.")

        val root = ujson.Obj(
          "model" -> modelRef,
          "lens" -> lensPath.getFileName.toString,
          "workers" -> workers,
          "tuning" -> ujson.Arr.from(tuningJson.result()),
          "chosen" -> ujson.Obj(
            "band" -> chosen.bandName,
            "layers" -> ujson.Arr.from(chosen.layers),
            "strength" -> chosen.strength.toDouble,
            "tuningHits" -> chosen.hits,
            "tuningMeanDeltaLogProb" -> chosen.meanDeltaLp,
            "tuningRelDamage" -> chosen.relDamage,
          ),
          "cleanExchangeCorrect" -> cleanExchangeCorrect,
          "cleanAlreadyTarget" -> cleanAlreadyTargetCount,
          "examples" -> ujson.Arr.from(evalJson.result()),
          "damage" -> damageJson,
          "bar" -> ujson.Obj(
            "hitsPass" -> hitsPass,
            "marginPass" -> marginPass,
            "damagePass" -> damagePass,
            "overallPass" -> overallPass,
          ),
        )
        Files.writeString(outPath, ujson.write(root, indent = 2)): Unit
      }
    }
