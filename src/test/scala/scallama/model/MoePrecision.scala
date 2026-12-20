package scallama.model

import java.nio.file.{Files, Path}
import scala.util.Using
import scallama.{GptOssComparison, PromptEncoder, PredictionDifference, argMax, loop, topIndices}
import scallama.backend.{Activation, Backend, CpuBackend, KvCacheType, KvLayout, Routing, Span}
import scallama.cpu.{DenseProducts, ExpertArithmetic, ExpertKernel}
import scallama.cuda.CudaBackend
import scallama.gguf.{GgmlType, GgufFile}
import scallama.tokenizer.{ChatTemplate, Tokenizer}

/** Change one set of operands at a time on the processor. Keep real weights, routing,
  * clamps, biases and sink normalization. "card" reads the same layer outputs on CUDA.
  * The host controls isolate operand rounding; CUDA reduction orders and tile choices
  * belong to the device run. `jitter-SEED` and `fast-jitter-SEED` stand in for them on the
  * processor: every result of a dense product is moved to a neighbouring float, up or down
  * by the seed, which is less than what another order of the sum changes.
  */
object MoePrecision:
  private enum Operands:
    case Reference, Experts, Experts256, HalfKv, Fast

  private def benchPlan = sys.env.get("SCALLAMA_TEST_BENCH_PLAN").contains("1")

  private class Host(file: GgufFile, mode: Operands, batch: Int, jitter: Option[Long] = None)
      extends CpuBackend(KvCacheType.Native, products = Some(DenseProducts.mapped(file.tensors.values))):
    private val noise = jitter.map(scala.util.Random(_))
    private val label = jitter.fold(mode.toString)(seed => s"$mode+jitter-$seed")
    private val teams = scala.collection.mutable.Map.empty[(Int, Int, Int, Int), ExpertKernel]
    private val traceRoutes = sys.env.get("SCALLAMA_TEST_ROUTES").contains("1")
    private val arithmetic = mode match
      case Operands.Experts | Operands.Fast => ExpertArithmetic.Q8Per32
      case Operands.Experts256 => ExpertArithmetic.Q8
      case _ => ExpertArithmetic.Float32

    override def expertFfn(x: Buf, n: Int, router: Weight, set: Experts, used: Int, act: Activation, out: Buf): Unit =
      val scores = alloc(n * set.count)
      matmul(x, n)(router -> scores)
      set.bias.foreach(b => addBias(scores, b.router, n, set.count))
      val in = if x eq out then x.take(n * set.dim) else x
      java.util.Arrays.fill(out, 0, n * set.dim, 0f)
      val picks = Routing.select(scores, n, set.count, used)
      if traceRoutes && n == batch then
        // The margin is what the last expert chosen has over the first one left out, in the router's
        // units, beside what the best has over the last chosen: a small one is a choice that rounding decides.
        val margins = (0 until n).map { row =>
          val of = scores.slice(row * set.count, (row + 1) * set.count)
          val order = topIndices(of, used + 1)
          f"${of(order(used - 1)) - of(order(used))}%.5f/${of(order(0)) - of(order(used - 1))}%.3f"
        }
        println(s"$label ${set.gate.name} last of $n rows, experts ${picks.experts.takeRight(used).mkString(",")}, margins by row ${margins.mkString(" ")}" +
          s", sets by row ${picks.experts.grouped(used).map(_.sorted.mkString("+")).mkString(" ")}")
      teams.getOrElseUpdate((set.dim, set.hidden, set.count, used), ExpertKernel(set, batch, used, arithmetic = arithmetic))
        .layer(set, in, n, picks, act, out)

    override def kvStore(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf): Unit =
      def half(row: Buf) = row.map(x => java.lang.Float.float16ToFloat(java.lang.Float.floatToFloat16(x)))
      if mode == Operands.HalfKv || mode == Operands.Fast then super.kvStore(cache, layer, span, half(k), half(v))
      else super.kvStore(cache, layer, span, k, v)

    override def matmul(x: Buf, n: Int)(products: (Weight, Buf)*): Unit =
      // Qwen's dense K products also take Q8 inputs. GPT-OSS's dense products are BF16.
      for (w, y) <- products do
        val quantized = mode == Operands.Fast && w.stored.exists(t => Set(GgmlType.Q4_K, GgmlType.Q6_K, GgmlType.Q8_0)(t.tpe))
        val input = if quantized then x.take(n * w.cols).grouped(32).flatMap { g =>
          val peak = g.iterator.map(math.abs).max
          if peak == 0 then g else g.map(v => math.rint(v * (127f / peak)).toFloat * (peak / 127f))
        }.toArray else x
        super.matmul(input, n)(w -> y)
        noise.foreach(random => loop(n * w.rows)(i => y(i) = if random.nextBoolean() then Math.nextUp(y(i)) else Math.nextDown(y(i))))

    override def close(): Unit =
      try teams.values.foreach(_.close()) finally super.close()

  private case class Step(logits: Array[Float], layers: IndexedSeq[Array[Float]]):
    lazy val winner = argMax(logits)

  private def replay(b: Backend, file: GgufFile, prompt: Array[Int], follow: Seq[Int], steps: Int): Vector[Step] =
    val c = ModelConfig.fromGguf(file)
    require(Set(Architecture.GptOss, Architecture.Qwen3Moe, Architecture.Qwen3, Architecture.Llama, Architecture.Gemma3)(c.architecture))
    val w = Weights[b.type](b, file, c)
    val n = prompt.length
    val batch = 128
    val stack = Layers[b.type](w, c, batch)
    val walk = LayerPass[b.type](stack, c, file, batch, n.max(batch), None)
    val ctx = (n + steps).max(256)
    val trialRows = if benchPlan then Transformer.DefaultBatch else batch
    b.calibrate(w.blocks.toSeq.map(_.batched.map(_ -> (4 * trialRows))) :+ Seq(w.output -> 1))
    b.calibrateAttention(c.attentionShapes, ctx, trialRows)
    val cache = b.kvCache(KvLayout.windowed(ctx, c.kvWidths.toIndexedSeq, c.attention.map(_.window).toIndexedSeq)(_ => batch))
    val placement = b.prefetchAtLoad(0L)
    placement.foreach(load => println(s"${b.name}, $n prompt rows, ${b.kvChoice.format.id} KV, ${load.line(ctx)}"))
    if sys.env.get("SCALLAMA_TEST_PLAN").contains("1") then b.describe.foreach(println)
    val x = b.alloc(n * c.dim)
    val last = b.alloc(c.dim)
    val logits = b.alloc(c.vocabSize)
    def pass(ids: Array[Int], pos: Int): Step = b.expertPass(ids.length == 1) {
      val rows = ids.length
      val in = new Array[Float](rows * c.dim)
      ids.indices.foreach(i => w.embed(ids(i), in, i * c.dim))
      b.prepareKvAppend(cache, pos, pos + rows)
      val run = walk.Run(cache, None, Span(0, rows, pos), None, None, None)
      val offset = (rows - 1) * c.dim
      val states = Vector.fill(c.layers)(new Array[Float](c.dim))
      walk(x, in, rows, Seq(run), false, at => Some(ids(at)), _ => None, Some(layer => b.read(x, offset, states(layer))))
      b.copy(x, offset, last, 0, c.dim)
      b.rmsNorm(last, w.outNorm.get, 1, c.dim, c.normEps, last)
      stack.multiply(last, 1, c.dim)(w.output -> logits)
      if c.logitScale != 1f then b.scale(logits, 1f / c.logitScale, c.vocabSize)
      c.logitSoftCap.foreach(b.softCap(logits, _, c.vocabSize))
      val scores = new Array[Float](c.vocabSize)
      b.read(logits, 0, scores)
      Step(scores, states)
    }
    try (0 until steps - 1).foldLeft(Vector(pass(prompt, 0))) { (seen, i) =>
      seen :+ pass(Array(follow.lift(i).getOrElse(seen.last.winner)), n + i)
    } finally b.releaseKv(cache)

  /** Score fixed token IDs without the tokenizer or a chat template.
    * The independent reference uses the same checkpoint and IDs.
    */
  private[scallama] def firstLogits(file: GgufFile, prompt: Array[Int], cuda: Boolean): Array[Float] =
    val backend = if cuda then CudaBackend(exact = true) else Host(file, Operands.Reference, prompt.length)
    Using.resource(backend)(replay(_, file, prompt, Seq.empty, 1).head.logits)

  def main(args: Array[String]): Unit =
    require(args.length >= 4, "MoePrecision MODEL capital|code|arithmetic|tool|short|medium|non_ascii STEPS card-pair|card|experts|experts256|halfkv|fast|jitter-SEED|fast-jitter-SEED ...")
    val Array(model, probe, count, modes*) = args.runtimeChecked
    compare(model, probe, count.toInt, modes.toSeq): Unit

  def compare(model: String, probe: String, steps: Int, modes: Seq[String]): Seq[PredictionDifference] =
    require(steps > 0)
    Using.resource(GgufFile.open(ModelStore.resolve(model).fold(msg => throw IllegalArgumentException(msg), identity))) { file =>
      val fixtures = Path.of("tools/measure/fixtures")
      val standard = PredictionDifference.prompts
      val fixture = ujson.read(Files.readString(fixtures.resolve("gpt-oss-20b-cpu.json")))("cases").arr.find(_("case").str == probe)
      require(fixture.isDefined || standard.contains(probe), s"unknown prompt $probe")
      val arch = ModelConfig.fromGguf(file).architecture
      val oss = arch == Architecture.GptOss
      require(standard.contains(probe) || oss || arch == Architecture.Qwen3Moe, "use a raw verifier prompt for the dense controls")
      def ids(key: String) = fixture.get(key).arr.map(_.num.toInt).toArray
      val prompt = if standard.contains(probe) then
        val tok = Tokenizer.fromGguf(file)
        tok.bos.toArray ++ tok.encode(standard(probe))
      else if oss then ids("prompt_ids") else
        val tok = Tokenizer.fromGguf(file)
        val tpl = ChatTemplate.select("qwen3moe", tok.specialToken(_).isDefined, ModelStore.chatTemplate(model, file))
        val encoder = PromptEncoder(model, tok, tpl, None, None, false, 0)
        val input = GptOssComparison.cases.find(_._1 == probe).get._2
        encoder.encode(input).toOption.get.inputs.map(_.fold(identity)((_, _) => throw IllegalArgumentException("requires text")))
      val forced = if oss && fixture.isDefined then ids("scallama_ids").toIndexedSeq else Seq.empty
      val ref = Using.resource(Host(file, Operands.Reference, prompt.length))(replay(_, file, prompt, forced, steps))
      val prefix = ref.indices.map(i => forced.lift(i).getOrElse(ref(i).winner))
      def report(mode: String, left: Seq[Step], right: Seq[Step]): Seq[PredictionDifference] =
        val diffs = left.zip(right).map { (a, b) => PredictionDifference(a.logits, b.logits) }
        for (((a, b), diff), i) <- left.zip(right).zip(diffs).zipWithIndex do
          val errs = a.layers.zip(b.layers).map { (x, y) =>
            math.sqrt(x.indices.iterator.map(j => math.pow(x(j).toDouble - y(j), 2)).sum / x.iterator.map(v => v.toDouble * v).sum)
          }
          println(f"$model $probe ${i+1} $mode top=${a.winner}/${b.winner} gap=${diff.gap}%.5f KL=${diff.kl}%.8g residualL2=" +
            errs.map(v => f"$v%.6g").mkString(","))
        println(PredictionDifference.report(s"$model $probe $mode", diffs))
        diffs
      def run(b: Backend) = Using.resource(b)(replay(_, file, prompt, prefix, steps))
      def fastCard = CudaBackend(model = Option.when(benchPlan)(file.tensors.values.mkString("\n")),
        kvCacheType = sys.env.get("SCALLAMA_TEST_KV_CACHE").fold(KvCacheType.Auto)(s =>
          KvCacheType.parse(s).fold(msg => throw IllegalArgumentException(msg), identity)))
      modes.flatMap {
        case "card-pair" =>
          val exact = run(CudaBackend(exact = true))
          val fast = run(fastCard)
          report("exact-card", ref, exact)
          report("fast-vs-exact-card", exact, fast)
          report("card", ref, fast)
        case mode =>
          val backend = mode match
            case "card" => fastCard
            case "experts" => Host(file, Operands.Experts, prompt.length)
            case "experts256" => Host(file, Operands.Experts256, prompt.length)
            case "halfkv" => Host(file, Operands.HalfKv, prompt.length)
            case "fast" => Host(file, Operands.Fast, prompt.length)
            case s"fast-jitter-$seed" => Host(file, Operands.Fast, prompt.length, Some(seed.toLong))
            case s"jitter-$seed" => Host(file, Operands.Reference, prompt.length, Some(seed.toLong))
            case _ => throw IllegalArgumentException(mode)
          report(mode, ref, run(backend))
      }
    }
