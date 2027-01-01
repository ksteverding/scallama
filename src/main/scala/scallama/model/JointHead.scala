package scallama.model

import scallama.Sizes
import scallama.{dot, loop, softmax, sumOf, addScaled}
import scallama.backend.{Activation, Backend}
import scallama.gguf.{Dequant, GgufFile, TensorInfo}
import java.util.stream.IntStream

/** A segment of a prompt, from `start` up to `end`. */
final case class WordRange(start: Int, end: Int)

/** A question in the prompt of a model that decides all questions together. Its kind is the
  * number the head uses for that kind (yes or no, choice, scale), and `words` is where its
  * words are.
  */
final case class Asked(kind: Int, words: WordRange)

/** An option of question `question` and where it is written. */
final case class Offered(question: Int, words: WordRange)

/** The decision head of Clef: it turns the model's states over one prompt that holds every
  * question and option into one score per option. Options and questions become vectors: the
  * mean of the states over their words, and for options also the mean of the output embeddings
  * of their tokens. Options read the prompt. Questions read their options, each other and the
  * prompt. An option is scored against its question.
  *
  * The products with weights run on the backend. What lies between them is a handful of
  * vectors, and is computed here.
  */
private[model] final class JointHead[B <: Backend & Singleton](val backend: B, gguf: GgufFile, config: ModelConfig, maxBatch: Int):
  import config.{dim, layerNormEps as eps}

  private def tensor(name: String, dims: Int*): TensorInfo =
    val t = gguf.tensor(name)
    require(dims.forall(_ > 0) && t.shape.sameElements(dims), s"$name has shape ${t.shape.mkString("×")}, expected ${dims.mkString("×")}")
    t

  private def host(name: String, dims: Int*): Array[Float] = Dequant.all(tensor(name, dims*))

  private val width   = gguf.tensor("decision.proj_memory.weight").rows
  private val heads   = gguf[Int](s"${config.architecture.id}.decision.head_count")
  private val routing = gguf[Int](s"${config.architecture.id}.decision.routing_block_count")
  private val joint   = gguf[Int](s"${config.architecture.id}.decision.block_count")

  require(maxBatch > 0 && width > 0 && heads > 0 && width % heads == 0, s"invalid Clef batch $maxBatch, width $width or head count $heads")
  private val blockCount = gguf.tensors.keysIterator.count(n => n.startsWith("dec.blk.") && n.endsWith(".ffn_up.weight"))
  require(routing >= 0 && joint >= 0 && routing.toLong + joint == blockCount,
    s"Clef declares $routing routing and $joint joint blocks for $blockCount feed-forward blocks")
  private val kindCount = 3

  /** A norm that subtracts the mean, with a gain and a shift. */
  private final class Norm(name: String, size: Int = width):
    private val (gain, shift) = (host(s"$name.weight", size), host(s"$name.bias", size))
    /** Every row of `rows` normalized, in a new array. */
    def apply(rows: Array[Float]): Array[Float] =
      val out = new Array[Float](rows.length)
      loop(rows.length / size)(r => one(rows, r * size, out))
      out

    private def one(rows: Array[Float], at: Int, out: Array[Float]): Unit =
      val mean     = sumOf(size)(i => rows(at + i).toDouble) / size
      val variance = sumOf(size)(i => (rows(at + i) - mean) * (rows(at + i) - mean)) / size
      val scale    = 1.0 / Math.sqrt(variance + eps)
      loop(size)(i => out(at + i) = ((rows(at + i) - mean) * scale * gain(i) + shift(i)).toFloat)

  /** A projection on the device, with its bias if it has one. */
  private final class Linear(name: String, cols: Int = width, val out: Int = width, bias: Boolean = true):
    val matrix = tensor(s"$name.weight", out, cols)
    private val shift = Option.when(bias)(host(s"$name.bias", out))
    def apply(rows: Array[Float]): Array[Float] =
      require(rows.length % cols == 0, s"$name needs complete rows of $cols inputs")
      val n = rows.length / cols
      // As many rows at a time as the backend takes in a batch.
      val made = (0 until n by maxBatch).toArray.flatMap { first =>
        val count = Math.min(maxBatch, n - first)
        val part  = new Array[Float](Sizes.elements(count, out))
        backend.write(in, if first == 0 && count == n then rows else rows.slice(first * cols, (first + count) * cols), count * cols)
        backend.matmul(in, count)(weights(this) -> result)
        backend.read(result, 0, part)
        part
      }
      shift.foreach(shifted(made, _))
      made

    private def shifted(rows: Array[Float], by: Array[Float]): Unit = loop(rows.length)(i => rows(i) += by(i % out))

  private final class Attention(prefix: String):
    private val (q, k, v, o) = (Linear(s"${prefix}_q"), Linear(s"${prefix}_k"), Linear(s"${prefix}_v"), Linear(s"${prefix}_o"))
    val linears = Seq(q, k, v, o)
    /** What the rows of `queries` take from the rows of `seen`: from all of them, with no positional encoding. */
    def apply(queries: Array[Float], seen: Array[Float]): Array[Float] =
      val (qs, ks, vs)  = (q(queries), k(seen), v(seen))
      val (nq, nk, per) = (queries.length / width, seen.length / width, width / heads)
      val taken         = new Array[Float](Sizes.elements(nq, width))
      // A head of a query writes its own part of `taken` and nothing else: all cores take part.
      IntStream.range(0, nq * heads).parallel().forEach(unit => head(qs, ks, vs, taken, unit / heads, unit % heads, nk, per))
      o(taken)

    /** What head `h` of query `i` takes from the `nk` rows seen. */
    private def head(qs: Array[Float], ks: Array[Float], vs: Array[Float], taken: Array[Float], i: Int, h: Int, nk: Int, per: Int): Unit =
      val at     = i * width + h * per
      val shares = new Array[Double](nk)
      loop(nk)(j => shares(j) = dot(qs, at, ks, j * width + h * per, per) / Math.sqrt(per))
      softmax(shares)
      loop(nk)(j => addScaled(vs, j * width + h * per, shares(j), taken, at, per))

  /** A block of the head. The first `routing` blocks let the options read the prompt. The
    * rest let the questions read each other and the prompt.
    */
  private final class Block(i: Int):
    private val prefix  = s"dec.blk.$i"
    val crossNorm       = Norm(s"$prefix.cross_attn_norm")
    val cross           = Attention(s"$prefix.cross_attn")
    val seenNorm        = Option.when(i < routing)(Norm(s"$prefix.cross_attn_norm_kv"))
    val own             = Option.when(i >= routing)((Norm(s"$prefix.attn_norm"), Attention(s"$prefix.attn")))
    private val ffnNorm = Norm(s"$prefix.ffn_norm")
    private val up = Linear(s"$prefix.ffn_up", out = gguf.tensor(s"$prefix.ffn_up.weight").rows)
    private val down = Linear(s"$prefix.ffn_down", cols = up.out)
    val linears = cross.linears ++ own.toSeq.flatMap(_._2.linears) ++ Seq(up, down)
    def feedForward(rows: Array[Float]): Array[Float] = down(up(ffnNorm(rows)).map(v => Activation.geluErf(v).toFloat))

  private val blocks = IndexedSeq.tabulate(blockCount)(Block(_))
  private val hiddenNorm = Norm("decision.hidden_norm", dim)
  private val summaryNorm = Norm("decision.option_summary_norm")
  private val fieldNorm = Norm("decision.field_norm")
  private val optionNorm = Norm("decision.option_norm")
  private def projection(name: String) = Linear(s"decision.proj_$name", cols = dim, bias = false)
  private val ofQuestion = projection("question")
  private val ofOptionQuestion = projection("option_question")
  private val ofGlobal = projection("global")
  private val ofContext = projection("option_context")
  private val ofLexical = projection("option_lexical")
  private val ofMemory = projection("memory")
  private val kinds     = host("token_types.weight", kindCount, width)
  private val scales    = host("decision.scales", 3)
  require(scales.forall(_.isFinite), "Clef score scales must be finite")
  private val scorer    = Linear("decision.scorer", Math.multiplyExact(4, width), gguf.tensor("decision.scorer.weight").rows)
  private val scorerWeight = host("decision.scorer_out.weight", scorer.out)
  private val scorerBias = host("decision.scorer_out.bias", 1)(0)
  private val lexicon   = gguf.tensorOpt("output.weight").getOrElse(gguf.tensor("token_embd.weight"))

  require(lexicon.shape.sameElements(Seq(config.vocabSize, dim)), s"invalid Clef lexicon ${lexicon.name}")
  private val linears = Seq(ofQuestion, ofOptionQuestion, ofGlobal, ofContext, ofLexical, ofMemory, scorer) ++ blocks.flatMap(_.linears)
  private val in     = backend.alloc(Math.multiplyExact(maxBatch, linears.map(_.matrix.cols).max))
  private val result = backend.alloc(Math.multiplyExact(maxBatch, linears.map(_.out).max))
  private val weights: Map[Linear, backend.Weight] = linears.map(l => l -> backend.weight(l.matrix)).toMap

  private def add(a: Array[Float], b: Array[Float]): Array[Float] =
    val sum = new Array[Float](a.length)
    loop(a.length)(i => sum(i) = a(i) + b(i))
    sum

  /** One row of `rows`, at index `r`, with `size` values. */
  private def row(rows: Array[Float], r: Int, size: Int): Array[Float] = rows.slice(r * size, (r + 1) * size)

  /** The mean of the rows of the tokens in `words`. Each row has `size` values. */
  private def mean(rows: Array[Float], size: Int, words: WordRange): Array[Float] =
    val sum = new Array[Float](size)
    for t <- words.start until words.end do addScaled(rows, t * size, 1.0 / (words.end - words.start), sum, 0, size)
    sum

  /** The vector divided by its length, to make a unit vector. */
  private def unit(v: Array[Float]): Array[Float] =
    val length = Math.max(Math.sqrt(dot(v, 0, v, 0, v.length)), 1e-12)
    v.map(x => (x / length).toFloat)

  private def validate(tokens: Array[Int], questions: Seq[Asked], options: Seq[Offered]): Unit =
    def inPrompt(span: WordRange) = span.start >= 0 && span.start < span.end && span.end <= tokens.length
    require(tokens.nonEmpty && tokens.forall(id => id >= 0 && id < config.vocabSize), "Clef needs a nonempty prompt of vocabulary tokens")
    require(questions.nonEmpty && questions.forall(q => q.kind >= 0 && q.kind < kindCount && inPrompt(q.words)),
      "Clef needs questions with known kinds and nonempty spans within the prompt")
    require(options.forall(o => questions.indices.contains(o.question) && inPrompt(o.words)), "invalid Clef option owner or span")
    require(options.iterator.map(_.question).toSet.size == questions.size, "every Clef question needs an option")

  /** The score of every option, in their order, from the model's final states at the tokens
    * of the prompt. The prompt is checked before the states are requested. So on invalid input
    * a caller can rewind and read its session without losing the history.
    */
  def scores(states: => Array[Float], tokens: Array[Int], questions: Seq[Asked], options: Seq[Offered]): Seq[Double] =
    validate(tokens, questions, options)
    val n = tokens.length
    val rows = states
    require(rows.length == n.toLong * dim, "Clef needs one hidden state per token")
    val hidden = hiddenNorm(rows)
    val prompt = ofMemory(hidden)

    val last     = row(hidden, n - 1, dim)
    val asked    = questions.toArray.flatMap(q => mean(hidden, dim, q.words))
    val contexts = options.toArray.flatMap(o => mean(hidden, dim, o.words))
    val lexical  = embedded(tokens, options)
    val owner    = options.map(_.question)
    // One vector per option, which then reads the prompt.
    val byQuestion = ofOptionQuestion(asked)
    val read = optionsReadPrompt(add(add(ofContext(contexts), ofLexical(lexical)), owner.toArray.flatMap(row(byQuestion, _, width))), prompt)
    val fields = questionsRead(prompt, ofQuestion(asked), ofGlobal(last), questions, read, owner)

    // An option against its question: what its tokens say on their own, how its vector's
    // direction compares with the question's, and what a small network makes of the two.
    val finished = optionNorm(read)
    val features = options.indices.toArray.flatMap { o =>
      val (field, option) = (row(fields, owner(o), width), row(finished, o, width))
      field ++ option ++ field.lazyZip(option).map(_ * _) ++ field.lazyZip(option).map((f, v) => Math.abs(f - v))
    }
    val inner = scorer(features)
    options.indices.map { o =>
      val anchor   = unit(add(row(asked, owner(o), dim), last))
      val wordsSay = unit(row(lexical, o, dim))
      val prior    = dot(wordsSay, 0, anchor, 0, dim)
      val cosine   = dot(unit(row(fields, owner(o), width)), 0, unit(row(finished, o, width)), 0, width)
      val residual = dot(row(inner, o, scorer.out).map(v => Activation.geluErf(v).toFloat), 0, scorerWeight, 0, scorer.out) + scorerBias
      prior * scales(0) + (cosine * scales(1) + residual) * scales(2)
    }

  /** The mean of the vocabulary embeddings of each option's tokens. */
  private def embedded(tokens: Array[Int], options: Seq[Offered]): Array[Float] =
    val embedding = new Array[Float](dim)
    options.toArray.flatMap { o =>
      val sum = new Array[Float](dim)
      for t <- o.words.start until o.words.end do
        Dequant.row(lexicon, tokens(t), embedding)
        addScaled(embedding, 0, 1.0 / (o.words.end - o.words.start), sum, 0, dim)
      sum
    }

  private def optionsReadPrompt(options: Array[Float], prompt: Array[Float]): Array[Float] =
    blocks.take(routing).foldLeft(options) { (vectors, block) =>
      val took = add(vectors, block.cross(block.crossNorm(vectors), block.seenNorm.fold(prompt)(_(prompt))))
      add(took, block.feedForward(took))
    }

  /** One vector per question, after the questions have read each other and the prompt. It starts
    * as the sum of the question's words, a summary of its options weighted by how well they fit
    * it, the end of the prompt, and its kind.
    *
    * @param worded a row for the words of each question
    * @param global the end of the prompt
    * @param read   a row for each option
    * @param owner  the question of each option
    */
  private def questionsRead(prompt: Array[Float], worded: Array[Float], global: Array[Float], questions: Seq[Asked], read: Array[Float],
      owner: Seq[Int]): Array[Float] =
    val summaries = questions.indices.toArray.flatMap { q =>
      val mine    = owner.indices.filter(owner(_) == q)
      val shares  = mine.map(o => dot(read, o * width, worded, q * width, width) / Math.sqrt(width)).toArray
      softmax(shares)
      val summary = new Array[Float](width)
      for (o, share) <- mine.zip(shares) do addScaled(read, o * width, share, summary, 0, width)
      summary
    }
    val summarized = summaryNorm(summaries)
    val fields0 = add(worded, summarized)
    for (q, i) <- questions.zipWithIndex do
      addScaled(global, 0, 1.0, fields0, i * width, width)
      addScaled(kinds, q.kind * width, 1.0, fields0, i * width, width)
    fieldNorm(blocks.drop(routing).foldLeft(fields0) { (vectors, block) =>
      val among = block.own.fold(vectors) { (norm, attention) =>
        val normed = norm(vectors)
        add(vectors, attention(normed, normed))
      }
      val took = add(among, block.cross(block.crossNorm(among), prompt))
      add(took, block.feedForward(took))
    })
