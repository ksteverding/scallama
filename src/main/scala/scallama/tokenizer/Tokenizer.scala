// The pre-tokenizer patterns and per-family rules follow llama.cpp (MIT License); see NOTICE.
package scallama.tokenizer

import scallama.gguf.GgufFile
import java.io.ByteArrayOutputStream
import java.nio.charset.StandardCharsets.UTF_8
import java.text.Normalizer
import java.util.regex.Pattern
import scala.collection.mutable

/** The tokenizer and special-token conventions of a GGUF vocabulary.
  *
  * The "gpt2" model stores entries in GPT-2 byte encoding, where every byte is one printable
  * character. It splits text into words before merging. The "gemma4" model stores plain
  * text with `▁` for a space. It merges whole lines, and encodes characters outside the
  * vocabulary as byte tokens or the unknown ID. The "llama" model (SentencePiece, used by
  * Gemma 3) has the same kind of entries but no merge rules. Every entry has a score. Of all
  * pairs of neighbours that form an entry, the pair with the highest score joins first. BERT
  * chooses the longest WordPiece at each position. The "t5" unigram vocabulary used by
  * BGE-M3 applies its saved normalization table, then scores whole segmentations. In all of
  * them, special tokens are literal text.
  */
final class Tokenizer private (
    vocab: IArray[String],
    special: IArray[Boolean],
    literalBlanks: Set[Int],
    mergeRank: mutable.HashMap[String, Int],
    scheme: Scheme,
    byteTokens: Map[Int, Byte],
    val eos: Int,
    val eosKey: String,
    val eosUsed: Boolean,
    val endTokens: Set[Int],
    val bos: Option[Int],
    val bosKey: Option[String],
    val closing: Option[Int],
    val closingKey: Option[String],
    val unknown: Option[Int],
):
  import Tokenizer.*

  val vocabSize: Int = vocab.length

  /** The ordinary entries by their text. Where several share a text, the last one counts. */
  private val tokenId: mutable.HashMap[String, Int] =
    mutable.HashMap.from(vocab.indices.iterator.filterNot(special(_)).map(i => vocab(i) -> i))

  /** The entries by their text, for the scheme that joins by score; special ones only with `includeSpecial`. */
  private def scoredEntries(includeSpecial: Boolean): mutable.HashMap[String, Int] =
    val m = emptyIndex(vocab.length)
    vocab.indices.iterator.filter(i => includeSpecial || !special(i)).foreach(i => m.getOrElseUpdate(vocab(i), i))
    m

  private lazy val longest = vocab.iterator.map(_.length).max
  private lazy val allTokens = scoredEntries(includeSpecial = true)
  private lazy val ordinaryScored = scoredEntries(includeSpecial = false)

  private val specialId: Map[String, Int] =
    vocab.indices.iterator.filter(special(_)).map(i => vocab(i) -> i).toMap

  private val specialPattern: Option[Literals] =
    val texts = specialId.keysIterator.filter(_.nonEmpty).toSeq
    Option.when(texts.nonEmpty)(Literals(texts))

  /** In some vocabularies, blank user-defined entries encode ordinary whitespace. Even if
    * several special entries share a spelling, use the selected ID.
    */
  private val blankPattern: Option[Literals] =
    val blanks = specialId.collect { case (text, id) if literalBlanks(id) => text }.toSeq.filter(_.nonEmpty)
    Option.when(blanks.nonEmpty)(Literals(blanks))

  /** The tokens of text where no special entry is recognized except the blank ones. */
  private def literal(text: String): Iterator[Int] = blankPattern match
    case None          => plain(text, includeSpecial = false)
    case Some(pattern) => split(pattern, text).flatMap(piece => if piece.matched then Iterator.single(specialId(piece.text)) else plain(piece.text, includeSpecial = false))

  /** Raw bytes of every token. A token may hold only part of a multi-byte character. */
  private val tokenBytes: IArray[Array[Byte]] = IArray.tabulate(vocab.length) { i =>
    if special(i) then vocab(i).getBytes(UTF_8)
    else
      scheme match
        case _: Scheme.ByteLevel => vocab(i).map(c => charToByte(c)).toArray
        case _: Scheme.Pieces => vocab(i).replace(EscapedSpace, ' ').getBytes(UTF_8)
        case Scheme.Metaspace | _: Scheme.Scored =>
          byteTokens.get(i).fold(vocab(i).replace(EscapedSpace, ' ').getBytes(UTF_8))(Array(_))
  }

  def isSpecial(token: Int): Boolean = special(token)
  private[scallama] def span(id: Int, until: Int): SpecialToken = SpecialToken(id, until - vocab(id).length, until)
  /** A copy of the token's bytes that the caller owns. */
  def bytes(token: Int): Array[Byte] = tokenBytes(token).clone()
  private[scallama] def rawBytes(token: Int): Array[Byte] = tokenBytes(token)
  def specialToken(text: String): Option[Int] = specialId.get(text)
  private[scallama] def containsControl(text: String): Boolean = specialPattern.exists(_.find(text, 0).isDefined)
  private[tokenizer] def unprefixedSentencePiece: Boolean = PartialFunction.cond(scheme) { case Scheme.Scored(_, false) => true }
  private[scallama] def usesNfc: Boolean = PartialFunction.cond(scheme) { case level: Scheme.ByteLevel => level.nfc }

  /** The vocabulary entry with exactly this text, special or not. */
  def entry(text: String): Option[Int] = specialId.get(text).orElse(tokenId.get(text))

  /** Encodes text. With `parseSpecial`, special-token text like `<|im_end|>` maps to its ID. */
  def encode(text: String, parseSpecial: Boolean = true): Array[Int] =
    scallama.WorkScope.check()
    specialPattern.filter(_ => parseSpecial) match
      case None => (if parseSpecial then plain(text) else literal(text)).toArray
      case Some(pattern) =>
        split(pattern, text).flatMap { piece =>
          if piece.matched then Iterator.single(specialId(piece.text)) else plain(piece.text)
        }.toArray

  /** Finds the vocabulary's special tokens only in contiguous template text. It keeps the
    * ordinary text between two real special tokens as one run, so BPE and SentencePiece see
    * the same word boundaries across interpolations as in a flat prompt.
    */
  def encode(prompt: PromptText): Array[Int] =
    scallama.WorkScope.check()
    val ids = Array.newBuilder[Int]
    val ordinary = new StringBuilder
    val template = new StringBuilder
    def flushWords(): Unit =
      ids ++= literal(ordinary.result())
      ordinary.clear()
    def flushTemplate(): Unit =
      if template.nonEmpty then
        val text = template.result()
        specialPattern match
          case None => ordinary ++= text
          case Some(pattern) => split(pattern, text).foreach { part =>
            if part.matched then
              flushWords()
              ids += specialId(part.text)
            else ordinary ++= part.text
          }
        template.clear()
    prompt.parts.foreach {
      case PromptPart.Template(value) => template ++= value
      case PromptPart.Caller(value) =>
        flushTemplate()
        ordinary ++= value
      case PromptPart.MediaSlot => throw IllegalArgumentException("media needs to be placed before tokenization")
    }
    flushTemplate()
    flushWords()
    ids.result()

  /** The BERT and unigram encoders recognize named pieces of their vocabulary, such as
    * [MASK]. A decoder-family embedding model keeps chat control tokens as literal text.
    * The embedding request adds framing after it has applied the context limit.
    */
  private[scallama] def embeddingBody(text: String): Array[Int] = scheme match
    case _: Scheme.Pieces => encode(text)
    case _ => encode(text, parseSpecial = false)

  def decode(tokens: IterableOnce[Int], skipSpecial: Boolean = false): String =
    val bytes = new ByteArrayOutputStream()
    tokens.iterator.filterNot(skipSpecial && special(_)).foreach(token => bytes.write(tokenBytes(token)))
    bytes.toString(UTF_8)

  /** The tokens of a segment of ordinary text. With `includeSpecial`, the scheme that joins
    * by score may form special entries too.
    */
  private def plain(text: String, includeSpecial: Boolean = true): Iterator[Int] = scheme match
    case Scheme.Pieces(encoder) => encoder(text, tokenId.get, longest)
    case Scheme.ByteLevel(preTokenizers, wholeWords, groupNumbers, byteDigits, nfc) =>
      val input = if nfc then Normalizer.normalize(text, Normalizer.Form.NFC) else text
      // Each pattern splits the segments that the previous pattern left, into matches and gaps.
      val parts = preTokenizers.foldLeft(Iterator.single(input))((parts, pattern) => parts.flatMap(split(pattern, _).map(_.text)))
      val words = if groupNumbers then parts.flatMap(numberGroups) else parts
      val spelled = words.map(word => String(word.getBytes(UTF_8).map(b => byteToChar(b & 0xff))))
      (if byteDigits then spelled.flatMap(split(Digit, _).map(_.text)) else spelled).flatMap { encoded =>
        tokenId.get(encoded).filter(_ => wholeWords) match
          case Some(id) => Iterator.single(id)
          // For a symbol outside the vocabulary, the characters that are entries are kept, and the others are dropped.
          case None => merged(encoded.map(_.toString).toVector).flatMap(symbol => tokenId.get(symbol).map(Seq(_)).getOrElse(symbol.flatMap(c => tokenId.get(c.toString))))
      }
    case Scheme.Metaspace =>
      split(LinePattern, text.replace(' ', EscapedSpace)).flatMap { line =>
        // A run of newlines that is a token is taken whole; the merge rules would split it.
        tokenId.get(line.text).filter(_ => line.text.startsWith("\n")) match
          case Some(id) => Iterator.single(id)
          case None     => merged(characters(line.text)).flatMap(symbol => tokenId.get(symbol).map(Seq(_)).getOrElse(asBytes(symbol)))
      }
    // With a space prefix, every segment of text counts as starting a word, as in
    // SentencePiece. A space is put in front, even in front of one that is already there.
    case Scheme.Scored(scores, spacePrefix) =>
      if text.isEmpty then Iterator.empty else joinedByScore((if spacePrefix then " " + text else text).replace(' ', EscapedSpace), scores, if includeSpecial then allTokens else ordinaryScored)

  private val byteIds = byteTokens.toSeq.sortBy((id, _) => id).iterator.map(_.swap).toMap

  private[scallama] def requireByteFallback(): Unit = scheme match
    case Scheme.Metaspace | _: Scheme.Scored =>
      require(byteIds.size == 256 || unknown.nonEmpty, "the tokenizer needs all 256 byte tokens or tokenizer.ggml.unknown_token_id")
    case _ => ()

  /** Each UTF-8 byte maps to its byte token, or the unknown ID if it has none. */
  private def asBytes(text: String): Seq[Int] = text.getBytes(UTF_8).toSeq.map { b =>
    byteIds.get(b).orElse(unknown).getOrElse(throw IllegalArgumentException(f"missing byte token <0x${b & 0xff}%02X> and tokenizer.ggml.unknown_token_id"))
  }

  /** Applies the merge rules to the symbols of a word or a line. While two neighbours form
    * a pair that has a rule, it joins the pair with the earliest rule. On a tie, it joins
    * the leftmost pair.
    */
  private def merged(symbols: Vector[String]): Iterator[String] =
    joined(symbols)((left, right) => mergeRank.get(s"$left $right").map(-_.toDouble))

  /** Starts from single characters and joins neighbours whose joined text is a vocabulary
    * entry. It joins the pair with the highest score first, and the leftmost pair on a tie.
    * A remaining symbol that is not an entry is written as bytes.
    */
  private def joinedByScore(text: String, scores: IArray[Float], entries: mutable.HashMap[String, Int]): Iterator[Int] =
    joined(characters(text))((left, right) => entries.get(left + right).map(scores(_).toDouble))
      .flatMap(symbol => entries.get(symbol).map(Seq(_)).getOrElse(asBytes(symbol)))

  /** Keeps joining the two neighbours of `symbols` that `worth` rates highest, and joins
    * the leftmost pair on a tie. It stops when no two neighbours are worth joining.
    *
    * It runs over a whole line or text at once, so it is written for long inputs. The symbols
    * form a linked list in arrays, and a queue holds the candidate pairs. A candidate can be
    * out of date when it is taken out of the queue; its recorded length shows that.
    * Checking all neighbours again after every join, as the merge rules once did, took 48
    * seconds for a line of 80,000 characters.
    */
  private def joined(symbols: Vector[String])(worth: (String, String) => Option[Double]): Iterator[String] =
    final case class Candidate(worth: Double, left: Int, right: Int, length: Int)
    given Ordering[Candidate] = Ordering.by(c => (c.worth, -c.left))

    val parts  = symbols.toArray
    val n      = parts.length
    val alive  = Array.fill(n)(true)
    val before = Array.tabulate(n)(_ - 1)
    val after  = Array.tabulate(n)(i => if i + 1 < n then i + 1 else -1)
    val queue  = mutable.PriorityQueue.empty[Candidate]
    def offer(left: Int, right: Int): Unit =
      if left >= 0 && right >= 0 then
        worth(parts(left), parts(right)).foreach(rated => queue.enqueue(Candidate(rated, left, right, parts(left).length + parts(right).length)))
    (0 until n - 1).foreach(i => offer(i, i + 1))
    while queue.nonEmpty do
      val Candidate(_, left, right, length) = queue.dequeue()
      if alive(left) && alive(right) && parts(left).length + parts(right).length == length then
        parts(left) = parts(left) + parts(right)
        alive(right) = false
        after(left) = after(right)
        if after(right) >= 0 then before(after(right)) = left
        offer(before(left), left)
        offer(left, after(left))
    Iterator.iterate(if n > 0 then 0 else -1)(after).takeWhile(_ >= 0).map(parts)

/** An encoder vocabulary segments normalized text using its own word-piece rules. */
private[tokenizer] trait PieceTokenizer:
  def apply(text: String, lookup: String => Option[Int], longest: Int): Iterator[Int]

/** How text maps to the vocabulary entries. */
private enum Scheme:
  case Pieces(encoder: PieceTokenizer)

  /** GPT-2 byte encoding after the pre-tokenizer's patterns. Each pattern cuts what the one
    * before it left. `wholeWords` takes a pre-tokenized word that is itself a token as it
    * is. `byteDigits` cuts single digits off after the encoding. The bytes B2, B3, B9 and BC
    * to BE are spelled ², ³, ¹, ¼, ½ and ¾. They count as digits, whichever character they
    * belong to.
    */
  case ByteLevel(preTokenizers: Seq[Pattern], wholeWords: Boolean, groupNumbers: Boolean, byteDigits: Boolean, nfc: Boolean)

  /** Plain-text vocabulary with escaped spaces and single-byte fallbacks. */
  case Metaspace

  /** The same kind of vocabulary, joined by entry scores instead of merge rules.
    * `spacePrefix` says whether a space is put in front of the text before it is split.
    */
  case Scored(scores: IArray[Float], spacePrefix: Boolean)

object Tokenizer:
  private val TypeControl     = 3
  private val TypeUserDefined = 4
  private val TypeByte        = 6

  private val EscapedSpace = '\u2581'

  // Leave room for every token or merge before filling the index. The capacity and load
  // factor are chosen, not measured.
  private def emptyIndex(entries: Int): mutable.HashMap[String, Int] =
    new mutable.HashMap[String, Int](entries * 2, 0.75)

  /** A segment of text: one that a pattern matched, or what lies between two matches. */
  private final case class TextPart(text: String, matched: Boolean)

  /** `text` cut at the matches of `pattern`, in order, without empty segments. */
  private def split(pattern: Pattern, text: String): Iterator[TextPart] =
    val matcher = pattern.matcher(text)
    stretches(text, Iterator.continually(matcher).takeWhile(_.find()).map(m => (m.start, m.end)))

  /** `text` cut at the matches of `literals`, in order, without empty segments. */
  private def split(literals: Literals, text: String): Iterator[TextPart] =
    stretches(text, Iterator.unfold(0)(from => literals.find(text, from).map(found => ((found.start, found.end), found.end))))

  private def stretches(text: String, matches: Iterator[(Int, Int)]): Iterator[TextPart] =
    val cuts = matches.flatMap((start, end) => Seq(start, end))
    (Iterator.single(0) ++ cuts ++ Iterator.single(text.length)).sliding(2).zipWithIndex.collect {
      // Segments alternate: a gap, a match, a gap, ...
      case (Seq(from, until), i) if until > from => TextPart(text.substring(from, until), matched = i % 2 == 1)
    }

  /** The characters of a text, one string each; a character may take two UTF-16 code units. */
  private def characters(text: String): Vector[String] = text.codePoints().toArray.toVector.map(Character.toString)
  private val LinePattern  = Pattern.compile("[^\\n]+|\\n+")

  /** Pre-tokenizer of the "qwen2" family (also used by Qwen3). */
  private val Qwen2Pattern =
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"

  /** Pre-tokenizer of Qwen3.5: as Qwen's, with combining marks counted among the letters. */
  private val Qwen35Pattern =
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"

  /** Pre-tokenizer of Llama 3: as Qwen's, but digits are grouped in runs of up to three. */
  private val Llama3Pattern =
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"

  private val Llama3Families = Set("llama3", "llama-v3", "llama-bpe", "lfm2", "midm-2.0")
  private val MuseFamilies = Set("inkling2", "llama4")
  private val TekkenNum3 = "tekken-num3"
  private val TekkenFamilies = Set("tekken", "pixtral", TekkenNum3)

  /** NeMo's Tekken groups capital letters followed by lowercase ones. In either run there
    * can be modifier letters, uncased letters, and combining marks.
    */
  private def casedPattern(suffix: String, digits: String, punctuation: String = """ ?[^\s\p{L}\p{N}]+[\r\n/]*"""): String =
    val prefix = """[^\r\n\p{L}\p{N}]?"""
    val upper  = """[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]"""
    val lower  = """[\p{Ll}\p{Lm}\p{Lo}\p{M}]"""
    s"$prefix$upper*$lower+$suffix|$prefix$upper+$lower*$suffix|$digits|$punctuation|" + """\s*[\r\n]+|\s+(?!\S)|\s+"""

  private val TekkenPattern = casedPattern("", """\p{N}""")
  private val Numbers = Pattern.compile("""\p{N}+""")
  private val Digit   = Pattern.compile("""\p{N}""")
  private val TekkenNum3Pattern = casedPattern("", Numbers.pattern())
  private val O200kPattern = casedPattern("(?i:'(?:s|t|re|ve|m|ll|d))?", """\p{N}{1,3}""")

  /** NemoChonk's Tekken v15 groups numbers in threes from the right. It counts code points
    * once instead of looking to the end of the run for each group.
    */
  private def numberGroups(word: String): Iterator[String] =
    if word.length <= 3 || !Numbers.matcher(word).matches() then Iterator.single(word)
    else
      val first = 1 + (word.codePointCount(0, word.length) - 1) % 3
      Iterator.unfold(0) { from =>
        Option.when(from < word.length) {
          val until = word.offsetByCodePoints(from, if from == 0 then first else 3)
          (word.substring(from, until), until)
        }
      }

  /** Flint's three passes match the reference implementation's split for "flint". The first
    * cuts digits in threes from the left. The second cuts runs of CJK ideographs and kana.
    * The third cuts cased words with contractions, runs of punctuation and symbols, and
    * whitespace. The digit alternative of the last pass only meets digit runs that the first
    * pass cut, so it changes nothing.
    */
  private val FlintPatterns = Seq(
    """\p{N}{1,3}""",
    """[\x{4E00}-\x{9FA5}\x{3040}-\x{309F}\x{30A0}-\x{30FF}]+""",
    casedPattern("(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?", """\p{N}{1,3}""", """ ?[\p{P}\p{S}]+[\r\n]*"""),
  )

  /** Pre-tokenizer of GPT-2, also for "gpt2" vocabularies that name none. */
  private val Gpt2Pattern =
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+"

  /** The patterns a name in `tokenizer.ggml.pre` means, or why a file with that name is
    * refused. If text is split differently from how its vocabulary was built, a prompt
    * would be misread without an error. The names are those that files of the supported
    * families carry.
    */
  private def patternsOf(family: String): Either[String, Seq[String]] = family match
    case "qwen2" | "deepseek-r1-qwen" | "megrez" | "kormo" | "f2llmv2" => Right(Seq(Qwen2Pattern))
    // Qwen4 splits as Qwen3.5 does and keeps a word that is itself a token whole.
    case "qwen35" | "qwen4"          => Right(Seq(Qwen35Pattern))
    case "flint"                     => Right(FlintPatterns)
    // Files of Muse Glimmer name its splitter "inkling2" or "llama4"; llama.cpp gives both GPT-4o's.
    case "gpt-4o" | "kanana2" => Right(Seq(O200kPattern))
    case _ if MuseFamilies(family) => Right(Seq(O200kPattern))
    case TekkenNum3                  => Right(Seq(TekkenNum3Pattern))
    case _ if TekkenFamilies(family) => Right(Seq(TekkenPattern))
    case _ if Llama3Families(family) => Right(Seq(Llama3Pattern))
    // Phi 4's vocabulary (cl100k), Smaug's and GLM-4's: Llama 3's splitting, without its default BOS.
    // GLM-4 keeps whole vocabulary entries (`ignore_merges`).
    case "dbrx" | "smaug-bpe" | "glm4" => Right(Seq(Llama3Pattern))
    // SmolLM and EXAONE 3 cut every digit off first, so the blanks before a number stay together.
    case "smollm" | "exaone"         => Right(Seq("""\p{N}""", Gpt2Pattern))
    // Falcon 3 first cuts out runs of punctuation, with the ASCII symbols included. It cuts
    // digits off after the bytes are spelled (`byteDigits`).
    case "falcon3"                   => Right(Seq("""[\p{P}$+<=>^`|~]+""", Gpt2Pattern))
    // For Granite's "refact" llama.cpp cuts digits off first; IBM's own tokenizer does not.
    case "default" | "gpt-2" | "refact" | "granite-docling" | "mellum" | "a.x-4.0" | "trillion" | "roberta-bpe" | "pleias-rag" =>
      Right(Seq(Gpt2Pattern))
    case _ =>
      Left(s"tokenizer.ggml.pre is '$family', a way to split text that this engine does not know, so it would misread prompts (docs/models.md lists the models that were tried).")

  /** Whether the engine knows how a vocabulary of the kind `model` splits text (`tokenizer.ggml.model` and `.pre`). */
  def splits(model: String, pre: String): Boolean = model != "gpt2" || patternsOf(pre).isRight

  // GPT-2 byte encoding: printable Latin-1 bytes map to themselves, the rest to U+0100 onwards.
  private val byteToChar: Array[Char] =
    def printable(b: Int) = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)
    val others            = (0 until 256).filterNot(printable)
    Array.tabulate(256)(b => if printable(b) then b.toChar else (256 + others.indexOf(b)).toChar)

  private val charToByteMap: Map[Char, Byte] =
    byteToChar.zipWithIndex.map((c, b) => c -> b.toByte).toMap

  private def charToByte(c: Char): Byte =
    charToByteMap.getOrElse(c, throw IllegalArgumentException(f"character U+${c.toInt}%04X is not a byte-level token character"))

  private final case class NamedToken(id: Int, key: String)

  def fromGguf(gguf: GgufFile): Tokenizer = Reader(gguf).read()

  private final class Reader(gguf: GgufFile):
    private val model  = gguf[String]("tokenizer.ggml.model")
    private val tokens = gguf[IArray[String]]("tokenizer.ggml.tokens")
    private val tokenTypes =
      val types = gguf[IArray[Int]]("tokenizer.ggml.token_type")
      require(types.length >= tokens.length,
        s"tokenizer.ggml.token_type has ${types.length} entries for ${tokens.length} tokens: the vocabulary needs one type per token")
      // Some Gemma 3 repacks carry more types or scores than tokens. Entries after the last
      // token name nothing and are not read.
      types.take(tokens.length)

    private inline def specialType(i: Int): Boolean = tokenTypes(i) == TypeControl || tokenTypes(i) == TypeUserDefined

    private val ranks =
      val merges = gguf.get[IArray[String]]("tokenizer.ggml.merges").getOrElse(IArray.empty[String])
      val index  = emptyIndex(merges.length)
      merges.indices.foreach(i => index(merges(i)) = i)
      index

    private lazy val architecture = gguf.get[String]("general.architecture")

    /** The name of the way a file's vocabulary splits text. Every Mistral 3 model has a
      * Tekken vocabulary. Its files in the Ollama store call it "default" or "llama-bpe".
      */
    private val family = gguf.get[String]("tokenizer.ggml.pre").getOrElse("default") match
      case "default" | "llama-bpe" if architecture.contains("mistral3") => "tekken"
      case named => named

    private val llama3OrTekken = Llama3Families(family) || TekkenFamilies(family)
    private val unknownKey = "tokenizer.ggml.unknown_token_id"
    private lazy val requiredUnknown = gguf[Int](unknownKey)

    private def byteLevel: Scheme =
      val patterns = patternsOf(family).fold(why => throw IllegalArgumentException(why), identity)
      Scheme.ByteLevel(patterns.map(Pattern.compile(_, Pattern.UNICODE_CHARACTER_CLASS)),
        wholeWords = llama3OrTekken || family == "qwen4" || family == "glm4" || MuseFamilies(family),
        groupNumbers = family == TekkenNum3, byteDigits = family == "falcon3",
        nfc = gguf.get[Boolean]("tokenizer.ggml.normalizer.nfc").getOrElse {
          architecture.contains("qwen4exp") && gguf.get[String]("tokenizer.chat_template").exists(templates.Qwen35Format.recognizes)
        })

    private def unigram: Scheme =
      val scores = gguf[IArray[Float]]("tokenizer.ggml.scores")
      require(scores.length >= tokens.length,
        s"tokenizer.ggml.scores has ${scores.length} entries for ${tokens.length} tokens: a unigram vocabulary needs one score per token")
      val scored = scores.take(tokens.length)
      val lowest = tokens.indices.iterator.filter(tokenTypes(_) == 1).map(scored(_)).minOption
        .getOrElse(throw IllegalArgumentException("tokenizer.ggml.token_type has no normal token (type 1) for a unigram vocabulary"))
      val penalty = lowest.toDouble - 10
      val table = gguf.get[IArray[Int]]("tokenizer.ggml.precompiled_charsmap").filter(_.nonEmpty).map(data => CharsMap(data.iterator.map(_.toByte).toArray))
      Scheme.Pieces(Unigram(scored, requiredUnknown, penalty,
        prefix = gguf.get[Boolean]("tokenizer.ggml.add_space_prefix").getOrElse(false),
        mergeSpaces = gguf.get[Boolean]("tokenizer.ggml.remove_extra_whitespaces").getOrElse(false),
        normalize = text => table.fold(text)(_(text))))

    private def wordPiece: Scheme =
      val lower = gguf.get[Boolean]("tokenizer.ggml.normalizer.lowercase").getOrElse(true)
      Scheme.Pieces(WordPiece(requiredUnknown, lowercase = lower,
        stripAccents = gguf.get[Boolean]("tokenizer.ggml.normalizer.strip_accents").getOrElse(lower)))

    private def sentencePiece: Scheme =
      val scores = gguf.get[IArray[Float]]("tokenizer.ggml.scores")
        .getOrElse(throw IllegalArgumentException("tokenizer.ggml.scores is missing, where a scored vocabulary needs one score per token"))
      // Some conversions give every token the same score. One of Mixtral 8x22B also has the marks of its
      // chat format as plain text, so that no prompt could be written for it.
      require(scores.exists(_ != scores(0)) || !tokens.indices.exists(i => tokens(i) == "[INST]" && !specialType(i)),
        "tokenizer.ggml.scores has the same score for every token, and [INST] is no control token: the conversion lost both, so take another file of this model")
      // `joinedByScore` reads a score only for two neighbours that form an entry,
      // `left + right`. An entry of one character never comes from such a join. An entry
      // whose text repeats is read by its first ID. Only those scores must be present.
      val firstId = mutable.HashMap.empty[String, Int]
      tokens.indices.foreach { i =>
        if !specialType(i) then firstId.getOrElseUpdate(tokens(i), i): Unit
      }
      firstId.foreach { (text, id) =>
        require(Character.codePointCount(text, 0, text.length) <= 1 || id < scores.length,
          s"tokenizer.ggml.scores has ${scores.length} entries: the score of '$text' at $id is read when two neighbours join into it")
      }
      // SentencePiece puts a space in front of text unless the file says not to. Gemma 3
      // files say nothing and do not want a space.
      Scheme.Scored(scores.take(tokens.length), spacePrefix = gguf.get[Boolean]("tokenizer.ggml.add_space_prefix").getOrElse(!architecture.contains("gemma3")))

    private val scheme = model match
      case "gpt2"   => byteLevel
      case "t5"     => unigram
      case "bert"   => wordPiece
      case "gemma4" => Scheme.Metaspace
      case "llama"  => sentencePiece
      case other    => throw IllegalArgumentException(s"unsupported tokenizer model '$other'")

    // An explicit flag in the file wins; otherwise the family's convention applies.
    private val addBos = gguf.get[Boolean]("tokenizer.ggml.add_bos_token").getOrElse(llama3OrTekken)

    // Some writers use UINT32_MAX for an unused token ID. An ID that is read only to
    // classify existing vocabulary entries cannot name an entry outside the table.
    private def entry(key: String): Option[Int] = gguf.get[Long](key).filter(id => id >= 0 && id < tokens.length).map(_.toInt)

    private def beginning: Option[NamedToken] =
      val bosKey = "tokenizer.ggml.bos_token_id"
      val clsKey = "tokenizer.ggml.cls_token_id"
      def bos = NamedToken(gguf[Int](bosKey), bosKey)
      if model == "bert" then Some(gguf.get[Int](clsKey).fold(bos)(NamedToken(_, clsKey)))
      else Option.when(addBos || model == "gemma4")(bos)

    private def special: IArray[Boolean] =
      val named = scheme match
        case _: Scheme.Pieces =>
          Seq("unknown", "padding", "cls", "seperator", "mask", "bos", "eos").flatMap(name => entry(s"tokenizer.ggml.${name}_token_id")).toSet
        case _ => Set.empty[Int]
      IArray.tabulate(tokens.length)(i => named(i) || specialType(i))

    private def literalBlanks: Set[Int] =
      // GGUF lists framing IDs even when automatic BOS/EOS insertion is off. Such IDs
      // include model-specific template roles such as eot, eom, and FIM.
      val structural = gguf.metadata.keysIterator.filter(_.startsWith("tokenizer.")).flatMap {
        case key if key.endsWith("_token_id")  => entry(key).iterator
        case key if key.endsWith("_token_ids") => gguf.get[IArray[Int]](key).iterator.flatMap(_.iterator)
        case _                                 => Iterator.empty
      }.toSet
      tokens.indices.iterator.filter(i => tokenTypes(i) == TypeUserDefined && !structural(i) && tokens(i).nonEmpty && tokens(i).forall(_.isWhitespace)).toSet

    // Byte tokens are spelled <0xXX>.
    private def byteTokens: Map[Int, Byte] = scheme match
      case Scheme.Metaspace | _: Scheme.Scored =>
        tokens.indices.iterator.filter(tokenTypes(_) == TypeByte).map { i =>
          i -> Integer.parseInt(tokens(i).substring(3, 5), 16).toByte
        }.toMap
      case _ => Map.empty

    def read(): Tokenizer =
      val eosKey = "tokenizer.ggml.eos_token_id"
      val sepKey = "tokenizer.ggml.seperator_token_id"
      // A BERT file may keep a sentinel for an EOS it does not use: its separator closes a text.
      val separator = if model == "bert" then gguf.get[Int](sepKey).map(NamedToken(_, sepKey)) else None
      val eos = separator.fold(gguf[Int](eosKey))(sep => entry(eosKey).getOrElse(sep.id))
      val bos = beginning
      // The token that closes a whole text, in files that ask for it: embedding models do.
      val addEos = model == "bert" || gguf.get[Boolean]("tokenizer.ggml.add_eos_token").getOrElse(model == "t5")
      val closing = separator.orElse(Option.when(addEos)(NamedToken(eos, eosKey)))
      val endTokens =
        if separator.isEmpty then gguf.get[IArray[Int]]("tokenizer.ggml.eos_token_ids").fold(Set(eos))(_.toSet + eos)
        else Set.empty[Int]
      val unknown = scheme match
        case _: Scheme.Pieces                    => Some(requiredUnknown)
        case Scheme.Metaspace | _: Scheme.Scored => gguf.get[Int](unknownKey)
        case _: Scheme.ByteLevel                 => None
      new Tokenizer(
        vocab = tokens,
        special = special,
        literalBlanks = literalBlanks,
        mergeRank = ranks,
        scheme = scheme,
        byteTokens = byteTokens,
        eos = eos,
        eosKey = eosKey,
        eosUsed = separator.isEmpty,
        endTokens = endTokens,
        bos = bos.map(_.id),
        bosKey = bos.map(_.key),
        closing = closing.map(_.id),
        closingKey = closing.map(_.key),
        unknown = unknown,
      )

/** Turns a stream of token byte pieces into text, holding back incomplete UTF-8 sequences. */
final class Utf8Assembler:
  private var pending = Array.emptyByteArray

  def feed(piece: Array[Byte]): String =
    val all = pending ++ piece
    val cut = completePrefix(all)
    pending = all.drop(cut)
    new String(all, 0, cut, UTF_8)

  /** Ends the stream. Any bytes still held are the start of a character that never
    * completed, for example because generation was cut off. They are dropped.
    */
  def flush(): String =
    pending = Array.emptyByteArray
    ""

  /** Length of the longest prefix that does not end inside a multi-byte sequence. */
  private def completePrefix(bytes: Array[Byte]): Int =
    // The last character is a lead byte followed by up to three continuation bytes (10xxxxxx).
    val continuations = bytes.reverseIterator.take(4).takeWhile(b => (b & 0xc0) == 0x80).size
    val leadAt        = bytes.length - 1 - continuations
    if leadAt < 0 then bytes.length
    else
      val lead   = bytes(leadAt) & 0xff
      val length = if lead >= 0xf0 then 4 else if lead >= 0xe0 then 3 else if lead >= 0xc0 then 2 else 1
      if continuations + 1 >= length then bytes.length else leadAt
