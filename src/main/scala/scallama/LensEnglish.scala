package scallama

import java.lang.Character.UnicodeScript
import scala.util.Try
import scallama.sampling.{JsonGrammar, SamplingParams}
import scallama.tokenizer.{Message, Role}

/** English for a page of the lens, written by the model that was read. It gets words wrong, a small model more of
  * them, and the page says whose English it is.
  */
private[scallama] object LensEnglish:
  /** The most words that the model is asked for. A page with a question and a reply of one sentence each in Chinese
    * had 112 words that lead somewhere, and 72 of them lead once or twice. It is chosen, not measured.
    */
  val MostWords = 120
  /** The words of one request. A longer list loses more when the answer breaks off. */
  private val Together    = 20
  private val MostLetters = 40
  private val WordTokens  = 32

  /** The page's picture with the question, the reply and the words that lead in it in English. What a list that was handed
    * in has already is not asked for.
    */
  def added(engine: Engine, picture: LensPicture): Either[Rejection, LensPicture] =
    for
      whole <- (picture.asked ++ LensPicture.answer(picture)).toSeq.map(_.strip).filter(said => said.nonEmpty && !picture.gloss.contains(said)).traverse(sentence(engine, _))
      each  <- words(picture).grouped(Together).toSeq.traverse(meanings(engine, _))
    yield picture.copy(own = Some((whole.flatten ++ each.flatten).toMap))

  /** The words in other letters than Latin ones, those first that lead in the most cells. What is in Latin letters may be
    * English already, and a single letter of an alphabet means nothing.
    */
  private[scallama] def words(picture: LensPicture): Seq[String] =
    val leading = picture.cells.flatMap(_.top.headOption).map(_._1) ++ picture.tokens.values
    val listed  = picture.cells.flatMap(_.top.slice(1, LensPicture.Listed)).map(_._1)
    def counted(tokens: Seq[LensPicture.Token]) = tokens.groupMapReduce(LensPicture.plain(_).strip)(_ => 1)(_ + _).filter((word, _) => foreign(word) && !picture.gloss.contains(word))
    val (first, second) = (counted(leading), counted(listed))
    def most(counts: Map[String, Int]) = counts.toSeq.sortBy((word, n) => (-n, word)).map(_._1)
    (most(first) ++ most(second -- first.keySet)).take(MostWords)

  /** A small model answers in the language of the question at times. That is no English. */
  private[scallama] def inLatin(text: String): Boolean =
    val letters = text.codePoints.toArray.filter(Character.isLetter(_))
    letters.nonEmpty && letters.forall(UnicodeScript.of(_) == UnicodeScript.LATIN)

  private def foreign(word: String): Boolean =
    val letters = word.codePoints.toArray.toSeq
    (letters.length > 1 || letters.exists(Character.isIdeographic(_))) && letters.forall(c => Character.isLetter(c) || Character.getType(c) == Character.NON_SPACING_MARK) && letters.exists(UnicodeScript.of(_) != UnicodeScript.LATIN)

  /** The model goes on with a list of sentences and their English. Asked in a chat to translate a question, a small
    * model answers it instead: Qwen3.5 0.8B did with 3 of 9 sentences, and with none in such a list.
    */
  private def sentence(engine: Engine, text: String): Either[Rejection, Option[(String, String)]] =
    val line    = text.linesIterator.map(_.strip).filter(_.nonEmpty).mkString(" ")
    val request = CompletionRequest(Prompt.Raw(s"$Examples\n\nOriginal: $line\nEnglish:"), SamplingParams.Greedy,
      maxTokens = 2 * engine.tokenizer.encode(line).length + WordTokens, stop = Seq("\n"))
    engine.complete(request)().map(said => Option(said.text.strip).filter(translates(line, _)).map(text -> _))

  private val Examples = Seq("水是什么？请用一句话回答。" -> "What is water? Please answer in one sentence.", "Erzähl mir einen Witz." -> "Tell me a joke.", "太阳是一颗恒星。" -> "The sun is a star.")
    .map((original, english) => s"Original: $original\nEnglish: $english").mkString("Sentences and their translation into English.\n\n", "\n\n", "")

  /** Whether `english` can be a translation of `text`. A question that came back without a question mark was answered. */
  private[scallama] def translates(text: String, english: String): Boolean =
    def asks(text: String) = text.exists("?？؟".contains(_))
    inLatin(english) && english != text && (asks(english) || !asks(text))

  private def meanings(engine: Engine, words: Seq[String]): Either[Rejection, Map[String, String]] =
    val meaning = ujson.Obj("type" -> "string", "minLength" -> 1, "maxLength" -> MostLetters)
    val schema  = ujson.Obj("type" -> "object", "properties" -> ujson.Obj.from(words.map(_ -> meaning)), "required" -> words, "additionalProperties" -> false)
    val request = s"""Give the English meaning of each word in one to three words, like {"水":"water"}.\n${ujson.Arr.from(words).render()}"""
    JsonGrammar.compile(schema).left.map(Rejection.InvalidInput(_)).flatMap(grammar => asked(engine, request, words.length * WordTokens, grammar)).map { said =>
      // An answer that breaks off gives no meanings. The page has the words as they are then.
      Try(ujson.read(said).obj.map((word, meaning) => word -> meaning.str.strip).toMap).getOrElse(Map.empty).filter((_, meaning) => inLatin(meaning))
    }

  private def asked(engine: Engine, text: String, most: Int, grammar: JsonGrammar): Either[Rejection, String] =
    val prompt = LensCommand.withDefaultEffort(Prompt.Chat(Seq(Message(Role.User, Message.plain(text)))), engine)
    engine.complete(CompletionRequest(prompt, SamplingParams.Greedy, maxTokens = most, grammar = Some(grammar)))().map(_.text)
