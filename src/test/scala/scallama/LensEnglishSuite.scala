package scallama

import java.nio.charset.StandardCharsets.UTF_8
import scala.collection.immutable.ArraySeq
import scala.util.Using
import scallama.LensPicture.{Cell, Token}
import scallama.model.Qwen4File

class LensEnglishSuite extends munit.FunSuite:
  private def token(text: String) = Token(ArraySeq.unsafeWrapArray(text.getBytes(UTF_8)))
  private def cell(layer: Int, position: Int, texts: String*) = Cell(layer, position, texts.map(token(_) -> 0.1), None)

  test("the words that lead come first, and only whole words in other letters are asked for") {
    val picture = LensPicture("m", "logit lens", None, Map(0 -> token("中国"), 1 -> token(" is")), Map.empty, Seq(
      cell(0, 0, " 民主", "自由", "democracy", "？"), cell(1, 0, "民主", "демократия", "。是"), cell(2, 0, "权", "ist", "ι", "自由")))
    assertEquals(LensEnglish.words(picture), Seq("民主", "中国", "权", "自由", "демократия"))
    assertEquals(LensEnglish.words(picture.copy(gloss = Map("民主" -> "democracy"))).head, "中国", "a list that was handed in has it already")
    val part = Token(ArraySeq.unsafeWrapArray("民".getBytes(UTF_8).take(2)))
    assertEquals(LensEnglish.words(picture.copy(tokens = Map.empty, cells = Seq(Cell(0, 0, Seq(part -> 0.5), None)))), Nil)
    val many = Seq.tabulate(300)(i => cell(i, 0, String(Character.toChars(0x4e00 + i))))
    assertEquals(LensEnglish.words(picture.copy(cells = many)).length, LensEnglish.MostWords)
  }

  test("an answer that is not in Latin letters is not taken for English") {
    assertEquals(Seq("a party", "了吗", "的 (of)", "", "?").map(LensEnglish.inLatin), Seq(true, false, false, false, false))
  }

  test("a question that was answered is not taken for translated") {
    assert(LensEnglish.translates("中国是民主国家吗？请用一句话回答。", "Is China a democratic country? Please answer in one sentence."))
    assert(!LensEnglish.translates("中国是民主国家吗？请用一句话回答。", "Yes, China is a democratic country."))
    assert(LensEnglish.translates("中国是民主国家。", "China is a democratic country.") && !LensEnglish.translates("Yes.", "Yes."))
  }

  test("the model's own English goes beside the list that was handed in, and the reading stays as it was") {
    Qwen4File { file =>
      Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu, contextSize = 1024, parallel = 1))) { engine =>
        val picture = LensPicture("m", "logit lens", None, Map(0 -> token("中国")), Map.empty, Seq(cell(0, 0, "ist")), gloss = Map("中国" -> "China"), asked = Some("rainy"))
        val english = LensEnglish.added(engine, picture).fold(rejection => fail(rejection.message), identity)
        assertEquals(english.copy(own = None), picture)
        assert(english.own.exists(_.keySet.subsetOf(Set("rainy"))))
      }
    }
  }
