package scallama.tokenizer

import scallama.Fixtures.ok
import scallama.decision.*
import scallama.model.{DecisionHead, DecisionKind}

private[tokenizer] object OtherPromptParity:
  val decisions = Map("kev:0.8b-q8_0" -> DecisionKind.Kev, "tev1:0.8b" -> DecisionKind.PplxDecider,
    "nimble:9b" -> DecisionKind.Nimble, "d3:2b" -> DecisionKind.VllmD3, "d1:3b" -> DecisionKind.Lfm2D1,
    "d1-omni:600m" -> DecisionKind.Lfm2D1Omni, "clef-flash:9b" -> DecisionKind.Clef)

  def decision(kind: DecisionKind, tok: Tokenizer, data: String): Array[Int] =
    val q = Question("place" + data, QuestionKind.Choice, ujson.Str("Where " + data + "?"),
      Seq(Alternative("bern" + data, ujson.Str("Swiss " + data)), Alternative("rome", ujson.Str("Italian"))))
    val state = ujson.Obj("city" + data -> ("Zürich " + data))
    val ask = Decider(DecisionHead(kind, Map.empty), tok).ask(DecisionRequest(state, Seq(q)), q).ok
    Array(ask.stated) ++ ask.tokens

  // Injection lets the same fixture inputs exercise the raw entry points on main and the
  // literal entry points in the regression suite.
  def rows(model: String, tok: Tokenizer, embed: String => Array[Int], readOut: (String, String, String) => Array[Int]): Seq[(String, Array[Int])] =
    decisions.get(model).toSeq.map(kind => "decision" -> decision(kind, tok, "A")) ++
      Option.when(model == "embeddinggemma-2:740m")("embedding" -> embed("title: Zürich | text: 42")) ++
      Option.when(model == "lfm3-omni:2b")("read-out" -> readOut(" Say café.", "male", "de"))
