package scallama

import scallama.model.{Lens, LensCell, LensReading}
import scallama.tokenizer.Tokenizer

class SavedLensSuite extends munit.FunSuite:
  private lazy val tokenizer =
    import MadeUpGguf.Meta
    // Tokens 1 and 2 are the two bytes of é. In isolation each decodes to U+FFFD.
    val meta = Seq("tokenizer.ggml.model" -> Meta.Str("gpt2"), "tokenizer.ggml.eos_token_id" -> Meta.Num(0),
      "tokenizer.ggml.tokens" -> Meta.Strings(Seq("<eos>", "Ã", "©", "a", "b")), "tokenizer.ggml.token_type" -> Meta.Ints(Seq(3, 1, 1, 1, 1)))
    MadeUpGguf.withFile(meta, Nil)(Tokenizer.fromGguf)

  private def printed: ujson.Value =
    val early  = Lens.top(Array(0f, 2f, 1f, -1f, -2f), 2)
    val output = Lens.top(Array(0f, -1f, -2f, 2f, 2f), 2)
    val cells  = Seq(LensCell(1, 0, early), LensCell(1, 1, early, Some(4)), LensCell(9, 0, output), LensCell(9, 1, output, Some(1)))
    LensCommand.json("m", tokenizer, LensReading(Seq(1, 2), cells, output))

  private def refused(json: ujson.Value): String =
    val error = intercept[UsageError](SavedLens.read(json, tokenizer))
    assert(error.message.startsWith("--compare: "), error.message)
    error.message

  private def invalid(change: ujson.Value => Unit): Unit =
    val json = printed
    change(json)
    refused(json): Unit

  test("a CLI reading keeps its top lists and ranks, including a rank beyond the saved list") {
    val json = printed
    val read = SavedLens.read(ujson.read(json.render()), tokenizer)
    assertEquals(LensCommand.json("m", tokenizer, read), json)
  }

  test("a 0.4.0 reading uses decoded text and has no ranks even where the choice is listed") {
    val json = ujson.read("""{"model":"m","prompt":[{"id":1,"text":"�"}],
      "layers":[{"layer":23,"positions":[{"position":0,"top":[{"id":3,"text":"a","logit":2,"probability":0.5}]}]}],
      "output":{"position":0,"top":[{"id":3,"text":"a","logit":2,"probability":0.5}]}}""")
    val read = SavedLens.read(json, tokenizer)
    assertEquals(read.cells.map(_.layer), Seq(23))
    assertEquals(read.cells.head.outputRank, None)
    json("output")("top")(0)("text") = "b"
    assert(refused(json).contains("token 3"))
  }

  test("the comparison takes only CLI JSON with an unmasked logit lens") {
    for json <- Seq(ujson.Null, ujson.Arr(), ujson.Obj(), ujson.Obj("choices" -> ujson.Arr())) do refused(json): Unit
    val withReply = ujson.Obj("model" -> "m", "prompt" -> ujson.Arr(), "reply" -> ujson.Arr())
    assert(refused(withReply).contains("--max-tokens"))
    for lens <- Seq("Jacobian lens made for m", "logit lens, punctuation hidden") do invalid(json => json("lens") = lens)
    invalid(json => json("prompt") = ujson.Arr())
    invalid(json => json("layers") = ujson.Arr())
    invalid(json => json("output")("top") = ujson.Null)
  }

  test("the saved prompt, cells and output need matching token IDs and bytes, including partial characters") {
    invalid(json => json("prompt")(0)("id") = 2)
    invalid(json => json("prompt")(0)("bytes") = ujson.Arr(195 + 256))
    invalid(json => json("prompt")(0)("bytes") = ujson.Arr(195.5))
    invalid(json => json("output")("top")(0)("id") = tokenizer.vocabSize)
    invalid(json => json("output")("top")(0)("id") = 3.5)
    invalid(json => json("layers")(0)("positions")(0)("top")(0)("bytes") = ujson.Null)
  }

  test("positions belong to the prompt, each cell occurs once and a rank agrees with the output") {
    invalid(json => json("output")("position") = 0)
    invalid(json => json("layers")(0)("layer") = -1)
    invalid(json => json("layers")(0)("layer") = 9)
    invalid(json => json("layers")(0)("positions")(0)("position") = 2)
    invalid(json => json("layers")(0)("positions")(0)("output_rank") = 4)
    for n <- Seq(0, 1, 6) do invalid(json => json("layers")(0)("positions")(1)("output_rank") = n)
    invalid(json => json("layers")(1)("positions")(1)("output_rank") = 3)
  }

  test("each top list has distinct tokens in logit order, with ties broken by ID") {
    invalid(json => json("output")("top") = ujson.Arr())
    invalid { json =>
      val top = json("output")("top")
      top(1) = top(0)
    }
    invalid { json =>
      val cell = json("layers")(1)("positions")(0)
      val top  = cell("top")
      cell("top") = ujson.Arr(top(1), top(0))
    }
    invalid(json => json("output")("top")(1)("logit") = 3)
    invalid(json => json("output")("top")(1)("probability") = 1)
    invalid(json => json("output")("top")(0)("logit") = 1e100)
    invalid(json => json("output")("top")(0)("probability") = 1.5)
  }

  test("the limit counts the model output before any large top list is read") {
    val json = printed
    val top  = ujson.Arr.from(Seq.fill(1024)(ujson.Null))
    val at   = ujson.Obj("position" -> 0, "top" -> top)
    json("layers") = ujson.Arr(ujson.Obj("layer" -> 0, "positions" -> Seq.fill(1024)(at)))
    assert(refused(json).contains(Lens.MostEntries.toString))
  }
