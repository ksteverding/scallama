package scallama.tokenizer

import scallama.{MadeUpGguf, Prompt, PromptEncoder}

/** Where a model's thoughts begin and end. The reader and the sampler look for the opening behind the end of the
  * prompt, so the two together have to be what the format writes in front of a thought of an earlier answer.
  */
class ThoughtPlaceSuite extends munit.FunSuite:
  private val Thought = "§§"
  /** The formats that leave the thoughts of an earlier answer out, or know none. */
  private def writesNone(name: String) =
    name.startsWith("Mistral, ") || name.endsWith(" Instruct") || name == "Llama 3" || name == "Qwen3 Coder"

  for (name, template) <- CallRoundTripSuite.Templates do
    test(s"$name: a thought begins where the prompt and the opening end, and its close follows it") {
      val asked  = Message(Role.User, "ask")
      val answer = Message(Role.Assistant, "", Seq(ToolCall("weather", ujson.Obj("city" -> "Bern"))), Some(Thought))
      def prompt(messages: Message*) = template.render(messages, true, CallRoundTripSuite.tools)
      val history = prompt(asked, answer, Message(Role.Tool, "warm"))
      assertEquals(history.contains(Thought), !writesNone(name))
      if history.contains(Thought) then
        val Markers(open, close) = template.reasoningMarkers
        val (before, after) = history.splitAt(history.indexOf(Thought))
        val begins = Seq("", open).map(opening => (prompt(asked) + opening).stripTrailing)
        assert(begins.contains(before.stripTrailing), s"${begins.map(_.takeRight(60))} and not ${before.takeRight(60)}")
        assert(after.stripPrefix(Thought).stripLeading.startsWith(close.stripLeading), s"$close and not ${after.take(60)}")
    }

  for (name, template) <- CallRoundTripSuite.Templates do
    test(s"$name: a demanded call follows a thought where the format knows thoughts and the request asks for one") {
      MadeUpGguf.withTokenizer(Nil) { tokenizer =>
        val encoder = PromptEncoder("made up", tokenizer, Some(template), None, None, stableHistory = false, videoRoom = 0)
        def reasons(thinking: Boolean) =
          encoder.reasonsBeforeCall(Prompt.Chat(Seq(Message(Role.User, "ask")), thinking, CallRoundTripSuite.tools, ToolChoice.Required))
        // Flint writes such a call at once. Where a message stands in a frame, the call's frame comes after that of the thought.
        val (thinks, framed) = (!writesNone(name) && name != "Flint", template.frameTokens.nonEmpty)
        assertEquals((reasons(thinking = true), reasons(thinking = false)), (thinks, framed || thinks && template.alwaysThinks))
      }
    }
