package scallama.server

/** The rules Codex applies to a Responses event stream: numbered events, no delta without an
  * open item, no two items open at once, and exactly one terminal event at the end.
  */
object CodexStream:
  final case class Event(name: String, data: ujson.Value)

  private val ItemEvents = Set(
    "response.content_part.added", "response.output_text.delta", "response.output_text.done", "response.content_part.done",
    "response.reasoning_text.delta", "response.reasoning_text.done",
    "response.function_call_arguments.delta", "response.function_call_arguments.done",
    "response.custom_tool_call_input.delta", "response.custom_tool_call_input.done",
  )
  private val Terminal = Set("response.completed", "response.incomplete", "response.failed")

  private def fail(message: String): Nothing = throw AssertionError(message)

  def check(events: Seq[Event]): Unit =
    assert(events.nonEmpty, "a stream has events")
    assert(events.head.name == "response.created", s"first event is ${events.head.name}")
    assert(events.length > 1 && events(1).name == "response.in_progress", s"second event is ${events.lift(1).map(_.name)}")
    var open = Option.empty[(String, Int)]
    var terminal = 0
    events.zipWithIndex.foreach { (event, index) =>
      val data = event.data.obj
      assert(data("type").str == event.name, s"event $index names ${event.name} but its data says ${data("type").str}")
      assert(data("sequence_number").num.toInt == index, s"event $index has sequence_number ${data("sequence_number")}")
      event.name match
        case "response.output_item.added" =>
          assert(open.isEmpty, s"event $index opens an item while $open is open")
          val item = data("item").obj
          val id = item("id").str
          val output = data("output_index").num.toInt
          assert(output >= 0, s"event $index has output_index $output")
          open = Some((id, output))
        case "response.output_item.done" =>
          val item = data("item").obj
          val id = item("id").str
          val output = data("output_index").num.toInt
          assert(open.contains((id, output)), s"event $index closes $id at $output while $open is open")
          open = None
        case name if ItemEvents.contains(name) =>
          val current = open.getOrElse(fail(s"event $index ($name) has no open item"))
          assert(data("item_id").str == current._1, s"event $index names item ${data("item_id").str} while ${current._1} is open")
          assert(data("output_index").num.toInt == current._2, s"event $index has output_index ${data("output_index")} while ${current._2} is open")
          if data.obj.contains("content_index") then assert(data("content_index").num.toInt == 0, s"event $index has content_index ${data("content_index")}")
        case name if Terminal.contains(name) =>
          terminal += 1
          assert(index == events.length - 1, s"terminal event $name is not last")
          val response = data("response").obj
          name match
            case "response.completed" => assert(response("status").str == "completed", response)
            case "response.incomplete" =>
              assert(response("status").str == "incomplete", response)
              assert(response("incomplete_details")("reason").str.nonEmpty, response)
            case "response.failed" =>
              assert(response("status").str == "failed", response)
              assert(response("error")("code").str.nonEmpty && response("error")("message").str.nonEmpty, response)
            case _ => ()
        case "response.created" | "response.in_progress" =>
          assert(data("response")("status").str == "in_progress", s"event $index status")
        case _ => ()
    }
    assert(terminal == 1, s"expected one terminal event, got $terminal")
