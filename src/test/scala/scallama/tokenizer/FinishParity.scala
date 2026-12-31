package scallama.tokenizer

private[scallama] object FinishParity:
  // Cut each native syntax inside the arguments, after a complete inner call and after its
  // envelope. Reader events decide whether HTTP reports tool_calls or the engine's length.
  def cuts(f: ChatTemplate): Seq[(String, String)] =
    val wire = f match
      case ChatTemplate.Llama3 => """{"name":"lookup","parameters":{}}"""
      case _: ChatTemplate.Gemma4Family => "<|tool_call>call:lookup{}<tool_call|>"
      case _ if f.toolSyntax.exists(_.jsonArguments) => """<tool_call>{"name":"lookup","arguments":{}}</tool_call>"""
      case _ if f.toolSyntax.nonEmpty => "<tool_call>\n<function=lookup>\n</function>\n</tool_call>"
      case _ => "  Words <"
    val close = f.toolSyntax.flatMap(_.markers).fold(wire.length)(m => wire.lastIndexOf(m.close))
    Seq("partial" -> wire.take(wire.length / 3), "inner" -> wire.take(close), "closed" -> wire, "text" -> "Words <")

  def rows(f: ChatTemplate, finish: ResponseReader => Seq[ResponseEvent]): Seq[(String, String)] =
    for
      (cut, text) <- cuts(f)
      (mode, reader) <- Seq("buffered" -> ResponseReader(f, false, Seq(PromptParityCases.lookup)),
        "stream" -> ResponseReader(f, false, Seq(PromptParityCases.lookup)).streaming,
        "automatic" -> ResponseReader(f, false, Seq(PromptParityCases.lookup)).automatic)
    yield
      val pieces = text.grouped(3).flatMap(reader.feed).toVector ++ finish(reader)
      s"$cut/$mode" -> pieces.mkString("|").replace("\n", "\\n")
