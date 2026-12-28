package scallama.sampling

/** The spelling of a tagged call's members in a model's format, and how the format's reader
  * takes their values.
  *
  * @param member  what opens a member, up to its name
  * @param named   what follows the name
  * @param value   what closes the member's value
  * @param call    what closes the function, after its last member
  * @param close   what closes the envelope around it
  * @param padded  whether the reader drops one line break at either end of a value
  * @param words   whether the reader takes `True`, `False` and `None` as values
  * @param barred  the characters that no member name can contain
  */
private[sampling] final case class CallTags(member: String, named: String, value: String, call: String, close: String,
                                            padded: Boolean, words: Boolean, barred: String):
  def spells(name: String): Boolean =
    name.nonEmpty && !name.exists(barred.contains(_)) && name.codePoints().noneMatch(cp => cp >= 0xd800 && cp <= 0xdfff)

private[sampling] object CallTags:
  val Coder: CallTags = CallTags("<parameter=", ">", "</parameter>", "</function>", "</tool_call>", padded = true, words = true, barred = "<>\r\n")

  /** The names stand in attributes, so a name cannot use the escapes that attributes allow. */
  val Muse: CallTags = CallTags("<atem:parameter name=\"", "\">", "</atem:parameter>", "</atem:invoke>", "</atem:function_calls>",
    padded = false, words = false, barred = "<>&\"'\r\n")
