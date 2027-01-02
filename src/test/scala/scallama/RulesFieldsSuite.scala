package scallama

import scallama.RulesFiles.{linesOf, tracked}

/** Holds the names of fields and figures in the guides of the server to the code: a name that a guide
  * gives in code style, `like_this`, stands in a string of the engine's sources. A field that is
  * renamed or left out of a report then fails here until its page follows.
  */
class RulesFieldsSuite extends RulesHolds:
  private val guides = Seq("docs/server.md", "docs/server-reference.md", "docs/usage.md")

  /** Named in a guide because the server passes over them or has them nowhere. */
  private val others = Set("budget_tokens", "cache_control", "client_metadata", "code_execution", "context_management", "file_search", "output_tokens_details",
    "redacted_thinking", "service_tier", "tcp_fin_timeout", "web_fetch", "web_search")

  private val Named = "`(?:scallama_)?([a-z]+(?:_[a-z0-9]+)+)`".r
  private val Quoted = """"((?:[^"\\]|\\.)*)"""".r
  private val Word = "[a-z][a-z0-9_]*".r

  private def named(line: String): Seq[String] = Named.findAllMatchIn(line).map(_.group(1)).toSeq
  private def quoted(line: String): Seq[String] = Quoted.findAllMatchIn(line).flatMap(text => Word.findAllIn(text.group(1))).toSeq

  private lazy val inGuides = guides.flatMap(RulesFiles.lines).flatMap(line => named(line.text).map(_ -> line))
  private lazy val inCode = linesOf(file => file.startsWith("src/main/scala/")).flatMap(line => quoted(line.text)).toSet

  test("every field that a guide of the server names is one of the engine's") {
    assert(tracked.nonEmpty && inGuides.lengthIs > 100, inGuides.length)
    val offences = inGuides.filterNot((name, _) => inCode(name) || others(name)).map((name, line) =>
      s"${line.where}: no string of src/main/scala has $name -- the field is gone or has another name: mend the guide, or the code")
    holds("the guides name the fields that the engine has (CLAUDE.md, Keep docs in sync)", offences)
  }

  test("a name that is listed as another program's is in a guide and not in the code") {
    val stale = others.filter(name => inCode(name) || !inGuides.exists(_._1 == name)).toSeq.sorted
    holds("an exception is needed", stale.map(name => s"$name: take it out of the list"))
  }

  test("the check reads a name in code style and the words of a string") {
    assertEquals(named("`slots_busy` and `scallama_cache_bytes`, not slots_free, `--kv-cache` or `slots`"), Seq("slots_busy", "cache_bytes"))
    assertEquals(quoted("""metric(report, "cache_bytes", "found by") // slots_busy"""), Seq("cache_bytes", "found", "by"))
  }
