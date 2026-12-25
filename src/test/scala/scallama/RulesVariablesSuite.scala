package scallama

import scallama.RulesFiles.{linesOf, tracked}

/** Holds the environment variables of the engine to the rules of `CLAUDE.md`: each one that
  * the code reads is documented as an override, and each one that is documented has a
  * reader, found by the shape of a read (`RulesReads`), not by the name standing somewhere.
  *
  * What it cannot check: that a variable only overrides and never switches speed on (the rule
  * "the engine chooses") says what a default is worth, which needs a measurement. What it
  * does hold is that the variables that do switch something on are the ones listed, with
  * what stands between each and being the engine's own choice (see below).
  */
class RulesVariablesSuite extends RulesHolds:
  private val documents = Seq("docs/tuning.md", "docs/testing.md", "docs/internal/testing-comparisons.md", "docs/server.md", "docs/usage.md", "docs/install-reference.md")

  /** Where the engine, its start scripts and its tools read their variables. */
  private def readsVariables(file: String): Boolean =
    file.startsWith("src/main/") || file.startsWith("bin/") || file.startsWith("tools/") || file == "install.sh"

  /** Each name with the first line that has it. */
  private def firstUses(lines: Seq[Line]): Map[String, Line] =
    lines.flatMap(line => RulesPatterns.variables(line.text).map(_ -> line)).reverse.toMap

  /** Variables a documented override has whose reader the shapes of `RulesReads` cannot see,
    * with the reason. Empty today: the overrides of `cuda/Overrides.scala` are found by the
    * name they are given to `named`, and a constant that names a variable by its definition.
    */
  private val unseenReaders: Map[String, String] = Map.empty

  private def readOutsideRules(lines: Seq[Line]): Seq[Line] = lines.filterNot(_.file.startsWith("src/test/scala/scallama/Rules"))

  private lazy val readers: Map[String, Line] = RulesReads.readers(readOutsideRules(tracked.flatMap(RulesFiles.lines)))

  test("every SCALLAMA_ variable that is read is documented") {
    val documented = firstUses(documents.flatMap(RulesFiles.lines)).keySet
    val read       = firstUses(linesOf(readsVariables))
    val offences   = read.filterNot((name, _) => documented(name)).toSeq.sortBy(_._1).map((name, line) =>
      s"${line.where}: $name is read but named in none of ${documents.mkString(", ")} -- document it where an override is documented (docs/tuning.md, docs/testing.md), or take the read out")
    holds("CLAUDE.md, The engine chooses: an environment variable is an override and is documented", offences)
  }

  test("every SCALLAMA_ variable that is documented is read at a site that reads it") {
    val offences = firstUses(documents.flatMap(RulesFiles.lines)).filterNot((name, _) => readers.contains(name) || unseenReaders.contains(name)).toSeq.sortBy(_._1).map((name, line) =>
      s"${line.where}: $name is documented but no source, test or script reads it (a comment, a message or an assignment is not a read) -- the variable is gone: mend the document, or the code has lost its read")
    holds("a documented override is read by the code (CLAUDE.md, The docs move with the code)", offences)
  }

  test("a variable that is listed as unseen by the read check is one that the check does not see") {
    val stale = unseenReaders.keys.filter(readers.contains).toSeq.sorted.map(name => s"$name has a recognized read at ${readers(name).where}: take it out of the list")
    val noReason = unseenReaders.filter(_._2.length < 20).keys.toSeq.sorted.map(name => s"$name has no reason")
    holds("an exception has a reason and is needed", stale ++ noReason)
  }

  test("the read check finds the forms of a read and not a comment, a message or an assignment") {
    val x     = "SCALLAMA" + "_SAMPLE"
    val named = "sam" + "ple"
    def find(file: String, text: String, constants: Map[String, String] = Map.empty) = RulesReads.reads(file, text, constants)
    val scala = "src/main/scala/scallama/cuda/A.scala"
    Seq(s"""sys.env.get("$x").contains("1")""", s"""sys.env.getOrElse("$x", "a")""", s"""sys.env.contains("$x")""", s"""sys.env("$x")""", s"""System.getenv("$x")""",
      s"""  Overrides.named("$named", None, ways)(identity)""", s"""  named("$named", asked, ways)(_.name)""").foreach(text =>
      assertEquals(find(scala, text), Seq(x), text))
    assertEquals(find(scala, "sys.env.get(Messages.Sample)", Map("Sample" -> x)), Seq(x))
    assertEquals(find(scala, "sys.env.get(Unknown)", Map("Sample" -> x)), Nil)
    assertEquals(RulesReads.constants(Seq(Line(scala, 1, s"""  val Sample = "$x""""))), Map("Sample" -> x))
    assertEquals(find("tools/a.sh", s"""echo "$${$x:-3}" $$$x"""), Seq(x, x))
    assertEquals(find("tools/a.sh", s"""python3 -c 'import os; os.environ.get("$x")'"""), Seq(x))
    assertEquals(find("tools/a.py", s"""os.environ["$x"] + os.getenv('$x')"""), Seq(x, x))
    assertEquals(find("tools/a.py", s"""'$x' in os.environ"""), Seq(x))
    val notReads = Seq(
      "src/main/scala/scallama/A.scala" -> s"""// sys.env.get("$x")""",
      "src/main/scala/scallama/A.scala" -> s"""  * $x sets another, for comparisons""",
      "src/main/scala/scallama/A.scala" -> s"""val said = "set $x to 1"""",
      "src/main/scala/scallama/A.scala" -> s"""val a = 1 // sys.env.get("$x")""",
      "src/main/scala/scallama/model/A.scala" -> s"""named("$named", asked)""",
      "tools/a.sh" -> s"# echo $$$x",
      "tools/a.sh" -> s"$x=1 bin/scallama serve",
      "tools/a.sh" -> s"export $x=1  # not read here, $$$x",
      "tools/a.py" -> s"""# os.environ["$x"]""",
      "tools/a.py" -> s"""env = {"$x": "1"}""",
    )
    notReads.foreach((file, text) => assertEquals(find(file, text), Nil, s"$file: $text"))
  }

  test("an example in a triple-quoted string or in single-quoted shell text is no read") {
    val x = "SCALLAMA" + "_SAMPLE"
    val scala = Seq(Line("src/main/scala/scallama/A.scala", 1, "val example = \"\"\""), Line("src/main/scala/scallama/A.scala", 2, s"""  sys.env.get("$x").contains("1")"""),
      Line("src/main/scala/scallama/A.scala", 3, "\"\"\""), Line("src/main/scala/scallama/A.scala", 4, "val after = 1"))
    assertEquals(RulesReads.readers(scala), Map.empty)
    assertEquals(RulesReads.switches(scala, _ => true), Map.empty)
    assertEquals(RulesReads.readers(scala :+ Line("src/main/scala/scallama/A.scala", 5, s"""val real = sys.env.get("$x")""")).keySet, Set(x))
    assertEquals(RulesReads.reads("tools/a.sh", s"echo '$$$x' and $$$x", Map.empty), Seq(x))
    assertEquals(RulesReads.reads("tools/a.sh", s"echo '$$$x'", Map.empty), Nil)
    assertEquals(RulesReads.externalReads("bin/x.sh", "cp=\"${cp//'${OUT}'/$root}\""), Nil)
  }

  test("a documented variable that is only in a comment or in an assignment has no reader") {
    val x = "SCALLAMA" + "_SAMPLE"
    val lines = Seq(
      Line("src/main/scala/scallama/A.scala", 1, s"// sys.env.get(\"$x\")"),
      Line("src/main/scala/scallama/A.scala", 2, s"  * `$x` sets another"),
      Line("tools/a.sh", 1, s"# $$$x"),
      Line("tools/a.sh", 2, s"$x=1 bin/scallama bench"),
      Line("docs/tuning.md", 1, s"| `$x` | an override |"),
    )
    assertEquals(RulesReads.readers(lines), Map.empty)
    val withRead = lines :+ Line("tools/b.sh", 1, s"""bin/scallama --heap "$${$x:-6g}"""")
    assertEquals(RulesReads.readers(withRead).keySet, Set(x))
  }

  // Variables of the system and of other programs

  private val engineAndLaunchers = (file: String) => file.startsWith("src/main/") || file.startsWith("bin/") || file == "install.sh"

  /** What a script has of the shell's own, which is no input. */
  private val notInputs: Map[String, String] = Map(
    "PWD"       -> "the shell's own: the directory it is in",
    "SECONDS"   -> "the shell's own: the seconds since it started",
  )

  test("a table row in a comment or a code block is not a row of the table of variables") {
    val heading = "## Variables that are not the project's"
    val sample = Seq(
      Line("sample.md", 1, heading),
      Line("sample.md", 2, "| Variable | What it says |"),
      Line("sample.md", 3, "|---|---|"),
      Line("sample.md", 4, "| `HOME` | the user's |"),
      Line("sample.md", 5, "```"),
      Line("sample.md", 6, heading),
      Line("sample.md", 7, "| `PATH` | the search path |"),
      Line("sample.md", 8, "```"),
      Line("sample.md", 9, "<!-- | `TERM` | a sample | -->"),
      Line("sample.md", 10, "    | `PREFIX` | an indented sample |"),
      Line("sample.md", 11, "## Next"),
    )
    assertEquals(RulesTables.section(sample, heading).map(_.name), Seq("HOME"))
  }

  private def listedExternal: Map[String, Line] =
    val rows  = RulesTables.section(RulesFiles.lines("docs/tuning.md"), "## Variables that are not the project's")
    val names = "`([A-Z][A-Z0-9_]*)`".r
    rows.flatMap(row => names.findAllMatchIn(row.first).map(m => m.group(1) -> row.line)).toMap

  test("every variable of the system or of another program that the engine and its launchers read is listed") {
    val read     = RulesReads.externalReaders(tracked.flatMap(RulesFiles.lines), engineAndLaunchers)
    val listed   = listedExternal.keySet
    val offences = read.filterNot((name, _) => listed(name) || notInputs.contains(name)).toSeq.sortBy(_._1).map((name, line) =>
      s"${line.where}: $name is read and is not the project's, but is not in the table 'Variables that are not the project's' of docs/tuning.md -- list it there with what it says, or take the read out")
    holds("CLAUDE.md, The engine chooses: every environment variable the code reads is documented", offences)
  }

  test("every variable in the list of those that are not the project's is read") {
    val read   = RulesReads.externalReaders(tracked.flatMap(RulesFiles.lines), engineAndLaunchers).keySet
    val stale  = listedExternal.filterNot((name, _) => read(name)).toSeq.sortBy(_._1).map((name, row) =>
      s"${row.where}: $name is listed but nothing in src/main, bin/ or install.sh reads it -- take it out of the list")
    val unused = notInputs.keys.filterNot(read).toSeq.sorted.map(name => s"$name is excused as no input but is not read at all: take it out of the excuses")
    holds("a list of what is read has only what is read", stale ++ unused)
  }

  test("the read check for the variables of other programs finds them and leaves the project's own and assignments") {
    def find(file: String, text: String) = RulesReads.externalReads(file, text)
    assertEquals(find("src/main/scala/scallama/A.scala", """sys.env.get("TERM").contains("dumb") && sys.env.get("CUDA_HOME")"""), Seq("TERM", "CUDA_HOME"))
    assertEquals(find("bin/x.sh", """java="${JAVA_HOME:+$JAVA_HOME/bin/}java"; echo $HOME"""), Seq("JAVA_HOME", "JAVA_HOME", "HOME"))
    assertEquals(find("src/main/scala/scallama/A.scala", s"""sys.env.get("${"SCALLAMA" + "_X"}")"""), Nil)
    val own = "SCALLAMA" + "_X"
    assertEquals(find("bin/x.sh", s"echo $$$own"), Nil)
    assertEquals(find("bin/x.sh", "# $HOME is where"), Nil)
    val file = Seq(Line("bin/x.sh", 1, "#!/bin/bash"), Line("bin/x.sh", 2, "BUILD=1"), Line("bin/x.sh", 3, """echo "$BUILD $HOME" """))
    assertEquals(RulesReads.externalReaders(file, _ => true).keySet, Set("HOME"))
  }

  // Variables that switch a feature on

  /** Variables that the code reads as an on switch and that switch a speed feature on, with what stands between
    * each and being the engine's own choice (the longer account is in the table of docs/tuning.md and in TODO.md).
    * A variable in the list is a debt of the rule that a variable only overrides (docs/rules.md, R16).
    */
  private val speedSwitches: Map[String, String] = Map(
    "SCALLAMA_PARKED_MB" -> "conversation parking on a device that shares the host's memory, where the engine's own choice is none (PinnedPages.room): not measured there",
    "SCALLAMA_SLOT_POOL" -> "one memory shared by all sequence slots (SlotPool.chosen): with caches in one piece an answer ended early at the shortage on a 16 GB card, and models that remember in a state do not join yet",
  )

  /** Variables read in the shape of a switch that switch no speed on, each with why. */
  private val notSpeed: Map[String, String] = Map(
    "SCALLAMA_TEST_DENSE_ADMISSION" -> "a test guard that detects device allocations after split readiness",
    "SCALLAMA_ENCODER_TIMING" -> "a diagnostic: records the stages of a request, and changes no choice",
    "SCALLAMA_DENSE_TIMING"   -> "a diagnostic: prints the milliseconds of each phase of a pass and forces a fresh comparison of the routes (no saved one is used), which is a measurement and not a faster choice",
    "SCALLAMA_PROFILE"        -> "a diagnostic: times every launch to completion, which slows the run",
    "SCALLAMA_ENCODER_COSTS"  -> "a diagnostic: prints what the encoder calibration measured, and with a value (round4, round6) selects the calibration cache of an earlier build to replay it: a comparison, not a faster choice",
    "SCALLAMA_KV_GROWTH"      -> "forces the slower way of enlarging a cache, by way of host memory, for tests of that way",
    "SCALLAMA_PAGE_WRITE_NOW" -> "forces a variant that waits a layer a token, for comparisons: slower by its own description",
    "SCALLAMA_POWER_LIMIT"    -> "an override of what the card is taken to be (docs/tuning.md); the read that has the shape of a switch is tune's refusal to measure while it is set, which switches nothing on",
    "SCALLAMA_LAUNCHER"       -> "the launcher is there: it lets a requirement ask for a restart with the vector module, and chooses no kernel; a JVM started without the launcher leaves it unset",
    "SCALLAMA_HEAP"           -> "the user's limit for the Java heap: set, it keeps a dense split from starting again with the heap it needs, so it only turns something off",
    "SCALLAMA_VECTOR_RECORD"  -> "where the launcher wants the note for a restart: it says that a launcher is there to start again, and chooses no kernel",
  )

  private val switchSection = "### Switches that are not yet the engine's choice"

  private def listedSwitches: Map[String, Line] =
    RulesTables.section(RulesFiles.lines("docs/tuning.md"), switchSection).filter(_.first.startsWith("`")).map(row => row.name -> row.line).toMap

  test("every variable that the engine reads as an on switch is a listed speed switch or says why it is none") {
    val found    = RulesReads.switches(readOutsideRules(tracked.flatMap(RulesFiles.lines)), file => file.startsWith("src/main/"))
    val offences = found.filterNot((name, _) => speedSwitches.contains(name) || notSpeed.contains(name)).toSeq.sortBy(_._1).map((name, line) =>
      s"${line.where}: $name switches something on when it is set -- if that is a speed feature, put it in speedSwitches here, in the table 'Switches that are not yet the engine's choice' of docs/tuning.md and in TODO.md as a debt; if it is not, say why in notSpeed")
    val reads    = RulesReads.readers(readOutsideRules(tracked.flatMap(RulesFiles.lines)))
    val stale    = notSpeed.keys.filterNot(found.contains).toSeq.sorted.map(name => s"$name is listed here but is no longer read as an on switch: take it out") ++
      speedSwitches.keys.filterNot(name => found.contains(name) || reads.contains(name)).toSeq.sorted.map(name => s"$name is a speed switch here but nothing reads it any more: take it out")
    val both     = speedSwitches.keySet.intersect(notSpeed.keySet).toSeq.sorted.map(name => s"$name is in both lists")
    holds("docs/rules.md, R16: a variable only overrides; one that switches a feature on is listed with what stands between it and the engine's choice", offences ++ stale ++ both)
  }

  test("every speed switch is in the table of docs/tuning.md with what stands in its way, and in TODO.md as a debt") {
    requireInternalFiles("TODO.md")
    val table    = listedSwitches
    val todo     = RulesFiles.lines("TODO.md")
    val offences =
      speedSwitches.keys.toSeq.sorted.flatMap { name =>
        val row  = table.get(name)
        val said = row.map(_.text.split('|').map(_.trim).toSeq).getOrElse(Nil)
        Seq(
          Option.when(row.isEmpty)(s"$name is not a row of the table '${switchSection.drop(4)}' in docs/tuning.md"),
          Option.when(row.nonEmpty && said.lastOption.forall(_.length < 40))(s"$name: the last column of its row in docs/tuning.md does not say what stands between it and being the engine's choice"),
          Option.when(!todo.exists(line => line.text.contains(name) && line.text.toLowerCase.contains("debt")))(s"$name has no line in TODO.md that names it as a debt"),
        ).flatten
      } ++ table.keys.filterNot(speedSwitches.contains).toSeq.sorted.map(name => s"$name is in the table of switches in docs/tuning.md but not in speedSwitches here")
    holds("docs/rules.md, R16: a switch is listed in the table of docs/tuning.md and in TODO.md", offences)
  }

  test("the shape of a switch is found in its forms, and a read that turns off or takes a value is none") {
    val x = "SCALLAMA" + "_SAMPLE"
    val scala = "src/main/scala/scallama/A.scala"
    Seq(s"""sys.env.get("$x").contains("1")""", s"""sys.env.get("$x").contains("host")""", s"""sys.env.contains("$x")""",
      s"""sys.env.get("$x").exists(value => value.nonEmpty && value != "0")""", s"""Option.when(sys.env.get("$x").contains("1"))(timing)""").foreach(line =>
      assertEquals(RulesReads.switchReads(scala, line), Seq(x), line))
    Seq(s"""!sys.env.get("$x").contains("ptx")""", s"""foresight && !sys.env.get("$x").contains("0")""", s"""sys.env.get("$x").flatMap(_.toIntOption)""",
      s"""sys.env.get("$x").fold(Auto)(parse)""", s"""// sys.env.get("$x").contains("1")""", s"""def remeasure(setting: Option[String] = sys.env.get("$x"))""").foreach(line =>
      assertEquals(RulesReads.switchReads(scala, line), Nil, line))
    assertEquals(RulesReads.switchReads("tools/a.sh", s"""[ -n "$${$x:-}" ]"""), Nil)
  }
