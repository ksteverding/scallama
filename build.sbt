ThisBuild / scalaVersion := "3.10.1"
ThisBuild / organization := "scallama"
// The one place the version is set: the jar, the archive of `dist` and `scallama version` take it from here.
ThisBuild / version      := "0.1.0"

val jvmFlags = Seq(
  "--add-modules=jdk.incubator.vector",
  "--enable-native-access=ALL-UNNAMED",
  "-Xmx6g",
  "-XX:+UseParallelGC",
)

/** The commit the build is made from, with `+changes` where the tree differs from it; none outside a git checkout. */
def commitOf(dir: File): Option[String] =
  import scala.sys.process.*
  val git = Seq("git", "-C", dir.getPath)
  scala.util.Try((git ++ Seq("rev-parse", "--short=12", "HEAD")).!!(ProcessLogger(_ => ())).trim).toOption.filter(_.nonEmpty).map { commit =>
    val changed = (git ++ Seq("diff", "--quiet", "HEAD")).!(ProcessLogger(_ => ())) != 0
    if changed then s"$commit+changes" else commit
  }

lazy val cpuExpertClasspath = taskKey[File]("Writes the CPU benchmark classpath for independent JVM measurements")

lazy val dist = taskKey[File]("Packs bin/scallama, the jars, install.sh, LICENSE, NOTICE, README.md and the public docs/ into target/scallama-<version>.tar.gz")

lazy val root = project
  .in(file("."))
  .settings(
    name := "scallama",
    // A development build also fails on a warning: strict.sbt adds -Werror (docs/rules.md).
    scalacOptions ++= Seq("-deprecation", "-feature", "-Wunused:imports", "-Wvalue-discard"),
    libraryDependencies ++= Seq(
      "com.lihaoyi"   %% "upickle" % "4.4.3",
      "org.scalameta" %% "munit"   % "1.3.6" % Test,
    ),
    fork               := true,
    // Suites load models of several gigabytes onto one GPU; they must not do so at the same time.
    Test / parallelExecution := false,
    run / connectInput := true,
    javaOptions       ++= jvmFlags,
    // One test JVM runs every suite. After about 200 recompiles of a method (half the cutoff of
    // 400) HotSpot stops and keeps code with a wrong guess about a type (the decoder of
    // cpu/ExpertRows chosen by tensor type), and falls back to the interpreter there each time:
    // in the whole run the gpt-oss and qwen3:30b comparisons took 300 and 227 s instead of
    // about 65 (docs/performance.md).
    Test / javaOptions += "-XX:PerMethodRecompilationCutoff=-1",
    // Two 8K FP32 host histories for the 70B split and its scratch need
    // 5.71 GB, just above the usable heap of the ordinary 6 GiB test JVM.
    Test / javaOptions ++= sys.env.get("SCALLAMA_TEST_DENSE_TARGET").toSeq.map(_ => "-Xmx8g"),
    // ExpertKernelSuite's two replays of qwen3:30b took 3.5 times as long late in the whole run as
    // alone (180 s against 51 s), for a cause that is not the recompile cutoff, deoptimization,
    // collection or a growing number of threads (docs/performance.md). It runs in a JVM of its
    // own, after the others; sbt runs one forked group at a time. The property lets the suite
    // check that it is alone.
    Test / testGrouping := Def.uncached {
      val options = (Test / forkOptions).value
      val (alone, together) = (Test / definedTests).value.partition(_.name == "scallama.cpu.ExpertKernelSuite")
      Seq(Tests.Group("<default>", together, Tests.SubProcess(options))) ++ alone.map(suite =>
        Tests.Group(suite.name, Seq(suite), Tests.SubProcess(options.withRunJVMOptions(options.runJVMOptions :+ s"-Dscallama.test.group=${suite.name}"))))
    },
    // What a backend keeps between runs (compiled kernels, measurements) stays with the build.
    // Uncached: sbt 2 keeps a task's value in a disk cache that all checkouts of the host share,
    // under a key that has no absolute path in it, so a cached value named the folder of whichever
    // checkout filled it first (RulesSuite).
    Test / envVars     := Def.uncached(Map("SCALLAMA_CACHE_DIR" -> (target.value / "kept").getPath, "SCALLAMA_TEST_DENSE_ADMISSION" -> "1")),
    cpuExpertClasspath := Def.uncached {
      val converter = fileConverter.value
      val paths = (Test / fullClasspath).value.map(entry => converter.toPath(entry.data).toString)
      val out = baseDirectory.value / "target" / "cpu-expert-classpath"
      IO.write(out, paths.mkString(java.io.File.pathSeparator))
      out
    },
    Compile / mainClass := Some("scallama.Main"),
    // What `scallama version` prints. It is written only when it changes, so that an unchanged
    // build does not make a new jar.
    Compile / resourceGenerators += Def.task {
      val file = (Compile / resourceManaged).value / "scallama" / "version.txt"
      val text = version.value + commitOf(baseDirectory.value).fold("")(commit => s" (commit $commit)")
      if !file.exists || IO.read(file) != text then IO.write(file, text)
      Seq(file)
    }.taskValue,
    // A dirty checkout and a source archive have build identities too. A processor
    // timing depends on the Scala engine as well as on the native kernel sources.
    Compile / resourceGenerators += Def.task {
      val src = baseDirectory.value / "src" / "main" / "scala"
      val hash = java.security.MessageDigest.getInstance("SHA-256")
      def field(s: String): Unit =
        hash.update(s.getBytes(java.nio.charset.StandardCharsets.UTF_8))
        hash.update(0.toByte)
      field(scalaVersion.value)
      (Compile / scalacOptions).value.foreach(field)
      (src ** "*.scala").get().sortBy(_.getPath).foreach { source =>
        field(src.toPath.relativize(source.toPath).toString)
        hash.update(IO.readBytes(source))
      }
      val file = (Compile / resourceManaged).value / "scallama" / "processor-build.txt"
      val id = java.util.HexFormat.of().formatHex(hash.digest())
      if !file.exists || IO.read(file) != id then IO.write(file, id)
      Seq(file)
    }.taskValue,
    // A folder scallama-<version> with bin/scallama, lib/ with the jar and its dependencies,
    // LICENSE, NOTICE and README.md, packed with tar. No native code: CUDA is the user's.
    dist := Def.uncached {
      val log       = streams.value.log
      val converter = fileConverter.value
      val jars      = (Runtime / fullClasspath).value.map(entry => converter.toPath(entry.data).toFile).filter(_.getName.endsWith(".jar"))
      val folder    = s"scallama-${version.value}"
      val stage     = baseDirectory.value / "target" / "dist"
      val top       = stage / folder
      IO.delete(stage)
      IO.copyFile(baseDirectory.value / "bin" / "scallama", top / "bin" / "scallama")
      (top / "bin" / "scallama").setExecutable(true, false)
      jars.foreach(jar => IO.copyFile(jar, top / "lib" / jar.getName))
      Seq("LICENSE", "NOTICE", "README.md").foreach(name => IO.copyFile(baseDirectory.value / name, top / name))
      // The installer, and the pages the README sends a user to.
      IO.copyFile(baseDirectory.value / "install.sh", top / "install.sh")
      (top / "install.sh").setExecutable(true, false)
      // Only the public pages: what .gitattributes keeps out of the source archive stays out here too.
      val kept = IO.readLines(baseDirectory.value / ".gitattributes").map(_.trim)
        .filter(line => line.startsWith("/") && line.endsWith("export-ignore")).map(_.split("\\s+").head.stripPrefix("/"))
      val docs = baseDirectory.value / "docs"
      (docs ** "*").get().filter(_.isFile).foreach { file =>
        val path = "docs/" + IO.relativize(docs, file).getOrElse(file.getName)
        if !kept.exists(ignored => path == ignored || path.startsWith(ignored + "/")) then IO.copyFile(file, top / path)
      }
      val archive = baseDirectory.value / "target" / s"$folder.tar.gz"
      import scala.sys.process.*
      val packed = Seq("tar", "--sort=name", "--owner=0", "--group=0", "--numeric-owner", "-czf", archive.getPath, "-C", stage.getPath, folder).!
      if packed != 0 then sys.error(s"tar failed with status $packed")
      log.info(s"wrote $archive (${archive.length / 1024} KiB)")
      archive
    },
  )
