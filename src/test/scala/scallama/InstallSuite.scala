package scallama

import java.nio.file.{Files, Path}
import java.nio.file.attribute.PosixFilePermissions
import java.util.concurrent.TimeUnit
import scala.jdk.CollectionConverters.*
import scala.util.Using

/** The installer and the launcher as a damaged release and a host without HOME show them.
  * Both are shell scripts, so each case runs in a directory made for it, with stand-ins for
  * the programs they call.
  */
class InstallSuite extends munit.FunSuite:
  private val root = Path.of("").toAbsolutePath

  private val folder = FunFixture[Path](
    _ => Files.createTempDirectory("install"),
    dir => Using.resource(Files.walk(dir))(_.iterator.asScala.toList.reverse.foreach(Files.deleteIfExists(_))),
  )

  private def executable(path: Path, text: String): Unit =
    Files.createDirectories(path.getParent)
    Files.writeString(path, text)
    Files.setPosixFilePermissions(path, PosixFilePermissions.fromString("rwxr-xr-x")): Unit

  private def run(directory: Path, command: Seq[String], environment: Map[String, String]): (Int, String) =
    val builder = ProcessBuilder(command*).directory(directory.toFile).redirectErrorStream(true)
    for name <- Seq("HOME", "XDG_CACHE_HOME", "SCALLAMA_CACHE_DIR", "PREFIX", "JAVA_HOME", "CUDA_HOME", "CUDA_PATH") do
      builder.environment().remove(name): Unit
    for (name, value) <- environment do builder.environment().put(name, value): Unit
    val process = builder.start()
    val said    = String(process.getInputStream.readAllBytes())
    val ended   = process.waitFor(60, TimeUnit.SECONDS)
    if !ended then process.destroyForcibly(): Unit
    (if ended then process.exitValue() else -1, said)

  private def stubs(dir: Path): Path =
    val bin = Files.createDirectories(dir.resolve("stubs"))
    executable(bin.resolve("java"), "#!/bin/bash\nif [[ \"${1:-}\" == -version ]]; then echo 'openjdk version \"25.0.1\"'; fi\nexit 0\n")
    executable(bin.resolve("nvidia-smi"), "#!/bin/bash\nexit 1\n")
    bin

  private def pathWith(stubs: Path): String = s"$stubs:${sys.env("PATH")}"

  private def release(dir: Path, jars: Seq[String]): Path =
    val at = Files.createDirectories(dir.resolve("release"))
    Files.copy(root.resolve("install.sh"), at.resolve("install.sh"))
    executable(at.resolve("bin/scallama"), "#!/bin/bash\nexit 0\n")
    Files.createDirectories(at.resolve("lib"))
    for jar <- jars do Files.writeString(at.resolve("lib").resolve(jar), "")
    at

  private def launcher(dir: Path): Path =
    val at = Files.createDirectories(dir.resolve("launcher"))
    Files.createDirectories(at.resolve("bin"))
    Files.copy(root.resolve("bin/scallama"), at.resolve("bin/scallama"))
    Files.createDirectories(at.resolve("lib"))
    Files.writeString(at.resolve("lib/scallama_3-test.jar"), "")
    Files.createDirectories(at.resolve("jdk/bin"))
    Files.writeString(at.resolve("jdk/release"), "JAVA_VERSION=\"25.0.1\"\n")
    executable(at.resolve("jdk/bin/java"), "#!/bin/bash\nexit 0\n")
    at

  private def install(dir: Path, prefix: Path): Path =
    val at = release(dir, Seq("scallama_3-0.1.0.jar"))
    val (status, said) = run(at, Seq("bash", "install.sh"),
      Map("PREFIX" -> prefix.toString, "SCALLAMA_CACHE_DIR" -> "", "PATH" -> pathWith(stubs(dir))))
    assertEquals(status, 0, said)
    prefix.resolve("share/scallama/0.1.0")

  folder.test("a release with no jar refuses before it removes an installed version") { dir =>
    val at     = release(dir, Nil)
    val prefix = dir.resolve("prefix")
    val old    = Files.createDirectories(prefix.resolve("share/scallama/0.0.1"))
    Files.writeString(old.resolve("marker"), "old")
    val (status, said) = run(at, Seq("bash", "install.sh"),
      Map("PREFIX" -> prefix.toString, "XDG_CACHE_HOME" -> dir.resolve("cache").toString, "PATH" -> pathWith(stubs(dir))))
    assertNotEquals(status, 0, said)
    assert(said.contains("no scallama_3-VERSION.jar") && said.contains("damaged"), said)
    assertEquals(Files.readString(old.resolve("marker")), "old")
    assert(!Files.exists(prefix.resolve("share/scallama/0.1.0.part")), "a staging directory was left")
  }

  folder.test("a jar name that gives no version is a damaged release too") { dir =>
    val at     = release(dir, Seq("scallama_3-.jar"))
    val prefix = dir.resolve("prefix")
    val old    = Files.createDirectories(prefix.resolve("share/scallama/0.0.1"))
    Files.writeString(old.resolve("marker"), "old")
    val (status, said) = run(at, Seq("bash", "install.sh"),
      Map("PREFIX" -> prefix.toString, "XDG_CACHE_HOME" -> dir.resolve("cache").toString, "PATH" -> pathWith(stubs(dir))))
    assertNotEquals(status, 0, said)
    assert(said.contains("does not name a version") && said.contains("damaged"), said)
    assertEquals(Files.readString(old.resolve("marker")), "old")
  }

  folder.test("with HOME unset, PREFIX and XDG_CACHE_HOME say where things go") { dir =>
    val at     = release(dir, Seq("scallama_3-0.1.0.jar"))
    val prefix = dir.resolve("prefix")
    val stub   = stubs(dir)
    val (status, said) = run(at, Seq("bash", "install.sh"),
      Map("PREFIX" -> prefix.toString, "XDG_CACHE_HOME" -> dir.resolve("cache").toString, "PATH" -> pathWith(stub)))
    assertEquals(status, 0, said)
    assert(Files.isRegularFile(prefix.resolve("share/scallama/0.1.0/bin/scallama")), said)
    // Without PREFIX, the installer says which variable to give instead of ending on HOME.
    val (noPrefix, noPrefixSaid) = run(at, Seq("bash", "install.sh"),
      Map("XDG_CACHE_HOME" -> dir.resolve("cache").toString, "PATH" -> pathWith(stub)))
    assertEquals(noPrefix, 1, noPrefixSaid)
    assert(noPrefixSaid.contains("HOME is not set") && noPrefixSaid.contains("PREFIX"), noPrefixSaid)
    // Without a cache home, it says XDG_CACHE_HOME rather than reading a path from the root.
    val (noCache, noCacheSaid) = run(at, Seq("bash", "install.sh"),
      Map("PREFIX" -> dir.resolve("other").toString, "PATH" -> pathWith(stub)))
    assertEquals(noCache, 1, noCacheSaid)
    assert(noCacheSaid.contains("XDG_CACHE_HOME"), noCacheSaid)
  }

  folder.test("uninstall through a symlink removes the linked installation") { dir =>
    val prefix = dir.resolve("prefix")
    val installed = install(dir, prefix)
    val home = dir.resolve("home")
    val other = Files.createDirectories(home.resolve(".local/share/scallama/0.1.0"))
    val marker = Files.writeString(other.resolve("marker"), "other installation")
    val symlink = Files.createSymbolicLink(dir.resolve("uninstall"), installed.resolve("install.sh"))

    val (status, said) = run(dir, Seq("bash", symlink.toString, "--uninstall"), Map("HOME" -> home.toString))
    assertEquals(status, 0, said)
    assert(Files.exists(marker), said)
    assert(!Files.exists(installed), said)
    assert(!Files.isSymbolicLink(prefix.resolve("bin/scallama")), said)
  }

  folder.test("uninstall with an extra argument leaves the installation and cache intact") { dir =>
    val home = dir.resolve("home")
    val prefix = home.resolve(".local")
    val installed = install(dir, prefix)
    val cache = Files.createDirectories(home.resolve(".cache/scallama"))
    val marker = Files.writeString(cache.resolve("marker"), "cached")

    val (_, said) = run(installed, Seq("bash", "install.sh", "--uninstall", "--help"), Map("HOME" -> home.toString))
    assert(Files.isSymbolicLink(prefix.resolve("bin/scallama")), said)
    assert(Files.exists(installed.resolve("install.sh")), said)
    assert(Files.exists(marker), said)
  }

  folder.test("the launcher runs with no HOME when a cache home is given") { dir =>
    val at     = launcher(dir)
    val stub   = stubs(dir)
    val base   = Map("JAVA_HOME" -> at.resolve("jdk").toString, "PATH" -> pathWith(stub))
    val (xdg, xdgSaid) = run(at, Seq("bash", "bin/scallama", "list"), base + ("XDG_CACHE_HOME" -> dir.resolve("cache").toString))
    assertEquals(xdg, 0, xdgSaid)
    val (explicit, explicitSaid) = run(at, Seq("bash", "bin/scallama", "list"), base + ("SCALLAMA_CACHE_DIR" -> dir.resolve("explicit").toString))
    assertEquals(explicit, 0, explicitSaid)
    val (none, noneSaid) = run(at, Seq("bash", "bin/scallama", "list"), base)
    assertEquals(none, 1, noneSaid)
    assert(noneSaid.contains("XDG_CACHE_HOME"), noneSaid)
  }
