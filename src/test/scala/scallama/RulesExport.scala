package scallama

import java.net.URLDecoder
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, LinkOption, Path, StandardCopyOption}
import java.util.zip.ZipFile
import scala.jdk.CollectionConverters.*
import scala.util.{Try, Using}

/** Ask Git what it would export from the working files, including new files that can be
  * added. A temporary index gives Git a tree to archive without a commit or changes to the
  * checkout. The same check works in an unpacked source archive.
  */
object RulesExport:
  /** @param files         the files of the source archive
    * @param internalLinks links from them to what the archive leaves out
    * @param unpackedLinks links from a page of the packed archive (`sbt dist`) to a file of the source archive that it does not hold
    */
  final case class Archive(files: Set[String], internalLinks: Seq[String], unpackedLinks: Seq[String])

  /** What `sbt dist` packs beside the jars: the README, the public pages, and the files they may link to. */
  private def packed(file: String): Boolean =
    file.startsWith("docs/") || Set("README.md", "LICENSE", "NOTICE", "install.sh", "bin/scallama")(file)

  private val inlineLink = """\]\(\s*(?:<([^>\r\n]+)>|([^\s)]+))""".r
  private val referenceLink = """(?m)^ {0,3}\[[^\]\n]+\]:[ \t]*\n?[ \t]*(?:<([^>\r\n]+)>|([^\s]+))""".r
  private val htmlTag = """<[A-Za-z][^<>]*>""".r
  private val htmlAttribute = """(?i)\s(href|src|srcset)\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s>]+))""".r
  private val repositoryUrl = """https?://(?:www\.)?github\.com/[^/]+/scallama/(?:blob|tree|raw)/[^/]+/(.+)""".r
  private val rawRepositoryUrl = """https?://raw\.githubusercontent\.com/[^/]+/scallama/[^/]+/(.+)""".r
  private val external = """^(?:[A-Za-z][A-Za-z0-9+.-]*:|//)""".r

  private def target(source: String, destination: String): Option[String] =
    val path = destination.takeWhile(c => c != '#' && c != '?')
    val local = Try {
      val decoded = URLDecoder.decode(path.replace("+", "%2B"), UTF_8)
      decoded match
        case repositoryUrl(rest)    => Some(Path.of(rest))
        case rawRepositoryUrl(rest) => Some(Path.of(rest))
        case p if p.isEmpty || external.findFirstIn(p).nonEmpty => None
        case p if p.startsWith("/") => Some(Path.of(p.dropWhile(_ == '/')))
        case p                     => Some(Path.of(source).resolveSibling(p))
    }.toOption.flatten
    local.map(_.normalize.toString).filter(p => p.nonEmpty && p != ".." && !p.startsWith("../"))

  private def links(file: String): Seq[(String, String)] =
    def link(destination: String, line: Int): Option[(String, String)] =
      target(file, destination).map(path => (path, s"$file:$line: links to $path"))

    if Files.isSymbolicLink(Path.of(file)) then link(Files.readSymbolicLink(Path.of(file)).toString, 1).toSeq
    else RulesFiles.text(file).toSeq.flatMap { text =>
      val markdown = Seq(inlineLink, referenceLink).iterator.flatMap(_.findAllMatchIn(text)).map { hit =>
        (hit.start, hit.subgroups.find(_ != null).toSeq)
      }
      val html = htmlTag.findAllMatchIn(text).flatMap { tag =>
        htmlAttribute.findAllMatchIn(tag.matched).map { attr =>
          val value = attr.subgroups.drop(1).find(_ != null).getOrElse("")
          val destinations =
            if attr.group(1).equalsIgnoreCase("srcset") then value.split(',').toSeq.map(_.trim.takeWhile(!_.isWhitespace))
            else Seq(value)
          (tag.start + attr.start, destinations)
        }
      }
      (markdown ++ html).flatMap { (start, destinations) =>
        val number = text.iterator.take(start).count(_ == '\n') + 1
        destinations.flatMap(link(_, number))
      }.toVector
    }

  private def git(dir: Path, args: String*)(input: Option[Path] = None): String =
    val command = ProcessBuilder(("git" +: args)*).directory(dir.toFile)
    val env = command.environment()
    Seq("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE").foreach(env.remove)
    env.put("GIT_CONFIG_GLOBAL", "/dev/null")
    env.put("GIT_CONFIG_NOSYSTEM", "1")
    env.put("GIT_ATTR_NOSYSTEM", "1")
    input.foreach(file => command.redirectInput(file.toFile))
    command.redirectErrorStream(true)
    val process = command.start()
    val output = Using.resource(process.getInputStream)(_.readAllBytes())
    val status = process.waitFor()
    require(status == 0, s"git ${args.mkString(" ")} exited $status: ${String(output, UTF_8)}")
    String(output, UTF_8)

  private def ancestors(name: String): Seq[String] =
    Iterator.iterate(Option(Path.of(name)))(_.flatMap(p => Option(p.getParent)))
      .takeWhile(_.nonEmpty).flatten.map(_.toString).toVector

  lazy val archive: Archive =
    val temp = Files.createTempDirectory("rules-export")
    try
      val repo = Files.createDirectory(temp.resolve("source"))
      RulesFiles.candidates.foreach { file =>
        val copy = repo.resolve(file)
        Files.createDirectories(copy.getParent)
        Files.copy(Path.of(file), copy, LinkOption.NOFOLLOW_LINKS, StandardCopyOption.COPY_ATTRIBUTES)
      }
      git(repo, "init", "-q")()
      git(repo, "add", "--force", "--", ".")()
      val tree = git(repo, "write-tree")().trim
      val zip = temp.resolve("source.zip")
      git(repo, "archive", "--format=zip", s"--output=$zip", tree)()
      val files = Using.resource(ZipFile(zip.toFile)) { archive =>
        archive.entries.asScala.filterNot(_.isDirectory).map(_.getName).toSet
      }
      val linked = files.toVector.sorted.map(file => file -> links(file))
      val references = linked.flatMap((_, found) => found)
      def among(some: Set[String])(path: String) = some.exists(file => file == path || file.startsWith(path + "/"))
      val unpacked = linked.collect { case (page, found) if packed(page) => found }.flatten.collect {
        case (path, where) if among(files)(path) && !among(files.filter(packed))(path) => where
      }
      val queries = temp.resolve("paths")
      val paths = references.flatMap((path, _) => ancestors(path)).distinct
      Files.writeString(queries, paths.map(_ + '\u0000').mkString)
      val attributes = git(repo, "check-attr", "--cached", "--stdin", "-z", "export-ignore")(Some(queries))
      val ignored = attributes.split('\u0000').grouped(3).collect { case Array(path, _, "set") => path }.toSet
      Archive(files, references.collect { case (path, where) if ancestors(path).exists(ignored) => where }.distinct, unpacked.distinct)
    finally
      Using.resource(Files.walk(temp))(_.iterator.asScala.toVector.reverse.foreach(Files.deleteIfExists))
