package scallama.cuda

/** An expert route selected at startup. The first three are available only to tests. */
private[cuda] enum ExpertWay(val name: String):
  case Host    extends ExpertWay("host")
  case Slots   extends ExpertWay("slots")
  case ByUse   extends ExpertWay("by-use")
  case Cpu     extends ExpertWay("cpu")
  case Upload  extends ExpertWay("upload")
  case Float   extends ExpertWay("float")
  case Q8      extends ExpertWay("q8")
  case Q8Per32 extends ExpertWay("q8-32")

  def usesCpu: Boolean = this match
    case Cpu | Float | Q8 | Q8Per32 => true
    case Host | Slots | ByUse | Upload => false

/** What a test or a comparison names in place of the backend's own choice, by an argument or
  * for a whole process by an environment variable. An unknown name is refused, and the error
  * lists the known names. A comparison that ran with a word the engine ignored would compare
  * nothing and report a result anyway.
  */
private object Overrides:
  /** The names a way can be given by, for overrides whose ways are not an enumeration of their
    * own. The documents list the same names (`docs/tuning.md`), and `TuningOptionsSuite` checks
    * them.
    */
  val pagedAttentionWays: Array[String] = Array("gather", "direct")
  val q8AttentionWays: Array[String]    = Array("positions", "key-heads")

  /** The simple routings that tests hold the routes of the engine against. They are named by an
    * argument only, not by a variable. `host`: the host chooses the experts in every layer.
    * `slots`: several rows are not put in the order of their experts, and every expert slot
    * reads its expert for itself. `by-use`: the host chooses and makes the groups whatever the
    * rows; the experts come to the device as they are needed, not at the start.
    */
  val expertRoutings: Array[ExpertWay] = Array(ExpertWay.Host, ExpertWay.Slots, ExpertWay.ByUse)
  val expertWays: Array[ExpertWay] = Array(ExpertWay.Cpu, ExpertWay.Upload, ExpertWay.Float, ExpertWay.Q8, ExpertWay.Q8Per32)

  def expertWay(asked: Option[String]): Option[ExpertWay] =
    asked.flatMap(name => expertRoutings.find(_.name == name)).orElse(named("experts", asked, expertWays)(_.name))

  /** The way that is named in place of the backend's own choice: by `asked`, or for the whole
    * process by the environment variable `SCALLAMA_<WHAT>` (`what` in capitals).
    */
  def named[A](what: String, asked: Option[String], ways: Array[A])(name: A => String): Option[A] =
    asked.orElse(sys.env.get(s"SCALLAMA_${what.toUpperCase}")).filter(_.nonEmpty).flatMap { wanted =>
      val found = ways.find(name(_) == wanted)
      require(found.isDefined, s"$what by '$wanted' is not known: there is ${ways.map(name).mkString(", ")}")
      found
    }

  /** What to assume about the card where that is given: by `asked`, or by
    * `SCALLAMA_POWER_LIMIT`, which is `throttled` (the rules for a card whose power limit
    * throttles it) or `free` (everything measured). Either value also turns off the comparison
    * of the two modes while serving (`Adaptive`), so that each does what it says.
    */
  def throttled(asked: Option[Boolean], variable: Option[String] = sys.env.get("SCALLAMA_POWER_LIMIT")): Option[Boolean] =
    asked.orElse(variable.filter(_.nonEmpty).map { said =>
      require(said == "throttled" || said == "free", s"SCALLAMA_POWER_LIMIT=$said is not known: it is 'throttled' (the rules for a throttled card) or 'free' (everything measured)")
      said == "throttled"
    })

  /** Whether the float16 rows kernel is forced (`1`) or disabled (`0`), by `asked` or by
    * `SCALLAMA_HALF_ROWS`. Either takes the float16 tiles out. Any other value is no choice.
    */
  def halfRows(asked: Option[Boolean], variable: Option[String] = sys.env.get("SCALLAMA_HALF_ROWS")): Option[Boolean] =
    asked.orElse(variable.filter(_.nonEmpty).flatMap { case "0" => Some(false); case "1" => Some(true); case _ => None })

  /** A fixed pool for comparing CPU expert products on the same device and checkpoint. */
  def expertCacheBytes(asked: Option[Long], mib: Option[String] = sys.env.get("SCALLAMA_EXPERT_CACHE_MIB")): Option[Long] =
    asked.orElse(mib.filter(_.nonEmpty).map { raw =>
      val size = raw.toLongOption.filter(n => n >= 0 && n <= (Long.MaxValue >> 20))
      size.getOrElse(throw IllegalArgumentException(s"SCALLAMA_EXPERT_CACHE_MIB needs a nonnegative size in MiB, got '$raw'")) << 20
    })
