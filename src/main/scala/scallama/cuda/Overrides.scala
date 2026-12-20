package scallama.cuda

/** What a test or a comparison names in place of the backend's own choice, by an argument
  * or for a whole process by an environment variable. A name that is not known is refused,
  * with what is known: a comparison that ran with a word the engine ignored would compare
  * nothing and say otherwise.
  */
private object Overrides:
  /** The names a way can be given by, for the overrides whose ways are not an enumeration of their own:
    * the documents list the same names (`docs/tuning.md`), which `TuningOptionsSuite` holds.
    */
  val expertWays: Array[String]         = Array("host", "slots", "by-use", "cpu", "upload", "float", "q8", "q8-32")
  val pagedAttentionWays: Array[String] = Array("gather", "direct")
  val q8AttentionWays: Array[String]    = Array("positions", "key-heads")

  /** The way that is named in place of the backend's own choice: by `asked`, or for the
    * whole process by the environment variable `SCALLAMA_PRODUCTS`, `SCALLAMA_ATTENTION` or
    * `SCALLAMA_PAGED_ATTENTION`.
    */
  def named[A](what: String, asked: Option[String], ways: Array[A])(name: A => String): Option[A] =
    asked.orElse(sys.env.get(s"SCALLAMA_${what.toUpperCase}")).filter(_.nonEmpty).flatMap { wanted =>
      val found = ways.find(name(_) == wanted)
      require(found.isDefined, s"$what by '$wanted' is not known: there is ${ways.map(name).mkString(", ")}")
      found
    }

  /** What the card is to be taken for, where that is said: by `asked`, or by
    * `SCALLAMA_POWER_LIMIT`, which is `throttled` (the rules for a card that its power limit
    * throttles) or `free` (everything measured). Either also turns off the comparison of the
    * two at work (`Adaptive`), so that each is what it says.
    */
  def throttled(asked: Option[Boolean], variable: Option[String] = sys.env.get("SCALLAMA_POWER_LIMIT")): Option[Boolean] =
    asked.orElse(variable.filter(_.nonEmpty).map { said =>
      require(said == "throttled" || said == "free", s"SCALLAMA_POWER_LIMIT=$said is not known: it is 'throttled' (the rules for a throttled card) or 'free' (everything measured)")
      said == "throttled"
    })

  /** Whether the float16 rows kernel is forced (`1`) or disabled (`0`), by `asked` or by
    * `SCALLAMA_HALF_ROWS`; either takes the float16 tiles out. Anything else is no choice.
    */
  def halfRows(asked: Option[Boolean], variable: Option[String] = sys.env.get("SCALLAMA_HALF_ROWS")): Option[Boolean] =
    asked.orElse(variable.filter(_.nonEmpty).flatMap { case "0" => Some(false); case "1" => Some(true); case _ => None })

  /** A fixed pool for comparing CPU expert products on the same device and checkpoint. */
  def expertCacheBytes(asked: Option[Long], mib: Option[String] = sys.env.get("SCALLAMA_EXPERT_CACHE_MIB")): Option[Long] =
    asked.orElse(mib.filter(_.nonEmpty).map { raw =>
      val size = raw.toLongOption.filter(n => n >= 0 && n <= (Long.MaxValue >> 20))
      size.getOrElse(throw IllegalArgumentException(s"SCALLAMA_EXPERT_CACHE_MIB needs a nonnegative size in MiB, got '$raw'")) << 20
    })
