package scallama

import scallama.backend.HeapMemory
import scallama.sampling.JsonGrammar

/** The listener's immutable startup snapshot. Byte budgets are in bytes, and time fields
  * include their unit in the name. Later validation and streaming stages use the same configuration.
  */
private[scallama] final case class ServingLimits(
    postPermits: Int, getPermits: Int, bodyBytes: Int, queuedCommands: Int, queueSeconds: Int, retrySeconds: Int,
    transferStartSeconds: Int, transferBytesPerSecond: Int, workSeconds: Int, streamWriteSeconds: Int, peerPollMillis: Int,
    handoverEntries: Int, handoverBytes: Long, responseBytes: Long, preparationBytes: Long, jsonDepth: Int,
    promptUnits: Int, pixels: Long, samples: Long, videoParts: Int,
) extends MediaLimits:
  def requestPreparation: Long = ServingLimits.requestPreparation(preparationBytes, postPermits)
  override def frameBytes: Long = super.frameBytes.min(requestPreparation)
  def transferSeconds(bytes: Long): Long = transferStartSeconds + Math.ceilDiv(bytes, transferBytesPerSecond.toLong)

  def report: String = productElementNames.zip(productIterator).map((name, value) => s"$name=$value").mkString(" ") +
    s" requestPreparation=$requestPreparation frameBytes=$frameBytes imageSourcePixels=$imageSourcePixels audioSourceVisits=$audioSourceVisits videoSourcePixels=$videoSourcePixels"

private[scallama] object ServingLimits:
  private def requestPreparation(pool: Long, posts: Int): Long =
    if posts == 1 then pool else pool - (pool / 8).min(64L << 10)

  /** UTF-16 units that a rendered prompt may take per position of the served context. A token
    * of ordinary text or code is about four, so a full context still passes the cheap check
    * before the tokenizer. The tokenizer then counts the positions themselves.
    */
  val PromptUnitsPerPosition = 8L

  def resolve(source: HeapMemory = HeapMemory.live, env: Map[String, String] = sys.env, minimumPart: Long = 0, context: Int = 0): ServingLimits =
    resolve(source.afterCollection, env, minimumPart, context)

  def resolve(heap: Long, env: Map[String, String]): ServingLimits = resolve(heap, env, 0, 0)

  def resolve(heap: Long, env: Map[String, String], minimumPart: Long): ServingLimits = resolve(heap, env, minimumPart, 0)

  def resolve(heap: Long, env: Map[String, String], minimumPart: Long, context: Int): ServingLimits =
    val mib = 1L << 20
    def field(key: String, default: Long, min: Long, max: Long): Long =
      env.get(key).fold(default)(value => value.toLongOption.filter(n => n >= min && n <= max)
        .getOrElse(throw IllegalArgumentException(s"$key must be an integer from $min to $max")))
    def number(key: String, default: Long, min: Int, max: Long): Int =
      field(key, default, min, max.min(Int.MaxValue)).toInt
    require(heap >= (128L << 10), "at least 128 KiB of serving headroom is required")
    val posts = number("SCALLAMA_SERVE_POST_PERMITS", 64L.min(heap / (8 * mib)).max(1), 1, 1024L.min(heap / 4096))
    val preparation = field("SCALLAMA_SERVE_PREPARATION_BYTES", heap / 2, 64L << 10, heap)
    val bodyMax = (requestPreparation(preparation, posts) / 2).min(Int.MaxValue - 1)
    val work = number("SCALLAMA_SERVE_WORK_SECONDS", 300, 1, 3600)
    val entries = number("SCALLAMA_SERVE_HANDOVER_ENTRIES", 256, 1, 4096)
    val minimum = minimumPart.max(48L << 10)
    val payload = field("SCALLAMA_SERVE_HANDOVER_BYTES", mib.min(heap / (8L * posts)).max(minimum), minimum, heap / posts)
    require(payload <= heap / posts - OutputHandover.storage(entries),
      "SCALLAMA_SERVE_HANDOVER_ENTRIES and SCALLAMA_SERVE_HANDOVER_BYTES exceed the aggregate serving headroom")
    ServingLimits(posts, number("SCALLAMA_SERVE_GET_PERMITS", 8, 1, 1024),
      number("SCALLAMA_SERVE_BODY_BYTES", (32 * mib).min(heap / (4L * posts)).min(bodyMax), 1024, bodyMax),
      number("SCALLAMA_SERVE_QUEUED_COMMANDS", posts, 1, 1024),
      number("SCALLAMA_SERVE_QUEUE_SECONDS", work, 1, 3600), number("SCALLAMA_SERVE_RETRY_SECONDS", 1, 1, 3600),
      number("SCALLAMA_SERVE_TRANSFER_START_SECONDS", 60, 1, 3600), number("SCALLAMA_SERVE_TRANSFER_BYTES_PER_SECOND", 32768, 1024, Int.MaxValue),
      work, number("SCALLAMA_SERVE_STREAM_WRITE_SECONDS", 10, 1, 3600), number("SCALLAMA_SERVE_PEER_POLL_MILLIS", 50, 1, 60000),
      entries, payload,
      field("SCALLAMA_SERVE_RESPONSE_BYTES", heap / 2, 8192, heap), preparation,
      number("SCALLAMA_SERVE_JSON_DEPTH", JsonGrammar.maxDepth, 4, JsonGrammar.maxDepth),
      number("SCALLAMA_SERVE_PROMPT_UNITS", (256L << 10).max(PromptUnitsPerPosition * context).min(preparation / 64), 64, preparation / Preparation.BytesPerPromptUnit),
      field("SCALLAMA_SERVE_PIXELS", 32000000L.min(preparation / Preparation.BytesPerPixel), 1, MediaLimits.standalone.imageSourcePixels),
      field("SCALLAMA_SERVE_SAMPLES", 2880000L.min(preparation / Preparation.BytesPerSample), 1, Int.MaxValue / 4),
      number("SCALLAMA_SERVE_VIDEO_PARTS", 64, 1, 4096))
