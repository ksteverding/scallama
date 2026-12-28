package scallama.server

import scallama.{Engine, Histogram}

/** Renders an engine's [[scallama.Metrics]] for people as JSON and for scrapers as the
  * Prometheus text format.
  */
object MetricsReport:

  /** An engine binds its report format once its scheduler has started. */
  private[scallama] class Format(proposalHelp: String, timeHelp: String):
    def json(engine: Engine): ujson.Obj = summary(engine)
    def prometheus(engine: Engine): String =
      val m = engine.metrics
      val drafted = m.draftedTokens.sum()
      val accepted = m.acceptedDrafts.sum()
      val report = scrape(engine, proposalHelp, timeHelp, drafted, accepted)
      appendAliases(report, drafted, accepted)
      report.result()

    protected def appendAliases(report: StringBuilder, drafted: Long, accepted: Long): Unit = ()

  private object Ordinary extends Format("Tokens proposed by the draft model.", "Time spent proposing draft tokens.")

  private object Lookup extends Format("Tokens proposed from the request's own text.", "Model proposal time in seconds. Excludes prompt lookup."):
    override def json(engine: Engine): ujson.Obj =
      val report = summary(engine)
      val tokens = report("tokens")
      tokens("lookup_drafted") = tokens("drafted")
      tokens("lookup_accepted") = tokens("drafts_accepted")
      report

    override protected def appendAliases(report: StringBuilder, drafted: Long, accepted: Long): Unit =
      metric(report, "lookup_draft_tokens_total", "counter", "Tokens proposed from the request's own text.")("" -> drafted.toDouble)
      metric(report, "lookup_draft_tokens_accepted_total", "counter", "Lookup proposals that the main model kept.")("" -> accepted.toDouble)

  private[scallama] def format(lookup: Boolean): Format = if lookup then Lookup else Ordinary
  def json(engine: Engine): ujson.Obj = engine.reportFormat.json(engine)
  def prometheus(engine: Engine): String = engine.reportFormat.prometheus(engine)

  /** A summary with rates and percentiles worked out. Percentiles cover the most recent
    * requests (up to 1,024). Totals count from the start of the process.
    */
  private def summary(engine: Engine): ujson.Obj =
    val m = engine.metrics
    val o = m.occupancy
    def latency(h: Histogram): ujson.Value =
      h.quantiles(0.5, 0.95, 0.99) match
        case Seq(p50, p95, p99) => ujson.Obj("count" -> h.count.toDouble, "mean" -> round(h.sum / h.count), "p50" -> round(p50), "p95" -> round(p95), "p99" -> round(p99))
        case _                  => ujson.Obj("count" -> 0)
    val passes = m.passes.sum()
    ujson.Obj(
      "model"          -> engine.modelName,
      "backend"        -> engine.backendName,
      "encoder_device_error" -> engine.encoderDeviceError.fold[ujson.Value](ujson.Null)(ujson.Str(_)),
      "encoder_cpu_fallback_texts" -> engine.encoderCpuFallbacks.toDouble,
      "assistant_mode" -> engine.assistantMode,
      "assistant_left_out" -> engine.assistantLeftOut.fold[ujson.Value](ujson.Null)(ujson.Str(_)),
      "uptime_seconds" -> round(m.uptimeSeconds),
      "requests" -> ujson.Obj(
        "active"            -> o.active,
        "waiting"           -> o.waiting,
        "completed"         -> (m.stopped.sum() + m.limited.sum()).toDouble,
        "finished_by_stop"  -> m.stopped.sum().toDouble,
        "finished_by_limit" -> m.limited.sum().toDouble,
        "failed"            -> m.failed.sum().toDouble,
        "rejected"          -> m.rejected.sum().toDouble,
      ),
      "tokens" -> ujson.Obj(
        "prompt"                   -> m.promptTokens.sum().toDouble,
        "prompt_cached"            -> m.cachedTokens.sum().toDouble,
        "completion"               -> m.completionTokens.sum().toDouble,
        "cache_hit_ratio"          -> round(m.cacheHitRatio),
        "drafted"                  -> m.draftedTokens.sum().toDouble,
        "drafts_accepted"          -> m.acceptedDrafts.sum().toDouble,
        "verify_passes"            -> m.verifyPasses.sum().toDouble,
        "draft_seconds"            -> m.draftNanos.sum() / 1e9,
        "verify_seconds"           -> m.verifyNanos.sum() / 1e9,
        "per_second_last_minute"   -> round(m.recentTokensPerSecond()),
        "per_second_last_10s"      -> round(m.recentTokensPerSecond(10)),
      ),
      "seconds" -> ujson.Obj(
        "queue_wait"          -> latency(m.queueWait),
        "prompt_evaluation"   -> latency(m.promptEval),
        "time_to_first_token" -> latency(m.firstToken),
        "request_duration"    -> latency(m.duration),
      ),
      "tokens_per_second_per_request" -> latency(m.generationSpeed),
      "slots" -> ujson.Obj(
        "configured"            -> o.slots,
        "allocated"             -> o.slotsCreated,
        "busy"                  -> o.active,
        "context_positions"     -> engine.slotContext,
        "cache_positions_used"  -> o.cachedPositions.toDouble,
        "cache_positions_total" -> o.cachePositions.toDouble,
        "cache_fill_ratio"      -> round(if o.cachePositions == 0 then 0 else o.cachedPositions.toDouble / o.cachePositions),
        "cache_bytes"           -> o.cacheBytes.toDouble,
        "cache_bytes_on_host"   -> o.stowedBytes.toDouble,
        "cache_type"            -> engine.kvCacheFormat,
        "prefix_sharing"        -> engine.prefixSharing,
        "prefix_sharing_mode"   -> engine.sharingChoice.mode,
        "prefix_sharing_unmet"  -> engine.prefixSharingUnmet,
        "prefix_sharing_leaves_out" -> engine.prefixSharingLeavesOut,
        "prefix_copies"         -> engine.sharingChoice.copies,
        "stable_batching_unmet" -> engine.stableBatchingUnmet,
        "paged_attention"       -> ujson.Obj(
          "direct_rows" -> o.pagedAttention.directRows.toDouble,
          "gathered_rows" -> o.pagedAttention.gatheredRows.toDouble,
          "batches" -> o.pagedAttention.batches.toDouble,
        ),
      ),
      // The store of parked conversations. It is null where the store is switched off, and
      // `unmet` gives the reason where the engine cannot have one.
      "parked_conversations" -> engine.parkedIn.fold[ujson.Value](ujson.Null)(_.fold(
        why => ujson.Obj("unmet" -> why),
        _ => ujson.Obj(
          "host_bytes"      -> o.parked.bytes.toDouble,
          "budget_bytes"    -> o.parked.budget.toDouble,
          "pages"           -> o.parked.pages.toDouble,
          "lookups"         -> o.parked.lookups.toDouble,
          "hits"            -> o.parked.hits.toDouble,
          "misses"          -> (o.parked.lookups - o.parked.hits).toDouble,
          "tokens_restored" -> o.parked.restored.toDouble,
          "tokens_parked"   -> o.parked.parked.toDouble,
          "pages_evicted"   -> o.parked.evicted.toDouble,
        ),
      )),
      "passes" -> ujson.Obj(
        "scope"                 -> "ordinary_scheduler_batches",
        "count"                 -> passes.toDouble,
        "tokens_per_pass"       -> round(if passes == 0 then 0 else m.passRows.sum().toDouble / passes),
        "sequences_per_pass"    -> round(if passes == 0 then 0 else m.passSeqs.sum().toDouble / passes),
        "busy_ratio"            -> round(m.passNanos.sum() / 1e9 / m.uptimeSeconds),
      ),
      // What the backend found out while serving: whether the power limit throttles the card,
      // and the set in use for a few requests in each state of the card.
      "choices" -> ujson.Arr.from(engine.backendAfterWork.map(ujson.Str(_))),
      "device_memory" -> o.deviceMemory.fold[ujson.Value](ujson.Null)(memory =>
        ujson.Obj("free_bytes" -> memory.free.toDouble, "total_bytes" -> memory.total.toDouble, "used_ratio" -> round(1 - memory.free.toDouble / memory.total))
      ),
      "expert_cache" -> o.expertCache.fold[ujson.Value](ujson.Null)(u =>
        ujson.Obj(
          "cached_bytes"   -> u.cachedBytes.toDouble,
          "total_bytes"    -> u.totalBytes.toDouble,
          "found"          -> u.found.toDouble,
          "chosen"         -> u.chosen.toDouble,
          "loaded"         -> u.loaded.toDouble,
          "staged"         -> u.staged.toDouble,
          "admitted"       -> u.admitted.toDouble,
          "uploaded_bytes" -> u.uploadedBytes.toDouble,
          "resident_uses"  -> u.residentUses.toDouble,
          "decode_resident_uses" -> u.decodeResident.toDouble,
          "decode_uses"    -> u.decodeUses.toDouble,
          "cpu_uses"       -> u.cpuUses.toDouble,
          "streamed_uses"  -> u.streamedUses.toDouble,
          "promoted_bytes" -> u.promotedBytes.toDouble,
          "uses"           -> u.uses.toDouble,
          "found_ratio"    -> round(u.hitRatio),
        )
      ),
    )

  /** The JSON summary laid out for reading in a terminal. */
  def text(stats: ujson.Value): String =
    val (r, k, slots, p) = (stats("requests"), stats("tokens"), stats("slots"), stats("passes"))
    def n(v: ujson.Value): String       = f"${v.num.toLong}%,d"
    def percent(v: ujson.Value): String = f"${v.num * 100}%.1f%%"
    def gib(bytes: Double): String      = f"${bytes / (1L << 30)}%.2f GiB"
    def latency(name: String): String =
      val h = stats("seconds")(name)
      if h("count").num == 0 then "no requests yet"
      else f"${h("p50").num}%.2f / ${h("p95").num}%.2f / ${h("p99").num}%.2f s   (mean ${h("mean").num}%.2f s)"
    val speed = stats("tokens_per_second_per_request")
    val perRequest =
      if speed("count").num == 0 then "no requests yet" else f"${speed("p50").num}%.1f tok/s median, ${speed("mean").num}%.1f mean"
    val device = stats("device_memory") match
      case ujson.Null => "not reported by this backend"
      case d          => s"${gib(d("total_bytes").num - d("free_bytes").num)} of ${gib(d("total_bytes").num)} in use (${percent(d("used_ratio"))})"
    val experts = stats.obj.get("expert_cache").filter(_ != ujson.Null).fold("") { e =>
      s"\nexpert cache     ${gib(e("cached_bytes").num)} for ${gib(e("total_bytes").num)} of experts; ${percent(e("found_ratio"))} of ${n(e.obj.getOrElse("uses", ujson.Num(e("found").num + e("loaded").num + e("staged").num)))} uses found there, ${gib(e("uploaded_bytes").num)} uploaded"
    }
    val choices = stats.obj.get("choices").map(_.arr.map(_.str)).filter(_.nonEmpty).fold("")(lines => "\nchoices while serving\n" + lines.map("  " + _).mkString("\n"))
    val minutes = stats("uptime_seconds").num / 60
    s"""model            ${stats("model").str} on ${stats("backend").str}
       |uptime           ${if minutes < 120 then f"$minutes%.1f min" else f"${minutes / 60}%.1f h"}
       |
       |requests         active ${n(r("active"))}, waiting ${n(r("waiting"))}
       |                 completed ${n(r("completed"))} (stop ${n(r("finished_by_stop"))}, limit ${n(r("finished_by_limit"))}), failed ${n(r("failed"))}, rejected ${n(r("rejected"))}
       |
       |tokens           prompt ${n(k("prompt"))}, of which cached ${n(k("prompt_cached"))} (hit ratio ${percent(k("cache_hit_ratio"))})
       |                 generated ${n(k("completion"))}
       |throughput       ${f"${k("per_second_last_10s").num}%.1f"} tok/s over the last 10 s, ${f"${k("per_second_last_minute").num}%.1f"} tok/s over the last minute
       |per request      $perRequest
       |
       |latency          p50 / p95 / p99 of the most recent requests
       |  queue wait          ${latency("queue_wait")}
       |  prompt evaluation   ${latency("prompt_evaluation")}
       |  time to first token ${latency("time_to_first_token")}
       |  request duration    ${latency("request_duration")}
       |
       |slots            ${n(slots("busy"))} busy of ${n(slots("allocated"))} allocated (${n(slots("configured"))} configured), context ${n(slots("context_positions"))}
       |kv cache         ${n(slots("cache_positions_used"))} of ${n(slots("cache_positions_total"))} positions in use (${percent(slots("cache_fill_ratio"))}), ${gib(slots("cache_bytes").num)} allocated
       |
       |scheduled batches ${n(p("count"))}, ${f"${p("tokens_per_pass").num}%.2f"} tokens and ${f"${p("sequences_per_pass").num}%.2f"} sequences per pass, ${percent(p("busy_ratio"))} of uptime in these batches
       |gpu memory       $device$experts$choices
       |""".stripMargin

  private def round(x: Double): Double = if x.isNaN || x.isInfinite then 0 else Math.round(x * 10000) / 10000.0

  /** The same figures as counters, gauges and histograms, for Prometheus and compatible
    * collectors. The collector works out rates and percentiles itself.
    */
  private def scrape(engine: Engine, proposalHelp: String, timeHelp: String, drafted: Long, accepted: Long): StringBuilder =
    val m  = engine.metrics
    val o  = m.occupancy
    val sb = new StringBuilder
    def counter(name: String, help: String, value: Long): Unit = metric(sb, name, "counter", help)("" -> value.toDouble)
    def gauge(name: String, help: String, value: Double): Unit = metric(sb, name, "gauge", help)("" -> value)
    def histogram(name: String, help: String, h: Histogram): Unit =
      sb ++= s"# HELP scallama_$name $help\n# TYPE scallama_$name histogram\n"
      val counts = h.cumulative
      h.bounds.indices.foreach(i => sb ++= s"scallama_${name}_bucket{le=\"${number(h.bounds(i))}\"} ${counts(i)}\n")
      sb ++= s"scallama_${name}_bucket{le=\"+Inf\"} ${counts.last}\nscallama_${name}_sum ${number(h.sum)}\nscallama_${name}_count ${counts.last}\n"

    metric(sb, "info", "gauge", "Model and backend of this engine.")(s"{model=\"${label(engine.modelName)}\",backend=\"${label(engine.backendName)}\"}" -> 1)
    gauge("uptime_seconds", "Seconds since the engine started.", m.uptimeSeconds)
    metric(sb, "requests_total", "counter", "Requests ended, by outcome.")(
      "{outcome=\"stop\"}"     -> m.stopped.sum().toDouble,
      "{outcome=\"length\"}"   -> m.limited.sum().toDouble,
      "{outcome=\"failed\"}"   -> m.failed.sum().toDouble,
      "{outcome=\"rejected\"}" -> m.rejected.sum().toDouble,
    )
    gauge("requests_active", "Requests being processed.", o.active)
    gauge("requests_waiting", "Requests waiting for a sequence slot.", o.waiting)
    counter("prompt_tokens_total", "Prompt tokens of completed requests.", m.promptTokens.sum())
    counter("prompt_tokens_cached_total", "Prompt tokens that were found in a cache.", m.cachedTokens.sum())
    counter("completion_tokens_total", "Tokens generated.", m.completionTokens.sum())
    counter("draft_tokens_total", proposalHelp, drafted)
    counter("draft_tokens_accepted_total", "Proposed tokens that the main model kept.", accepted)
    counter("verify_passes_total", "Speculative target verification calls, including replay.", m.verifyPasses.sum())
    metric(sb, "draft_seconds_total", "counter", timeHelp)("" -> m.draftNanos.sum() / 1e9)
    metric(sb, "verify_seconds_total", "counter", "Time spent verifying draft tokens.")("" -> m.verifyNanos.sum() / 1e9)
    gauge("tokens_per_second", "Tokens generated per second over the last minute, all requests together.", m.recentTokensPerSecond())
    histogram("queue_wait_seconds", "Time from a request's arrival to its admission into a slot.", m.queueWait)
    histogram("prompt_evaluation_seconds", "Time from admission to the end of the prompt.", m.promptEval)
    histogram("time_to_first_token_seconds", "Time from a request's arrival to its first generated token.", m.firstToken)
    histogram("request_duration_seconds", "Time from a request's arrival to its completion.", m.duration)
    histogram("request_tokens_per_second", "Generation speed of single requests, after their first token.", m.generationSpeed)
    gauge("slots_configured", "Sequence slots the engine may use.", o.slots)
    gauge("slots_allocated", "Sequence slots that have a cache allocated.", o.slotsCreated)
    gauge("cache_positions_used", "Positions held in the caches of all slots.", o.cachedPositions.toDouble)
    gauge("cache_positions_total", "Positions the allocated caches can hold.", o.cachePositions.toDouble)
    gauge("cache_bytes", "Memory of the allocated key/value caches.", o.cacheBytes.toDouble)
    gauge("cache_bytes_on_host", "Host memory of idle conversations whose place experts use.", o.stowedBytes.toDouble)
    counter("passes_total", "Ordinary scheduler forward passes.", m.passes.sum())
    counter("pass_tokens_total", "Tokens evaluated in ordinary scheduler forward passes.", m.passRows.sum())
    counter("pass_sequences_total", "Sequences advanced in ordinary scheduler forward passes.", m.passSeqs.sum())
    metric(sb, "pass_seconds_total", "counter", "Time spent in ordinary scheduler forward passes.")("" -> m.passNanos.sum() / 1e9)
    o.deviceMemory.foreach { memory =>
      gauge("device_memory_free_bytes", "Free memory on the device.", memory.free.toDouble)
      gauge("device_memory_total_bytes", "Total memory on the device.", memory.total.toDouble)
    }
    if engine.parkedIn.exists(_.isRight) then
      gauge("parked_host_bytes", "Host memory of the store of parked conversations.", o.parked.bytes.toDouble)
      gauge("parked_budget_bytes", "Most host memory the store of parked conversations may take.", o.parked.budget.toDouble)
      gauge("parked_pages", "Pages of keys and values in the store of parked conversations.", o.parked.pages.toDouble)
      counter("parked_lookups_total", "Prompts the store of parked conversations was asked about.", o.parked.lookups)
      counter("parked_hits_total", "Prompts that got pages back from the store of parked conversations.", o.parked.hits)
      counter("parked_tokens_restored_total", "Prompt tokens whose keys and values came back from the store instead of being read again.", o.parked.restored)
      counter("parked_tokens_parked_total", "Tokens whose keys and values were copied into the store of parked conversations.", o.parked.parked)
      counter("parked_pages_evicted_total", "Pages the store of parked conversations dropped to make room or gave back to the host.", o.parked.evicted)
    o.expertCache.foreach { u =>
      gauge("expert_cache_bytes", "Size of the device cache of experts.", u.cachedBytes.toDouble)
      gauge("expert_bytes", "Size of all experts of the model.", u.totalBytes.toDouble)
      counter("experts_found_total", "Experts a pass found in the device cache.", u.found)
      counter("experts_chosen_total", "Experts the device chose itself among a layer's, of those found.", u.chosen)
      counter("experts_loaded_total", "Experts uploaded into the device cache.", u.loaded)
      counter("expert_resident_uses_total", "Routing slots served by resident experts in partial pools.", u.residentUses)
      counter("expert_cpu_uses_total", "Routing slots served by CPU experts.", u.cpuUses)
      counter("expert_streamed_uses_total", "Routing slots served by foreground uploads in partial pools.", u.streamedUses)
      counter("experts_admitted_total", "Experts admitted on a miss in the automatic partial pool.", u.admitted)
      counter("expert_promoted_bytes_total", "Completed background expert transfer bytes.", u.promotedBytes)
      counter("experts_staged_total", "Experts uploaded for a single batched pass.", u.staged)
      counter("expert_upload_bytes_total", "Bytes of experts uploaded to the device.", u.uploadedBytes)
    }
    sb

  private def metric(sb: StringBuilder, name: String, kind: String, help: String)(samples: (String, Double)*): Unit =
    sb ++= s"# HELP scallama_$name $help\n# TYPE scallama_$name $kind\n"
    samples.foreach((labels, value) => sb ++= s"scallama_$name$labels ${number(value)}\n")

  private def number(x: Double): String = if x == Math.rint(x) && Math.abs(x) < 1e15 then x.toLong.toString else x.toString

  /** Escapes a label's value for the Prometheus text format. A model may be named by a path,
    * and a path may contain a quote, a backslash or a line break.
    */
  private[scallama] def label(value: String): String = value.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n")
