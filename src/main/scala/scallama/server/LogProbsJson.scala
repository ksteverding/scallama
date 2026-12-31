package scallama.server

import scallama.{Alternative, TokenLogProb}

/** The OpenAI chat-completions logprobs format for one delivery of generated tokens, including reasoning. */
private[scallama] object LogProbsJson:
  def content(entries: Seq[TokenLogProb]): ujson.Obj =
    ujson.Obj("content" -> ujson.Arr.from(entries.map(entry)))

  private def entry(e: TokenLogProb): ujson.Obj = ujson.Obj(
    "token"        -> e.text,
    "logprob"      -> finite(e.logProb),
    "bytes"        -> bytes(e.bytes),
    "top_logprobs" -> ujson.Arr.from(e.top.map(alt)),
  )

  private def alt(a: Alternative): ujson.Obj = ujson.Obj(
    "token"   -> a.text,
    "logprob" -> finite(a.logProb),
    "bytes"   -> bytes(a.bytes),
  )

  private[scallama] def bytes(of: Array[Byte]): ujson.Arr =
    ujson.Arr.from(of.map(b => ujson.Num((b & 0xff).toDouble)))

  private[server] def finite(value: Double): Double =
    if value.isFinite then value else -1.0e30
