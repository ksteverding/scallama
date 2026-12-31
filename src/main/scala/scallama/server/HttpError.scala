package scallama.server

import scallama.Rejection

/** Why a request is refused, as an HTTP error. */
final case class HttpError(status: Int, code: String, message: String, rejection: Option[Rejection] = None):
  def json(native: Boolean = false): ujson.Obj =
    val kind = if status >= 500 || code == "tool_call_missing" then "server_error" else "invalid_request_error"
    if native then ujson.Obj("error" -> message, "code" -> code)
    else ujson.Obj("error" -> ujson.Obj("message" -> rejection.flatMap(HttpError.overContext).getOrElse(message), "type" -> kind, "code" -> code))

  /** The Anthropic Messages error form and type names. */
  def messages: ujson.Obj =
    val kind = status match
      case 400 | 405 => "invalid_request_error"
      case 404 => "not_found_error"
      case 408 | 504 => "timeout_error"
      case 413 => "request_too_large"
      case 503 => "overloaded_error"
      case _ => "api_error"
    // At exactly these words Claude Code compacts its conversation.
    val text = rejection.flatMap(HttpError.tooLong).fold(message)((needed, most) => s"prompt is too long: $needed tokens > $most maximum")
    ujson.Obj("type" -> "error", "error" -> ujson.Obj("type" -> kind, "message" -> text))

object HttpError:
  /** Extracts the status, code and message that a client is told. */
  def unapply(refusal: HttpError): Option[(Int, String, String)] =
    Some((refusal.status, refusal.code, refusal.message))

  def invalid(message: String): HttpError = prepared(HttpError(400, "invalid_request", message))

  /** Media readers also serve standalone callers and return their failures as text.
    * Keep contention on the HTTP exchange, so every protocol can report the same refusal.
    */
  private def prepared(error: HttpError): HttpError =
    if scallama.Preparation.current.exists(_.busy) then HttpError(503, Rejection.Busy.code, Rejection.Busy.message) else error

  /** What an exception that got this far means to a client. A failed `require` is the request's
    * fault and says so. Any other exception is the server's own fault, and says no more than its
    * message.
    */
  def failure(error: Throwable): HttpError =
    if scallama.Messages.isRequire(error) then invalid(scallama.Messages.text(error))
    else if scallama.Messages.memoryShortage(error) then of(Rejection.OutOfMemory(scallama.Messages.text(error)))
    else HttpError(500, "internal_error", scallama.Messages.text(error))

  /** What the engine's own reasons look like to a client. */
  def of(rejection: Rejection): HttpError =
    val status = rejection match
      case Rejection.Closed | Rejection.Busy | Rejection.QueueTimeout | Rejection.OutOfMemory(_) | Rejection.DeviceFailed(_) | Rejection.NoCapacity(_) => 503
      case Rejection.RequestTimeout => 504
      case Rejection.Budget(_) | Rejection.ResponseSize => 413
      case _ => 400
    prepared(HttpError(status, rejection.code, rejection.message, Some(rejection)))

  /** The words for a prompt that is over the context. Clients of the OpenAI protocols use them
    * to learn that they have to shorten the prompt: Crush and LiteLLM go by these words and not
    * by the code. For tiled images, the number can be the least it takes, counting the images
    * until they were too many.
    */
  private def overContext(rejection: Rejection): Option[String] =
    def said(needed: Long, available: Int) =
      s"This model's maximum context length is $available tokens. However, your messages resulted in $needed tokens."
    rejection match
      case Rejection.ContextOverflow(needed, available)       => Some(said(needed, available))
      case Rejection.ImageContextOverflow(minimum, available) => Some(said(minimum, available))
      case _                                                  => None

  /** What a prompt needs and what is available, when a prompt is refused for its length. */
  private def tooLong(rejection: Rejection): Option[(Long, Long)] = rejection match
    case Rejection.ContextOverflow(needed, available)       => Some(needed.toLong -> available.toLong)
    case Rejection.PassOverflow(needed, most)               => Some(needed.toLong -> most.toLong)
    case Rejection.ImageContextOverflow(minimum, available) => Some(minimum -> available.toLong)
    case Rejection.PromptOverflow(units, maximum)           => Some(units -> maximum.toLong)
    case _                                                  => None
