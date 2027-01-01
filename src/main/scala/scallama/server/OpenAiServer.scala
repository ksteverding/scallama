package scallama.server

import com.sun.net.httpserver.{HttpExchange, HttpServer}
import scallama.Engine
import scallama.model.JacobianLens
import java.net.InetSocketAddress
import java.util.concurrent.Executors
import java.util.UUID
import scala.annotation.unroll

/** An HTTP server that speaks the OpenAI chat-completions protocol for a model and its optional
  * embedding encoder.
  *
  * Endpoints: `GET /health`, `GET /v1/models` (and `/v1/models/{id}`), `POST /v1/chat/completions`, `POST /v1/completions`,
  * `POST /v1/messages`, `POST /v1/messages/count_tokens`, `POST /v1/responses`, `POST /v1/embeddings`, `POST /api/embed`,
  * `POST /v1/audio/speech`, `POST /v1/systemone` (decision models), and for monitoring `GET /stats` (JSON summary)
  * and `GET /metrics` (Prometheus text format).
  * Each connection is handled on a virtual thread. The engine schedules the actual work.
  *
  * Chat answers are split into `content`, `reasoning_content`, `commentary` and `tool_calls`.
  */
final class OpenAiServer(engine: Engine, where: InetSocketAddress, @unroll encoder: Option[Engine] = None, @unroll lens: Option[JacobianLens] = None) extends AutoCloseable:
  import OpenAiServer.*

  private val routes = OpenAiRoutes(engine, encoder, HttpIngress(engine.servingLimits), engine.workQueue, lens)
  // The address is the one the caller resolved: the listener binds it without a name lookup.
  private val http = listener(where)
  http.setExecutor(Executors.newVirtualThreadPerTaskExecutor())
  http.createContext("/", ex => route(ex))

  private def route(ex: HttpExchange): Unit = routes.route(ex)
  def start(): Unit =
    Console.err.println(s"Serving limits ${engine.servingLimits.report}")
    http.start()
  def address: InetSocketAddress = http.getAddress
  def close(): Unit = http.stop(0)

object OpenAiServer:
  private[server] def now(): Int = (System.currentTimeMillis() / 1000).toInt

  /** Calls and output items use a shorter UUID than replies. The length is chosen, not measured. */
  private inline val IdDigits = 24
  private[server] def nextId(prefix: String): String = prefix + UUID.randomUUID().toString.replace("-", "").take(IdDigits)

  /** The JDK's server sends a response in two writes: the head, then the body. By default it
    * leaves Nagle's algorithm on. On a connection that a client keeps open, the body then waits
    * for the client's delayed acknowledgement of the head. On Linux that costs 40 ms on every
    * request. The JDK reads this property once, when it makes its first server. A value that the
    * user set is left alone.
    */
  private[server] val NoDelay = "sun.net.httpserver.nodelay"

  private[server] def listener(address: InetSocketAddress): HttpServer =
    if Option(System.getProperty(NoDelay)).isEmpty then System.setProperty(NoDelay, "true"): Unit
    HttpServer.create(address, 64)
