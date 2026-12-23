package scallama.server

import com.sun.net.httpserver.{HttpExchange, HttpServer}
import scallama.Engine
import java.net.InetSocketAddress
import java.util.concurrent.Executors

/** An HTTP server speaking the OpenAI chat-completions protocol for a model and its optional embedding encoder.
  *
  * Endpoints: `GET /health`, `GET /v1/models` (and `/v1/models/{id}`), `POST /v1/chat/completions`, `POST /v1/completions`,
  * `POST /v1/messages`, `POST /v1/messages/count_tokens`, `POST /v1/responses`, `POST /v1/embeddings`, `POST /api/embed`,
  * `POST /v1/audio/speech`, `POST /v1/systemone` (decision models), and for monitoring `GET /stats` (JSON summary)
  * and `GET /metrics` (Prometheus text format).
  * Each connection is handled on a virtual thread; the engine schedules the actual work.
  *
  * Chat answers are split into `content`, `reasoning_content` and `tool_calls`.
  */
final class OpenAiServer(engine: Engine, where: InetSocketAddress, @scala.annotation.unroll encoder: Option[Engine] = None) extends AutoCloseable:
  import OpenAiServer.*

  private val routes = OpenAiRoutes(engine, encoder, HttpIngress(engine.servingLimits), engine.workQueue)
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

  /** The JDK's server sends a response in two writes, head and body, and by default leaves
    * Nagle's algorithm on: on a connection that a client keeps open, the body then waits
    * for the client's delayed acknowledgement of the head, 40 ms on Linux for every request.
    * The JDK reads this property once, when its first server is made; a value the user set
    * is left alone.
    */
  private[server] val NoDelay = "sun.net.httpserver.nodelay"

  private[server] def listener(address: InetSocketAddress): HttpServer =
    if Option(System.getProperty(NoDelay)).isEmpty then System.setProperty(NoDelay, "true"): Unit
    HttpServer.create(address, 64)
