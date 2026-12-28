package scallama.pull

import java.io.{FilterInputStream, InputStream}
import java.net.URI
import java.net.http.{HttpClient, HttpRequest, HttpResponse}
import java.time.Duration
import java.util.concurrent.{Executors, TimeUnit}
import java.util.concurrent.atomic.AtomicLong

/** The way to a registry: everything `pull` knows of the network. */
trait Transport:
  /** Requests `url` with `headers` and passes the status of the answer and the stream that
    * follows it to `sink`. The call returns `sink`'s result. If the network fails before the
    * answer or in the middle of it, the call fails with an `IOException`.
    */
  def fetch[A](url: String, headers: Seq[(String, String)] = Nil)(sink: (Int, InputStream) => A): A

/** The network itself, over HTTPS. A request says who is asking only with `agent`: no account,
  * no token, nothing about the machine. If the registry redirects the request to where its files
  * are stored, the redirect is followed.
  */
final class HttpTransport(agent: String) extends Transport:
  private val client = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).connectTimeout(Duration.ofSeconds(HttpTransport.AnswerSeconds)).build()

  // A read does not notice when an answer stops arriving without ending. This checks each
  // transfer in turn and closes one that has been silent, which ends its read.
  private val watch = Executors.newSingleThreadScheduledExecutor(Thread.ofPlatform().daemon().name("scallama-pull").factory())

  def fetch[A](url: String, headers: Seq[(String, String)])(sink: (Int, InputStream) => A): A =
    val request = headers
      .foldLeft(HttpRequest.newBuilder(URI.create(url)).timeout(Duration.ofSeconds(HttpTransport.AnswerSeconds)).header("User-Agent", agent))((builder, header) =>
        builder.header(header._1, header._2))
      .build()
    val response = client.send(request, HttpResponse.BodyHandlers.ofInputStream())
    val body     = response.body
    val heard    = AtomicLong(System.nanoTime())
    val silence  = watch.scheduleAtFixedRate(() => if System.nanoTime() - heard.get > HttpTransport.SilenceNanos then body.close(), 5, 5, TimeUnit.SECONDS)
    val listened = new FilterInputStream(body):
      override def read(buffer: Array[Byte], from: Int, length: Int): Int =
        val count = super.read(buffer, from, length)
        heard.set(System.nanoTime())
        count
    try sink(response.statusCode, listened)
    finally
      silence.cancel(false): Unit
      body.close()

object HttpTransport:
  /** How long a registry has to connect, and to begin its answer. */
  private val AnswerSeconds = 30L

  /** How long an answer may say nothing before it is given up. */
  private val SilenceNanos = 60_000_000_000L
