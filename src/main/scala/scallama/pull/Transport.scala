package scallama.pull

import java.io.{FilterInputStream, InputStream}
import java.net.URI
import java.net.http.{HttpClient, HttpRequest, HttpResponse}
import java.time.Duration
import java.util.concurrent.{Executors, TimeUnit}
import java.util.concurrent.atomic.AtomicLong

/** The way to a registry: everything `pull` knows of the network. */
trait Transport:
  /** Asks for `url` with `headers` and hands the status of the answer and what follows it
    * to `sink`, whose result is the call's. Where the network fails, before the answer or
    * in the middle of it, it fails with an `IOException`.
    */
  def fetch[A](url: String, headers: Seq[(String, String)] = Nil)(sink: (Int, InputStream) => A): A

/** The network itself, over HTTPS. A request says who asks with `agent` and nothing else:
  * no account, no token, nothing of the machine. Where the registry sends the request on to
  * where its files are kept, it is followed.
  */
final class HttpTransport(agent: String) extends Transport:
  private val client = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).connectTimeout(Duration.ofSeconds(HttpTransport.AnswerSeconds)).build()

  // An answer that stops arriving without ending is not noticed by a read. This looks at
  // every transfer in turn and closes one that has been silent, which ends its read.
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
