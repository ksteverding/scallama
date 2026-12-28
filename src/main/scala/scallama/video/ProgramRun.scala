package scallama.video

import scallama.WorkScope
import java.io.InputStream
import java.nio.charset.StandardCharsets.UTF_8
import java.time.Duration
import java.util.concurrent.{ExecutionException, FutureTask, TimeUnit, TimeoutException}
import java.util.concurrent.atomic.AtomicBoolean
import scala.annotation.tailrec
import scala.util.Try

/** A program that runs, and the thread that hands its output to `read`.
  *
  * Reading a program's output blocks until the program closes it. A program that never finishes
  * would hold the caller forever, so the reading runs in parallel and is given up on. Whoever
  * makes a `ProgramRun` has to call `stop`.
  *
  * @param name the program, for messages
  */
private[video] final class ProgramRun[A](process: Process, name: String, read: InputStream => Either[String, A]):
  import ProgramRun.*

  private val scope = WorkScope.current
  private val errors = new FutureTask[String](() => errorTail(process.getErrorStream))
  private val diagnostics = Thread.ofPlatform().daemon(true).name("scallama-ffmpeg-stderr").start(errors)
  private val answer = new FutureTask[Either[String, A]](() => readAndCheck())
  private val reader = Thread.ofPlatform().daemon(true).name("scallama-ffmpeg").start(answer)

  /** What `read` found, or why there is nothing: the program failed or did not finish within `limit`. */
  def await(limit: Duration): Either[String, A] =
    try answer.get(scope.fold(limit.toNanos)(s => limit.toNanos.min(s.remaining)), TimeUnit.NANOSECONDS)
    catch
      case e: ExecutionException => Left(s"$name failed: ${scallama.Messages.text(e.getCause)}")
      case _: TimeoutException =>
        WorkScope.check()
        Left(s"$name did not finish within ${limit.toSeconds} s; it may be waiting, or the file may be damaged or too large (SCALLAMA_FFMPEG_TIMEOUT sets the bound in seconds)")

  /** Stops the program and everything it started by force. This is needed on every path: after a
    * timeout, an interruption or a failed read, and after a read that has what it needs while the
    * program still writes. Closing the pipe lets a reader that is blocked on it finish.
    */
  def stop(): Unit =
    val end = System.nanoTime() + WorkScope.GraceNanos
    def left = (end - System.nanoTime()).max(0L).min(scope.fold(Long.MaxValue)(_.graceRemaining))
    Try(process.descendants().forEach(p => p.destroyForcibly(): Unit)): Unit
    process.destroyForcibly()
    Try(process.getInputStream.close()): Unit
    Try(process.waitFor(left, TimeUnit.NANOSECONDS)): Unit
    Try(reader.join(Duration.ofNanos(left))): Unit
    Try(diagnostics.join(Duration.ofNanos(left))): Unit

  /** `read` may stop after a part of the output. Only after a read to the end does the exit status count. */
  private def readAndCheck(): Either[String, A] =
    val output = new Output(process.getInputStream)
    read(output).flatMap { value =>
      if !output.eof.get() then Right(value)
      else if !process.waitFor(1, TimeUnit.SECONDS) then Left(s"$name closed its output but did not exit within one second")
      else if process.exitValue() == 0 then Right(value)
      else
        val detail = Try(errors.get(1, TimeUnit.SECONDS)).getOrElse("")
        Left(s"$name exited with status ${process.exitValue()} $detail".trim)
    }

private object ProgramRun:
  /** The output of a program, which remembers whether it was read to its end. */
  private final class Output(pipe: InputStream) extends InputStream:
    val eof = new AtomicBoolean()
    private def observed(n: Int): Int =
      if n < 0 then eof.set(true)
      n
    override def read(): Int = observed(pipe.read())
    override def read(bytes: Array[Byte], from: Int, length: Int): Int = observed(pipe.read(bytes, from, length))
    override def close(): Unit = pipe.close()

  /** Reads the error output while the output is read, so that messages can never fill the pipe.
    * Keeps the last 4 KiB.
    */
  private def errorTail(pipe: InputStream): String =
    val size = 4096
    @tailrec def drain(previous: Array[Byte]): String =
      val next = pipe.readNBytes(size)
      if next.length == size then drain(next)
      else String(previous.takeRight(size - next.length) ++ next, UTF_8).trim
    drain(Array.emptyByteArray)
