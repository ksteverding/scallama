package scallama.server

import java.lang.foreign.{Arena, FunctionDescriptor, Linker, ValueLayout}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_INT, JAVA_SHORT}
import java.lang.invoke.MethodHandle
import java.net.{InetAddress, InetSocketAddress}
import java.nio.ByteOrder
import java.nio.file.{Files, Path}
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scala.util.control.NonFatal
import scallama.EncoderTiming
import scala.collection.mutable

/** The JDK listener owns the socket. This class observes the socket's original descriptor
  * without keeping the connection open after the listener closes it. A recycled descriptor
  * cannot prove a hangup, so confirm the socket inode before abandoning the exchange.
  */
private[server] final class EmbeddingPeers(lookup: (InetSocketAddress, InetSocketAddress) => Option[() => Boolean] = EmbeddingPeer.discover):
  import EmbeddingPeer.*
  private final case class Peer(address: InetAddress, gone: () => Boolean)
  private val sockets = mutable.LinkedHashMap.empty[(InetSocketAddress, InetSocketAddress), Peer]

  def watching[A](local: InetSocketAddress, peer: InetSocketAddress)(work: (() => Boolean) => A): A =
    val key = local -> peer
    val gone = EncoderTiming("peer-cache", 1)(sockets.synchronized {
      // SocketAdaptor returns the remote InetAddress that the accepted channel holds.
      // A fresh address object means a new connection, which is looked up again. That holds even if
      // a client reused the TCP four-tuple.
      sockets.get(key).filter(_.address eq peer.getAddress).map(_.gone).orElse {
        EncoderTiming("peer-lookup", 1)(lookup(local, peer)).map { observer =>
          if sockets.size >= 128 then sockets.remove(sockets.head._1): Unit
          sockets(key) = Peer(peer.getAddress, observer)
          observer
        }
      }.getOrElse(Live)
    })
    work(gone)

private[server] object EmbeddingPeer:
  private[server] val Live = () => false
  private lazy val linker = Linker.nativeLinker()
  private def libc(name: String, args: ValueLayout*): MethodHandle =
    linker.downcallHandle(linker.defaultLookup().find(name).orElseThrow(), FunctionDescriptor.of(JAVA_INT, args*))
  private lazy val localName = libc("getsockname", JAVA_INT, ADDRESS, ADDRESS)
  private lazy val peerName = libc("getpeername", JAVA_INT, ADDRESS, ADDRESS)
  private lazy val poll = libc("poll", ADDRESS, ValueLayout.JAVA_LONG, JAVA_INT)
  private lazy val setSockOpt = libc("setsockopt", JAVA_INT, JAVA_INT, JAVA_INT, ADDRESS, JAVA_INT)

  // Linux socket option levels and names.
  private[server] inline val SocketLevel = 1
  private[server] inline val TcpLevel = 6
  private[server] inline val KeepAliveOption = 9
  private[server] inline val KeepIdleOption = 4
  private[server] inline val KeepIntervalOption = 5
  private inline val KeepCountOption = 6
  // The first probe after a full close is answered with a reset. Without any answer the client may
  // only have lost its network for a while, so it has five minutes to come back.
  private[server] inline val ProbeSeconds = 10
  private inline val UnansweredProbes = 30

  /** Probes find a peer whose system has dropped the closed connection. A failure leaves the
    * socket as it was, without keep-alive, and the request live.
    */
  private def keepAlive(scope: Arena, fd: Int): Unit =
    val setting = scope.allocate(JAVA_INT)
    def option(level: Int, name: Int, value: Int): Unit =
      setting.set(JAVA_INT, 0, value)
      val _ = setSockOpt.invokeExact(fd, level, name, setting, JAVA_INT.byteSize().toInt): Int
    probe(()) {
      option(SocketLevel, KeepAliveOption, 1)
      option(TcpLevel, KeepIdleOption, ProbeSeconds)
      option(TcpLevel, KeepIntervalOption, ProbeSeconds)
      option(TcpLevel, KeepCountOption, UnansweredProbes)
    }

  private[server] def watching[A](local: InetSocketAddress, peer: InetSocketAddress)(work: (() => Boolean) => A): A =
    new EmbeddingPeers().watching(local, peer)(work)

  private[server] def discover(local: InetSocketAddress, peer: InetSocketAddress): Option[() => Boolean] = probe(None) {
    Using.resource(Arena.ofConfined()) { scope =>
      val address = scope.allocate(128, 8)
      val length = scope.allocate(JAVA_INT)
      def matches(stage: String, call: MethodHandle, fd: Int, endpoint: InetSocketAddress): Boolean =
        length.set(JAVA_INT, 0, address.byteSize().toInt)
        EncoderTiming(stage, 1)(call.invokeExact(fd, address, length): Int) == 0 &&
          java.lang.Short.toUnsignedInt(address.get(JAVA_SHORT.withOrder(ByteOrder.BIG_ENDIAN), 2)) == endpoint.getPort && {
            val bytes = address.get(JAVA_SHORT, 0).toInt match
              case 2  => Some(address.asSlice(4, 4))
              case 10 => Some(address.asSlice(8, 16))
              case _  => None
            bytes.exists(b => InetAddress.getByAddress(b.toArray(ValueLayout.JAVA_BYTE)) == endpoint.getAddress)
          }
      Using.resource(Files.list(Path.of("/proc/self/fd"))) { files =>
        files.iterator.asScala.flatMap { path =>
          path.getFileName.toString.toIntOption.flatMap { fd =>
            Option.when(matches("peer-getpeername", peerName, fd, peer)) {
              val inode = Files.readSymbolicLink(path)
              Option.when(matches("peer-getsockname", localName, fd, local) && matches("peer-getpeername", peerName, fd, peer)) {
                keepAlive(scope, fd)
                val poll = observer(Arena.ofAuto(), fd)
                () => poll() && probe(false)(Files.readSymbolicLink(path) == inode)
              }
            }.flatten
          }
        }.nextOption()
      }
    }
  }

  private[server] inline def probe[A](fallback: A)(inspect: => A): A =
    try inspect
    catch
      case NonFatal(_) => fallback
      case _: LinkageError => fallback

  private[server] def hungUp(count: Int, events: Short): Boolean = count > 0 && (events & 0x10) != 0

  private def observer(scope: Arena, fd: Int): () => Boolean =
    val entry = scope.allocate(8, 4)
    entry.set(JAVA_INT, 0, fd)
    entry.set(JAVA_SHORT, 4, 0.toShort)
    () => entry.synchronized {
      EncoderTiming("peer-poll", 1)(probe(false)(hungUp(poll.invokeExact(entry, 1L, 0): Int, entry.get(JAVA_SHORT, 6))))
    }

  private[server] def pollHangup[A](scope: Arena, fd: Int)(work: (() => Boolean) => A): A = work(observer(scope, fd))
