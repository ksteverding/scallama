package probe;

import java.io.*;
import java.lang.foreign.*;
import java.net.*;
import java.nio.ByteOrder;
import java.nio.file.*;
import java.util.*;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_SHORT;
import static probe.SocketAbi.*;

// The JDK has no public SO_BUSY_POLL option. During setup the rank's one
// owner thread holds all channels open. Only the data sockets may change.
final class BusyPoll {
    static final Path DESCRIPTORS = Path.of("/proc/self/fd");

    private record Connection(SocketAddress local, SocketAddress remote) {}

    private final Native libc = new Native(Linker.nativeLinker().defaultLookup());
    private final MemorySegment buffer, length;

    BusyPoll(Arena arena) {
        buffer = arena.allocate(ADDR_SIZE, ADDR_ALIGN);
        length = arena.allocate(SOCKLEN_SIZE, JAVA_INT.byteAlignment());
    }

    static boolean enable(Mesh mesh, Path directory) throws IOException {
        try (var arena = Arena.ofConfined()) {
            if (!"Linux".equals(System.getProperty("os.name"))
                    || !Set.of("amd64", "x86_64", "aarch64").contains(System.getProperty("os.arch"))) {
                System.err.println("SO_BUSY_POLL needs Linux on x86-64 or AArch64.");
                return mesh.agree(false);
            }
            BusyPoll poll;
            try {
                poll = new BusyPoll(arena);
            } catch (IllegalCallerException | UnsupportedOperationException | LinkageError unavailable) {
                System.err.println("No native access for SO_BUSY_POLL. " + unavailable.getMessage());
                return mesh.agree(false);
            }
            Map<Integer, Connection> changed = new HashMap<>();
            boolean ready = false;
            try {
                var sockets = poll.match(mesh, directory);
                for (var entry : sockets.entrySet()) {
                    int fd = entry.getKey();
                    int original = poll.option(fd, SO_BUSY_POLL);
                    if (original > 0) continue;
                    if (original < 0) throw new IOException("Unexpected SO_BUSY_POLL value.");
                    poll.set(fd, entry.getValue(), 50);
                    changed.put(fd, entry.getValue());
                    if (poll.option(fd, SO_BUSY_POLL) != 50)
                        throw new IOException("The kernel did not keep the requested value.");
                }
                ready = true;
            } catch (IOException | UncheckedIOException | IllegalCallerException | LinkageError failure) {
                System.err.println("Could not set SO_BUSY_POLL. " + failure.getMessage());
            }
            if (mesh.agree(ready)) return true;
            for (var entry : changed.entrySet()) {
                int fd = entry.getKey();
                poll.set(fd, entry.getValue(), 0);
                if (poll.option(fd, SO_BUSY_POLL) != 0)
                    throw new IOException("Could not restore SO_BUSY_POLL.");
            }
            return false;
        }
    }

    private Map<Integer, Connection> match(Mesh mesh, Path directory) throws IOException {
        Set<Connection> wanted = new HashSet<>();
        for (int peer = 0; peer < mesh.config.nodes(); peer++) {
            if (peer == mesh.config.rank()) continue;
            for (var channel : mesh.data[peer])
                wanted.add(new Connection(channel.getLocalAddress(), channel.getRemoteAddress()));
        }
        var matches = new HashMap<Integer, Connection>();
        // Read only descriptor numbers. Require one connected IPv4 TCP socket
        // with both matching addresses and ports, including the ephemeral port.
        try (var files = Files.list(directory)) {
            for (var file : files.toList()) {
                int fd = Integer.parseInt(file.getFileName().toString());
                Connection candidate;
                try { candidate = identify(fd); }
                catch (IOException other) { continue; }
                if (!wanted.contains(candidate)) continue;
                if (matches.containsValue(candidate)) throw new IOException("Ambiguous TCP socket.");
                matches.put(fd, candidate);
            }
        }
        if (matches.size() != wanted.size()) throw new IOException("Could not identify every data socket.");
        return matches;
    }

    private Connection identify(int fd) throws IOException {
        if (option(fd, SO_TYPE) != SOCK_STREAM || option(fd, SO_PROTOCOL) != IPPROTO_TCP)
            throw new IOException("Expected TCP.");
        return new Connection(endpoint(fd, "getsockname"), endpoint(fd, "getpeername"));
    }

    private InetSocketAddress endpoint(int fd, String function) throws IOException {
        length.set(JAVA_INT, 0, ADDR_SIZE);
        libc.call(function, fd, buffer, length);
        if (length.get(JAVA_INT, 0) != ADDR_SIZE || buffer.get(JAVA_SHORT, FAMILY) != AF_INET)
            throw new IOException("Expected IPv4.");
        int port = Short.toUnsignedInt(buffer.get(JAVA_SHORT.withOrder(ByteOrder.BIG_ENDIAN), PORT));
        return new InetSocketAddress(InetAddress.getByAddress(buffer.asSlice(ADDRESS, 4).toArray(JAVA_BYTE)), port);
    }

    int option(int fd, int name) throws IOException {
        length.set(JAVA_INT, 0, Integer.BYTES);
        libc.call("getsockopt", fd, SOL_SOCKET, name, buffer, length);
        if (length.get(JAVA_INT, 0) != Integer.BYTES) throw new IOException("Unexpected socket option length.");
        return buffer.get(JAVA_INT, 0);
    }

    private void set(int fd, Connection expected, int value) throws IOException {
        if (!identify(fd).equals(expected)) throw new IOException("The TCP connection changed.");
        buffer.set(JAVA_INT, 0, value);
        libc.call("setsockopt", fd, SOL_SOCKET, SO_BUSY_POLL, buffer, Integer.BYTES);
    }
}
