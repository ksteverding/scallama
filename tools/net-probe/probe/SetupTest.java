package probe;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

// A device can be missing at startup or run out of memory at a larger message size.
public final class SetupTest {
    public static void main(String[] args) throws Exception {
        Config config = Config.parse(args);
        try (var mesh = new Mesh(config)) {
            mesh.open(System.in.readNBytes(64));
            checkBusyPoll(mesh);
            var measure = new Measure(mesh);
            long[][] samples = {{1, 9, 2}, {4, 5, 3}, {3, 2, 7}};
            mesh.maxima(samples[config.rank()]);
            if (config.rank() == 0 && !Arrays.equals(samples[0], new long[]{4, 9, 7}))
                throw new AssertionError("Expected the slowest rank for each repetition");
            Measure.Setup<Integer> oneUnavailable = () -> {
                if (config.rank() == 1) throw new IOException("Registration failed");
                return config.rank();
            };
            if (measure.setup("RDMA", 1024, oneUnavailable).isPresent())
                throw new AssertionError("Did not skip together");
            if (measure.setup("RDMA", 1024, config::rank).isEmpty())
                throw new AssertionError("Skipped an available device");
            try {
                measure.setup("RDMA", 2048, oneUnavailable);
                throw new AssertionError("Accepted an incomplete RDMA table");
            } catch (IOException expected) {
                if (!expected.getMessage().contains("2048")) throw expected;
            }
        }
    }

    private static void checkBusyPoll(Mesh mesh) throws IOException {
        var before = options();
        var directory = BusyPoll.DESCRIPTORS;
        if (BusyPoll.enable(mesh, mesh.config.rank() == 1 ? directory.resolve("missing") : directory))
            throw new AssertionError("Did not fall back when one rank could not match its sockets");
        if (!options().equals(before)) throw new AssertionError("Did not restore socket defaults");
        if (BusyPoll.enable(mesh, directory)) {
            var after = options();
            // Only control sockets are needed below. Closing the data channels
            // identifies their descriptors independently of the matching code.
            for (int peer = 0; peer < mesh.config.nodes(); peer++)
                if (peer != mesh.config.rank())
                    for (var channel : mesh.data[peer]) channel.close();
            var survivors = options();
            if (before.size() - survivors.size() != 4 * (mesh.config.nodes() - 1))
                throw new AssertionError("Expected four data sockets per peer");
            for (var fd : before.keySet()) {
                int original = before.get(fd);
                int expected = survivors.containsKey(fd) || original > 0 ? original : 50;
                if (!Integer.valueOf(expected).equals(after.get(fd)))
                    throw new AssertionError("Wrong SO_BUSY_POLL on a data or control socket");
            }
        }
    }

    private static Map<Integer, Integer> options() throws IOException {
        var values = new HashMap<Integer, Integer>();
        if (!Files.isDirectory(BusyPoll.DESCRIPTORS)) return values;
        try (var arena = Arena.ofConfined(); var files = Files.list(BusyPoll.DESCRIPTORS)) {
            var poll = new BusyPoll(arena);
            for (var file : files.toList()) {
                int fd = Integer.parseInt(file.getFileName().toString());
                try {
                    if (poll.option(fd, SocketAbi.SO_PROTOCOL) == SocketAbi.IPPROTO_TCP)
                        values.put(fd, poll.option(fd, SocketAbi.SO_BUSY_POLL));
                } catch (IOException ignored) {
                    // Not a TCP socket or the kernel lacks the option.
                }
            }
        }
        return values;
    }
}
