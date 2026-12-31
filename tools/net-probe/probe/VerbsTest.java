package probe;

import java.io.IOException;
import java.lang.foreign.*;
import java.net.InetAddress;
import java.nio.ByteBuffer;
import java.nio.file.Path;
import java.util.List;

public final class VerbsTest {
    private static Link.Rdma device(int index) {
        byte[] gid = ByteBuffer.allocate(16).putInt(8, 0xffff).putInt(12, 0x7f000001 + 2 * index).array();
        return new Link.Rdma("mock" + index, 1 + index, index == 0 ? 3 : 201, gid, 0);
    }

    private record Peers(int nodes) implements Verbs.Peers {
        private int increment(int peer) { return nodes == 2 ? 1 : peer + 1; }

        public byte[] trade(int peer, byte[] local) {
            var fields = ByteBuffer.wrap(local);
            fields.putInt(0, fields.getInt(0) ^ 0x100000);
            fields.putInt(4, fields.getInt(4) ^ 0x100000);
            fields.putInt(8, local[local.length - 1] == 1 ? 2 : 5);
            local[local.length - 1] += increment(peer);
            return local;
        }

        public InetAddress address(int peer, int path) {
            byte[] gid = device(path).gid();
            gid[gid.length - 1] += increment(peer);
            try { return InetAddress.getByAddress(gid); }
            catch (IOException impossible) { throw new AssertionError(impossible); }
        }
    }

    private static final Verbs.Peers OTHER = new Peers(2);

    private static void echo(Native api) throws IOException {
        try (var arena = Arena.ofConfined(); var resources = new Resources()) {
            var verbs = new Verbs(arena, resources, api, List.of(device(0), device(1)), 0, 2, 65536);
            verbs.connect(OTHER);
            for (int step = 1; step <= 41; step++) {
                for (int i = 0; i < 65536; i += 4) verbs.send(1).putInt(i, i + step);
                verbs.exchange(2, 2, step == 41 ? 90 : 1);
                if (verbs.received(1).mismatch(verbs.send(1)) != -1)
                    throw new AssertionError("Two paths delivered different bytes at step " + step);
            }
            // In a ring a neighbor may send the next message before we finish forwarding this one.
            for (int step = 1; step <= 2; step++) {
                verbs.send(1).putInt(0, step);
                verbs.exchange(2, 0, 1);
            }
            for (int step = 1; step <= 2; step++) {
                verbs.exchange(0, 2, 1);
                if (verbs.received(1).getInt(0) != step)
                    throw new AssertionError("Lost an early message");
            }
        }
    }

    private static int pattern(int peer, int step, int offset) {
        return 1_000_001 * (4 * step + peer + 1) + offset;
    }

    private static void check(Verbs verbs, int peer, int step, int bytes) {
        for (int i = 0; i < bytes; i += 4)
            if (verbs.received(peer).getInt(i) != pattern(peer, step, i))
                throw new AssertionError("Wrong echo from peer " + peer + " at step " + step + ", byte " + i);
    }

    private static void fourRanks(Native api, int paths) throws IOException {
        int bytes = 1028; // With two paths the boundary falls inside a word.
        var peers = List.of(0, 2, 3);
        var links = List.of(device(0), device(1)).subList(0, paths);
        api.call("probe_peers", paths);
        try (var arena = Arena.ofConfined(); var resources = new Resources()) {
            var verbs = new Verbs(arena, resources, api, links, 1, 4, bytes);
            verbs.connect(new Peers(4));
            for (int step = 0; step <= 3; step++) {
                for (int peer : peers)
                    for (int i = 0; i < bytes; i += 4)
                        verbs.send(peer).putInt(i, pattern(peer, step, i));
                if (step == 0) {
                    verbs.exchange(13, 13, 35);
                } else {
                    // Each echo waits in its own queue while the next peer receives a send.
                    verbs.exchange(1 << 0, 0, 1);
                    verbs.exchange(1 << 2, 1 << 0, 1);
                    check(verbs, 0, step, bytes);
                    check(verbs, 2, step - 1, bytes);
                    check(verbs, 3, step - 1, bytes);
                    verbs.exchange(1 << 3, 1 << 2, 1);
                    check(verbs, 2, step, bytes);
                    check(verbs, 3, step - 1, bytes);
                    verbs.exchange(0, 1 << 3, 1);
                }
                for (int peer : peers) check(verbs, peer, step, bytes);
            }
        }
        api.call("probe_test", 0);
    }

    public static void main(String[] args) throws Exception {
        try (var library = Arena.ofConfined()) {
            var api = new Native(SymbolLookup.libraryLookup(Path.of(args[0]), library));
            echo(api);
            api.call("probe_test", 0);
            var faults = List.of("failed with status", "bytes, received", "ibv_create_qp", "poll_cq", "post_send",
                                 "post_recv failed with status", "Unexpected completion for work request",
                                 "Unexpected completion for work request", "failed with status");
            for (int i = 0; i < faults.size(); i++) {
                api.call("probe_test", i + 1);
                try {
                    echo(api);
                    throw new AssertionError("Did not detect " + faults.get(i));
                } catch (IOException expected) {
                    if (!expected.getMessage().contains(faults.get(i))) throw expected;
                }
                api.call("probe_test", 0);
            }
            fourRanks(api, 1);
            fourRanks(api, 2);
        }
    }
}
