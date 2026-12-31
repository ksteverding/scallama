package probe;

import java.io.IOException;
import java.lang.foreign.*;
import java.net.InetAddress;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static probe.VerbsAbi.*;

// One reliable connection per peer and path. Each path writes its part of
// a message into the same numbered slot. The next exchange consumes it.
final class Verbs implements Transfer {
    private record Connection(int peer, int path, PathDevice device, QueuePair pair, QueueIO io) {}

    private final ByteBuffer[] outgoing;
    private final ByteBuffer[][] incoming;
    private final QueueIO[] first;
    private final Connection[] connections;
    private final Arena arena;
    private final Native api;

    Verbs(Arena arena, Resources resources, Native api, List<Link.Rdma> links,
          int rank, int nodes, int bytes) throws IOException {
        this.arena = arena;
        this.api = api;
        int paths = links.size();
        int stripe = bytes / paths;
        int slots = QueueIO.DEPTH + 1;
        outgoing = new ByteBuffer[nodes];
        incoming = new ByteBuffer[nodes][slots];
        first = new QueueIO[nodes];
        connections = new Connection[(nodes - 1) * paths];

        long length = (long)(nodes - 1) * (slots + 1) * bytes;
        var result = arena.allocate(ADDRESS);
        api.call("cudaHostAlloc", result, length, 0);
        var allocation = result.get(ADDRESS, 0);
        if (allocation.address() == 0) throw new IOException("cudaHostAlloc gave no buffer.");
        resources.add(() -> api.call("cudaFreeHost", allocation));
        var region = allocation.reinterpret(length);

        var devices = new PathDevice[paths];
        var keys = new int[paths];
        for (int path = 0; path < paths; path++) {
            var dev = PathDevice.open(arena, resources, api, links.get(path));
            devices[path] = dev;
            var mr = api.pointer("ibv_reg_mr", dev.pd(), region, length, 1);
            resources.add(() -> api.call("ibv_dereg_mr", mr));
            keys[path] = mr.reinterpret(LKEY + JAVA_INT.byteSize()).get(JAVA_INT, LKEY);
        }

        int index = 0;
        long offset = 0;
        for (int peer = 0; peer < nodes; peer++) {
            if (peer == rank) continue;
            var send = region.asSlice(offset, bytes);
            var receive = region.asSlice(offset + bytes, (long)slots * bytes);
            offset += (long)(slots + 1) * bytes;
            outgoing[peer] = send.asByteBuffer().order(ByteOrder.nativeOrder());
            for (int i = 0; i < slots; i++)
                incoming[peer][i] = receive.asSlice((long)i * bytes, bytes).asByteBuffer().order(ByteOrder.nativeOrder());
            for (int path = 0; path < paths; path++) {
                var dev = devices[path];
                var pair = QueuePair.create(arena, resources, api, dev);
                var io = new QueueIO(arena, dev.context(), pair, keys[path],
                    send.asSlice(path * stripe, stripe), receive.asSlice(path * stripe), stripe, bytes);
                connections[index++] = new Connection(peer, path, dev, pair, io);
                if (path == 0) first[peer] = io;
            }
        }
    }

    interface Peers {
        byte[] trade(int peer, byte[] local) throws IOException;
        InetAddress address(int peer, int path);
    }

    void connect(Peers peers) throws IOException {
        for (var c : connections) {
            var peer = peers.trade(c.peer, c.pair.address(c.device));
            c.pair.connect(arena, api, c.device, peer, peers.address(c.peer, c.path));
        }
    }

    private void describe() {
        for (var c : connections) {
            if (c.peer != connections[0].peer) break;
            System.err.printf("RDMA %s port %d active MTU %d bytes%n",
                c.device.local().device(), c.device.local().port(), 128 << c.device.mtu());
        }
    }

    public ByteBuffer send(int peer) { return outgoing[peer]; }
    public ByteBuffer received(int peer) { return incoming[peer][first[peer].slot()]; }

    public void exchange(int destinations, int sources, int batch) throws IOException {
        for (var c : connections) {
            int bit = 1 << c.peer;
            c.io.start((destinations & bit) != 0, (sources & bit) != 0, batch);
        }
        boolean pending;
        do {
            pending = false;
            for (var c : connections) pending |= c.io.poll();
        } while (pending);
    }

    static boolean measure(Measure measure, List<Link> links) throws IOException {
        Mesh mesh = measure.mesh();
        Config config = mesh.config;
        if (!mesh.agree(links.stream().allMatch(link -> link.rdma().isPresent()))) {
            System.err.println("RDMA skipped. At least one address lacks an active RoCE v2 GID.");
            return false;
        }
        var addresses = links.stream().map(link -> link.rdma().orElseThrow()).toList();
        var peers = new Peers() {
            public InetAddress address(int peer, int path) { return config.address(peer, path).getAddress(); }
            public byte[] trade(int peer, byte[] local) throws IOException { return mesh.trade(peer, local); }
        };
        for (int size : config.sizes()) {
            try (var arena = Arena.ofConfined(); var resources = new Resources()) {
                var ready = measure.setup("RDMA", size, () -> {
                    var api = new Native(Native.library("libibverbs.so.1"), Native.cuda());
                    return new Verbs(arena, resources, api, addresses, config.rank(), config.nodes(), size);
                });
                if (ready.isEmpty()) return false;
                var verbs = ready.get();
                if (size == config.sizes().getFirst()) verbs.describe();
                verbs.connect(peers);
                measure.transfers("rdma", Integer.toString(config.paths()), size, verbs,
                                  links.stream().mapToInt(Link::mbps).min().orElse(0));
            }
        }
        return true;
    }
}
