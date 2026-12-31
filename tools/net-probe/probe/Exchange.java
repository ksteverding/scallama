package probe;

import java.io.IOException;
import java.nio.ByteBuffer;

// All ranks run the same sequence. No control messages enter the timed loop.
final class Exchange implements Measure.Work {
    enum Kind {
        RING("ring"), ALL("all-to-all"), SUM("all-reduce");
        final String name;
        Kind(String name) { this.name = name; }
    }

    private final Kind kind;
    private final Transfer io;
    private final int nodes, rank, bytes, next, previous, others;
    private final int[] sum;

    Exchange(Kind kind, Transfer io, Config config, int bytes) {
        this.kind = kind;
        this.io = io;
        this.bytes = bytes;
        nodes = config.nodes();
        rank = config.rank();
        next = (rank + 1) % nodes;
        previous = (rank + nodes - 1) % nodes;
        others = ((1 << nodes) - 1) ^ (1 << rank);
        sum = new int[bytes / 4];
        for (int peer = 0; peer < nodes; peer++)
            if (peer != rank)
                for (int offset = 0; offset < bytes; offset += 4)
                    io.send(peer).putInt(offset, input(rank, peer, offset));
    }

    private int input(int source, int destination, int offset) {
        return contribution(source, offset) + (kind == Kind.ALL ? 100000 * destination : 0);
    }

    // Each rank contributes a separate base-eight digit. Even four copies of
    // the largest input fit in int32, and a duplicate changes the expected sum.
    static int contribution(int rank, int offset) {
        return (1 << (rank * 3)) * 1_000_000 + offset + 1;
    }

    public void once() throws IOException {
        switch (kind) {
            case RING -> {
                for (int hop = 0; hop < nodes; hop++) {
                    io.exchange(1 << next, 1 << previous, 1);
                    io.send(next).put(0, io.received(previous), 0, bytes);
                }
            }
            case ALL -> {
                for (int hop = 0; hop < 2; hop++) {
                    io.exchange(others, others, 1);
                    for (int peer = 0; peer < nodes; peer++)
                        if (peer != rank) io.send(peer).put(0, io.received(peer), 0, bytes);
                }
            }
            case SUM -> {
                io.exchange(others, others, 1);
                for (int peer = 0; peer < nodes; peer++) {
                    ByteBuffer source = peer == rank ? io.send(next) : io.received(peer);
                    for (int i = 0; i < sum.length; i++)
                        sum[i] = (peer == 0 ? 0 : sum[i]) + source.getInt(i * 4);
                }
            }
        }
    }

    public void batch(int times) throws IOException {
        switch (kind) {
            case RING -> io.exchange(1 << next, 1 << previous, times);
            case ALL -> io.exchange(others, others, times);
            case SUM -> { for (int i = 0; i < times; i++) once(); }
        }
    }

    public void verify(boolean batch) throws IOException {
        for (int i = 0; i < bytes; i += 4) {
            switch (kind) {
                case RING -> check(io.received(previous).getInt(i), input(batch ? previous : rank, next, i));
                case ALL -> {
                    for (int peer = 0; peer < nodes; peer++)
                        if (peer != rank) check(io.received(peer).getInt(i),
                            batch ? input(peer, rank, i) : input(rank, peer, i));
                }
                case SUM -> {
                    int expected = 0;
                    for (int peer = 0; peer < nodes; peer++) expected += input(peer, rank, i);
                    check(sum[i / 4], expected);
                }
            }
        }
    }

    private void check(int actual, int expected) throws IOException {
        if (actual != expected) throw new IOException(kind.name + " expected " + expected + ", got " + actual);
    }
}
