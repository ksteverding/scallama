package probe;

import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.SocketChannel;
import java.util.concurrent.locks.LockSupport;

final class Tcp implements Transfer {
    private static final int PENDING = 1, PROGRESS = 2;
    private final ByteBuffer[] outgoing;
    private final ByteBuffer[] incoming;
    private final Stripe[] stripes;
    private final boolean loopback;

    Tcp(SocketChannel[][] channels, int rank, int bytes, int streams) throws IOException {
        if ((streams != 1 && streams != 4) || bytes <= 0 || bytes % streams != 0)
            throw new IllegalArgumentException("TCP messages must split evenly over one or four streams");
        outgoing = new ByteBuffer[channels.length];
        incoming = new ByteBuffer[channels.length];
        stripes = new Stripe[(channels.length - 1) * streams];
        int length = bytes / streams;
        int index = 0;
        boolean local = true;
        for (int peer = 0; peer < channels.length; peer++) {
            if (peer == rank) continue;
            outgoing[peer] = ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder());
            incoming[peer] = ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder());
            for (int stream = 0; stream < streams; stream++) {
                SocketChannel channel = channels[peer][stream];
                if (channel.isBlocking()) throw new IOException("TCP probe needs nonblocking channels");
                local &= channel.socket().getInetAddress().isLoopbackAddress();
                int offset = stream * length;
                stripes[index++] = new Stripe(peer, channel,
                    outgoing[peer].slice(offset, length), incoming[peer].slice(offset, length));
            }
        }
        loopback = local;
    }

    @Override public ByteBuffer send(int peer) {
        return outgoing[peer];
    }

    @Override public ByteBuffer received(int peer) {
        return incoming[peer];
    }

    @Override public void exchange(int destinations, int sources, int batch) throws IOException {
        for (Stripe stripe : stripes) {
            int bit = 1 << stripe.peer;
            stripe.toSend = (destinations & bit) == 0 ? 0 : batch;
            stripe.toReceive = (sources & bit) == 0 ? 0 : batch;
        }

        // Poll every stream in both directions so full send buffers cannot stall the readers.
        int state, idle = 0;
        do {
            state = 0;
            for (Stripe stripe : stripes) state |= stripe.poll();
            // On loopback a waiting rank can keep its peer off the same CPU.
            if (loopback) {
                idle = state == PENDING ? idle + 1 : 0;
                if (idle == 64) {
                    LockSupport.parkNanos(1);
                    idle = 0;
                }
            }
        } while ((state & PENDING) != 0);
    }

    // The rank's thread advances the slices independently, leaving the caller's positions intact.
    private static final class Stripe {
        final int peer;
        final SocketChannel channel;
        final ByteBuffer out;
        final ByteBuffer in;
        int toSend;
        int toReceive;

        Stripe(int peer, SocketChannel channel, ByteBuffer out, ByteBuffer in) {
            this.peer = peer;
            this.channel = channel;
            this.out = out;
            this.in = in;
        }

        int poll() throws IOException {
            int state = 0;
            if (toSend > 0) {
                if (channel.write(out) > 0) state = PROGRESS;
                if (!out.hasRemaining()) {
                    out.rewind();
                    toSend--;
                }
            }
            if (toReceive > 0) {
                int read = channel.read(in);
                if (read < 0) throw new EOFException("TCP stream closed by rank " + peer);
                if (read > 0) state = PROGRESS;
                if (!in.hasRemaining()) {
                    in.rewind();
                    toReceive--;
                }
            }
            return toSend > 0 || toReceive > 0 ? state | PENDING : state;
        }
    }
}
