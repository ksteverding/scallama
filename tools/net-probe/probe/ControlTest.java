package probe;

import java.io.DataInputStream;
import java.io.IOException;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.nio.channels.ServerSocketChannel;
import java.nio.channels.SocketChannel;
import java.security.SecureRandom;
import java.util.Arrays;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import javax.crypto.AEADBadTagException;

final class ControlTest {
    private enum Case { CONFIG, TAMPER, REPLAY }

    static void run() throws Exception {
        for (Case check : Case.values()) {
            var local = new InetSocketAddress(InetAddress.getLoopbackAddress(), 0);
            try (var listener = ServerSocketChannel.open().bind(local);
                 var client = SocketChannel.open().bind(local)) {
                client.connect(listener.getLocalAddress());
                try (var server = listener.accept()) {
                    client.socket().setSoTimeout(5_000);
                    server.socket().setSoTimeout(5_000);
                    checkPair(client, server, check);
                }
            }
        }
    }

    private static void checkPair(SocketChannel client, SocketChannel server, Case check) throws Exception {
        byte[] token = new byte[32];
        new SecureRandom().nextBytes(token);
        try (var pool = Executors.newVirtualThreadPerTaskExecutor()) {
            var peer = pool.submit(() -> Control.authenticate(server, token, "test", 0, 1, 2, false));
            if (check == Case.CONFIG) {
                try {
                    Control.authenticate(client, token, "other", 0, 1, 2, true);
                    throw new AssertionError("Client accepted a different configuration");
                } catch (IOException refused) {
                    if (client.isOpen()) throw new AssertionError("Client still open", refused);
                }
                try {
                    peer.get();
                    throw new AssertionError("Server accepted a different configuration");
                } catch (ExecutionException refused) {
                    if (!(refused.getCause() instanceof IOException) || server.isOpen()) throw refused;
                }
            } else {
                try (var a = Control.authenticate(client, token, "test", 0, 1, 2, true);
                     var b = peer.get()) {
                    byte[] data = { 7, 4, 1 };
                    a.send(data);
                    b.send(data);
                    if (!Arrays.equals(b.receive(data.length), data) || !Arrays.equals(a.receive(data.length), data))
                        throw new AssertionError("Control round trip changed the payload");

                    // Take the next frame off the socket before the receiver consumes it.
                    a.send(data);
                    byte[] frame = new byte[4 + data.length + 16];
                    new DataInputStream(server.socket().getInputStream()).readFully(frame);
                    var wire = client.socket().getOutputStream();
                    if (check == Case.REPLAY) {
                        wire.write(frame);
                        if (!Arrays.equals(b.receive(data.length), data))
                            throw new AssertionError("Second frame changed the payload");
                    } else {
                        frame[4] ^= 1;
                    }
                    wire.write(frame);
                    try {
                        b.receive(data.length);
                        throw new AssertionError("Accepted invalid frame in " + check);
                    } catch (IOException rejected) {
                        if (!(rejected.getCause() instanceof AEADBadTagException) || server.isOpen()) throw rejected;
                    }
                }
            }
        }
    }
}
