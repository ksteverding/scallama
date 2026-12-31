package probe;

import java.io.*;
import java.net.*;
import java.nio.*;
import java.nio.channels.*;
import java.security.SecureRandom;
import java.util.*;
import static java.net.StandardSocketOptions.*;

final class Mesh implements AutoCloseable {
    final Config config;
    final SocketChannel[][] data;
    private final Control[] control;
    private final List<SocketChannel> sockets = new ArrayList<>();

    Mesh(Config config) {
        this.config = config;
        data = new SocketChannel[config.nodes()][4];
        control = new Control[config.nodes()];
    }

    void open(byte[] token) throws IOException, InterruptedException {
        open(token, false);
    }

    // The NCCL process uses only the authenticated control connection to each peer.
    void openControl(byte[] token) throws IOException, InterruptedException {
        open(token, true);
    }

    private void open(byte[] token, boolean controlOnly) throws IOException, InterruptedException {
        for (int path = 0; path < (controlOnly ? 1 : config.paths()); path++) {
            var local = config.address(config.rank(), path);
            try (var listener = ServerSocketChannel.open(StandardProtocolFamily.INET)) {
                listener.setOption(SO_REUSEADDR, true).bind(local);
                // Each rank connects to smaller ranks first. The smallest unfinished
                // rank can always accept. Peers may arrive in any order.
                int controls = path == 0 ? 1 : 0;
                int streams = controlOnly ? 1 : 4 / config.paths() + controls;
                for (int peer = 0; peer < config.rank(); peer++) {
                    for (int i = 0; i < streams; i++) {
                        int stream = i < controls ? -1 : path + (i - controls) * config.paths();
                        var channel = connect(local.getAddress(), config.address(peer, path));
                        sockets.add(channel);
                        channel.socket().getOutputStream().write(new byte[]{(byte)config.rank(), (byte)stream});
                        authenticate(channel, token, peer, stream, true);
                    }
                }
                for (int i = 0; i < streams * (config.nodes() - config.rank() - 1); i++) {
                    var channel = listener.accept();
                    sockets.add(channel);
                    var socket = channel.socket();
                    socket.setSoTimeout(10000);
                    var in = new DataInputStream(socket.getInputStream());
                    int peer = in.readByte(), stream = in.readByte();
                    if (peer <= config.rank() || peer >= config.nodes()
                            || !socket.getInetAddress().equals(config.address(peer, path).getAddress())
                            || (controlOnly && stream != -1) || stream < -1 || stream >= 4
                            || Math.max(0, stream) % config.paths() != path
                            || (stream == -1 ? control[peer] != null : data[peer][stream] != null))
                        throw new IOException("Unexpected peer or stream.");
                    authenticate(channel, token, peer, stream, false);
                }
            }
        }
    }

    private static SocketChannel connect(InetAddress local, InetSocketAddress remote)
            throws IOException, InterruptedException {
        // The other command may start later. The process deadline also bounds retries.
        while (true) {
            var channel = SocketChannel.open(StandardProtocolFamily.INET);
            try {
                channel.bind(new InetSocketAddress(local, 0));
                channel.socket().connect(remote, 3000);
                return channel;
            } catch (ConnectException | SocketTimeoutException retry) {
                channel.close();
                Thread.sleep(100);
            } catch (IOException error) {
                channel.close();
                throw error;
            }
        }
    }

    private void authenticate(SocketChannel channel, byte[] token, int peer, int stream, boolean client)
            throws IOException {
        channel.setOption(TCP_NODELAY, true);
        channel.socket().setSoTimeout(10000);
        int self = config.rank();
        var session = Control.authenticate(channel, token, config.protocol(), Math.max(self, peer),
                                           Math.min(self, peer), stream, client);
        channel.socket().setSoTimeout(0);
        if (stream == -1) control[peer] = session;
        else {
            channel.configureBlocking(false);
            data[peer][stream] = channel;
        }
    }

    // Exchange control records pairwise in rank order. Only one writer per pair
    // at a time, even when a whole sample array exceeds the socket buffer.
    byte[] trade(int peer, byte[] message) throws IOException {
        var conn = control[peer];
        if (config.rank() < peer) conn.send(message);
        var answer = conn.receive(message.length);
        if (config.rank() > peer) conn.send(message);
        return answer;
    }

    boolean agree(boolean ready) throws IOException {
        byte[] value = {(byte)(ready ? 1 : 0)};
        if (config.rank() != 0) {
            control[0].send(value);
            return control[0].receive(1)[0] == 1;
        }
        // The last arrival must precede the first release.
        for (int peer = 1; peer < config.nodes(); peer++) value[0] &= control[peer].receive(1)[0];
        for (int peer = 1; peer < config.nodes(); peer++) control[peer].send(value);
        return value[0] == 1;
    }

    void barrier() throws IOException {
        if (!agree(true)) throw new IOException("Ranks disagree on the next measurement.");
    }

    byte[] broadcast(byte[] value) throws IOException {
        if (config.rank() != 0) return control[0].receive(value.length);
        for (int peer = 1; peer < config.nodes(); peer++) control[peer].send(value);
        return value;
    }

    byte[] newKey() throws IOException {
        byte[] key = new byte[32];
        if (config.rank() == 0) new SecureRandom().nextBytes(key);
        return broadcast(key);
    }

    // Only rank zero needs the samples. Keep transmission out of the measured batch.
    void maxima(long[] values) throws IOException {
        var bytes = ByteBuffer.allocate(values.length * Long.BYTES);
        if (config.rank() == 0) {
            for (int peer = 1; peer < config.nodes(); peer++) {
                var source = ByteBuffer.wrap(control[peer].receive(bytes.capacity()));
                for (int i = 0; i < values.length; i++) values[i] = Math.max(values[i], source.getLong());
            }
        } else {
            bytes.asLongBuffer().put(values);
            control[0].send(bytes.array());
        }
    }

    public void close() throws IOException {
        IOException failure = null;
        for (var channel : sockets) {
            try { channel.close(); }
            catch (IOException e) { failure = e; }
        }
        if (failure != null) throw failure;
    }
}
