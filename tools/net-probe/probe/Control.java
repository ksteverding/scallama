package probe;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.SocketChannel;
import java.security.GeneralSecurityException;
import java.security.MessageDigest;
import java.security.SecureRandom;
import java.util.Arrays;
import javax.crypto.Cipher;
import javax.crypto.Mac;
import javax.crypto.spec.GCMParameterSpec;
import javax.crypto.spec.SecretKeySpec;

import static java.nio.charset.StandardCharsets.UTF_8;

/** The handshake reads exactly its own bytes. A data connection can then use the raw channel. */
final class Control implements AutoCloseable {
    private static final SecureRandom RANDOM = new SecureRandom();
    private static final int LIMIT = 1 << 20;
    private static final int TAG = 16;

    private final SocketChannel channel;
    private final DataInputStream in;
    private final DataOutputStream out;
    private final Direction sending;
    private final Direction receiving;

    private Control(SocketChannel channel, DataInputStream in, DataOutputStream out,
                    Direction sending, Direction receiving) {
        this.channel = channel;
        this.in = in;
        this.out = out;
        this.sending = sending;
        this.receiving = receiving;
    }

    static Control authenticate(SocketChannel channel, byte[] token, String config,
                                int initiator, int responder, int stream, boolean client) throws IOException {
        try {
            if (token.length == 0) throw new IOException("Missing probe token");
            var in = new DataInputStream(channel.socket().getInputStream());
            var out = new DataOutputStream(channel.socket().getOutputStream());
            byte[] local = new byte[32];
            byte[] remote = new byte[32];
            RANDOM.nextBytes(local);
            out.write(local);
            in.readFully(remote);

            // Only the last field varies in length. Both sides put the initiator first.
            var mac = Mac.getInstance("HmacSHA256");
            mac.init(new SecretKeySpec(token, "HmacSHA256"));
            mac.update("scallama probe v1".getBytes(UTF_8));
            mac.update(ByteBuffer.allocate(12).putInt(initiator).putInt(responder).putInt(stream).array());
            mac.update(client ? local : remote);
            mac.update(client ? remote : local);
            byte[] secret = mac.doFinal(config.getBytes(UTF_8));
            mac.init(new SecretKeySpec(secret, "HmacSHA256"));
            Arrays.fill(secret, (byte) 0);

            byte[] request = mac.doFinal("initiator proof".getBytes(UTF_8));
            byte[] reply = mac.doFinal("responder proof".getBytes(UTF_8));
            if (client) out.write(request);
            byte[] proof = new byte[mac.getMacLength()];
            in.readFully(proof);
            if (!MessageDigest.isEqual(proof, client ? reply : request))
                throw new IOException("Probe authentication failed");
            if (!client) out.write(reply);

            var forward = new Direction(mac.doFinal("initiator frames".getBytes(UTF_8)));
            var backward = new Direction(mac.doFinal("responder frames".getBytes(UTF_8)));
            return new Control(channel, in, out, client ? forward : backward, client ? backward : forward);
        } catch (IOException | GeneralSecurityException e) {
            throw failed(channel, e);
        }
    }

    // Each stream lock covers the counter and its entire frame. A read can overlap a write.
    void send(byte[] data) throws IOException {
        synchronized (out) {
            try {
                if (data.length > LIMIT) throw new IOException("Control frame too large");
                byte[] encrypted = sending.apply(Cipher.ENCRYPT_MODE, data, data.length);
                out.writeInt(data.length);
                out.write(encrypted);
            } catch (IOException | GeneralSecurityException e) {
                throw failed(channel, e);
            }
        }
    }

    byte[] receive(int expected) throws IOException {
        synchronized (in) {
            try {
                if (expected < 0 || expected > LIMIT || in.readInt() != expected)
                    throw new IOException("Unexpected control frame length");
                byte[] encrypted = new byte[expected + TAG];
                in.readFully(encrypted);
                return receiving.apply(Cipher.DECRYPT_MODE, encrypted, expected);
            } catch (IOException | GeneralSecurityException e) {
                throw failed(channel, e);
            }
        }
    }

    private static final class Direction {
        private final SecretKeySpec key;
        private long sequence;

        Direction(byte[] bytes) {
            key = new SecretKeySpec(bytes, "AES");
            Arrays.fill(bytes, (byte) 0);
        }

        byte[] apply(int mode, byte[] bytes, int length) throws GeneralSecurityException, IOException {
            if (sequence == Long.MAX_VALUE) throw new IOException("Control frame counter exhausted");
            byte[] nonce = ByteBuffer.allocate(12).putInt(0).putLong(sequence++).array();
            var cipher = Cipher.getInstance("AES/GCM/NoPadding");
            cipher.init(mode, key, new GCMParameterSpec(TAG * 8, nonce));
            cipher.updateAAD(ByteBuffer.allocate(4).putInt(length).array());
            return cipher.doFinal(bytes);
        }
    }

    private static IOException failed(SocketChannel channel, Exception cause) {
        var failure = cause instanceof IOException e ? e : new IOException("Control authentication failed", cause);
        try {
            channel.close();
        } catch (IOException closing) {
            failure.addSuppressed(closing);
        }
        return failure;
    }

    @Override public void close() throws IOException {
        channel.close();
    }
}
