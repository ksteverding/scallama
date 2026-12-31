package probe;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.net.InetAddress;
import java.nio.ByteBuffer;
import java.security.SecureRandom;

import static java.lang.foreign.ValueLayout.*;
import static probe.VerbsAbi.*;

// Separate completion queues let sends finish while messages for a later exchange wait.
record QueuePair(MemorySegment qp, MemorySegment sendCq, MemorySegment recvCq, int number, int psn) {
    private static final SecureRandom RANDOM = new SecureRandom();
    private static final int ADDRESS_SIZE = 3 * Integer.BYTES + GID_SIZE;
    private static final int IBV_QPT_RC = 2;
    private static final int IBV_QPS_INIT = 1, IBV_QPS_RTR = 2, IBV_QPS_RTS = 3;

    static QueuePair create(Arena arena, Resources res, Native api, PathDevice dev) throws IOException {
        var send = completionQueue(res, api, dev);
        var receive = completionQueue(res, api, dev);
        var init = arena.allocate(INIT_SIZE, 8);
        init.set(ADDRESS, SEND_CQ, send);
        init.set(ADDRESS, RECV_CQ, receive);
        init.set(JAVA_INT, MAX_SEND_WR, QueueIO.DEPTH);
        init.set(JAVA_INT, MAX_RECV_WR, QueueIO.DEPTH);
        init.set(JAVA_INT, MAX_SEND_SGE, 1);
        init.set(JAVA_INT, MAX_RECV_SGE, 1);
        init.set(JAVA_INT, QP_TYPE, IBV_QPT_RC);
        var qp = api.pointer("ibv_create_qp", dev.pd(), init);
        res.add(() -> api.call("ibv_destroy_qp", qp));
        int number = qp.reinterpret(QP_NUM + JAVA_INT.byteSize()).get(JAVA_INT, QP_NUM);
        checkNumber(number);

        // The zeroed attributes select P_Key index zero and grant no remote memory access.
        var attr = arena.allocate(ATTR_SIZE, 8);
        attr.set(JAVA_INT, STATE, IBV_QPS_INIT);
        attr.set(JAVA_BYTE, PORT_NUM, (byte)dev.local().port());
        api.call("ibv_modify_qp", qp, attr, INIT_MASK);
        return new QueuePair(qp, send, receive, number, RANDOM.nextInt(1 << 24));
    }

    private static MemorySegment completionQueue(Resources res, Native api, PathDevice dev) throws IOException {
        var cq = api.pointer("ibv_create_cq", dev.context(), QueueIO.DEPTH,
                             MemorySegment.NULL, MemorySegment.NULL, 0);
        res.add(() -> api.call("ibv_destroy_cq", cq));
        return cq;
    }

    private static void checkNumber(int number) throws IOException {
        // Queue numbers 0 and 1 are reserved for management.
        if (number < 2 || number > 0xffffff) throw new IOException("Invalid RC queue pair number");
    }

    // The control stream carries the GID itself. Its table index is local to the sending device.
    byte[] address(PathDevice dev) {
        return ByteBuffer.allocate(ADDRESS_SIZE).putInt(number).putInt(psn)
                         .putInt(dev.mtu()).put(dev.local().gid()).array();
    }

    void connect(Arena arena, Native api, PathDevice dev, byte[] remote, InetAddress expected) throws IOException {
        var rtr = receiveAttributes(arena, dev, remote, expected);
        api.call("ibv_modify_qp", qp, rtr, RTR_MASK);

        var rts = arena.allocate(ATTR_SIZE, 8);
        rts.set(JAVA_INT, STATE, IBV_QPS_RTS);
        rts.set(JAVA_INT, SQ_PSN, psn);
        rts.set(JAVA_BYTE, MAX_RD_ATOMIC, (byte)1);
        rts.set(JAVA_BYTE, TIMEOUT, (byte)14);
        rts.set(JAVA_BYTE, RETRY_CNT, (byte)6);
        // A paused peer may run out of posted receives during a batch. Retry until it
        // posts more. The process watchdog bounds the wait if the peer never resumes.
        rts.set(JAVA_BYTE, RNR_RETRY, (byte)7);
        api.call("ibv_modify_qp", qp, rts, RTS_MASK);
    }

    private static MemorySegment receiveAttributes(Arena arena, PathDevice dev, byte[] remote,
                                                   InetAddress expected) throws IOException {
        if (remote.length != ADDRESS_SIZE) throw new IOException("Wrong RDMA address length");
        var fields = ByteBuffer.wrap(remote);
        int number = fields.getInt(), psn = fields.getInt(), mtu = fields.getInt();
        byte[] gid = new byte[GID_SIZE];
        fields.get(gid);
        checkNumber(number);
        if (psn < 0 || psn > 0xffffff) throw new IOException("Invalid peer packet sequence number");
        if (mtu < 1 || mtu > 5) throw new IOException("Invalid peer MTU code");
        if (expected.getAddress().length != 4 || !InetAddress.getByAddress(gid).equals(expected))
            throw new IOException("Peer GID does not match the configured IPv4 address");

        var attr = arena.allocate(ATTR_SIZE, 8);
        attr.set(JAVA_INT, STATE, IBV_QPS_RTR);
        attr.set(JAVA_INT, PATH_MTU, Math.min(dev.mtu(), mtu));
        attr.set(JAVA_INT, RQ_PSN, psn);
        attr.set(JAVA_INT, DEST_QPN, number);
        attr.set(JAVA_BYTE, MAX_DEST_RD_ATOMIC, (byte)1);
        attr.set(JAVA_BYTE, MIN_RNR_TIMER, (byte)12);
        attr.asSlice(DGID, GID_SIZE).copyFrom(MemorySegment.ofArray(gid));
        attr.set(JAVA_BYTE, SGID_INDEX, (byte)dev.local().index());
        attr.set(JAVA_BYTE, HOP_LIMIT, (byte)64);
        attr.set(JAVA_BYTE, IS_GLOBAL, (byte)1);
        attr.set(JAVA_BYTE, AH_PORT, (byte)dev.local().port());
        return attr;
    }
}
