package probe;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.invoke.MethodHandle;

import static java.lang.foreign.ValueLayout.*;
import static probe.VerbsAbi.*;

// The rank's thread polls each queue pair in turn until all finish or Main's watchdog fires.
final class QueueIO {
    static final int DEPTH = 16;
    private static final int IBV_WR_SEND = 2, IBV_SEND_SIGNALED = 2;
    private static final int IBV_WC_SEND = 0, IBV_WC_RECV = 128;

    private final QueuePair pair;
    private final int bytes;
    private final MethodHandle postSend, postRecv, pollCq;
    private final MemorySegment sendWr, badWr, completions;
    private final MemorySegment[] receives = new MemorySegment[DEPTH + 1];
    private int slot = DEPTH;
    private int sends, posted, completed, remainingReceives;

    QueueIO(Arena arena, MemorySegment context, QueuePair pair, int lkey, MemorySegment send,
            MemorySegment receive, int bytes, int stride) throws IOException {
        this.pair = pair;
        this.bytes = bytes;
        var post = FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS);
        postSend = operation(context, POST_SEND, post);
        postRecv = operation(context, POST_RECV, post);
        pollCq = operation(context, POLL_CQ, FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT, ADDRESS));
        badWr = arena.allocate(ADDRESS);
        completions = arena.allocate(DEPTH * WC_SIZE, 8);

        sendWr = arena.allocate(SEND_SIZE, 8);
        sendWr.set(ADDRESS, SEND_LIST, entry(arena, send.asSlice(0, bytes), lkey));
        sendWr.set(JAVA_INT, SEND_COUNT, 1);
        sendWr.set(JAVA_INT, OPCODE, IBV_WR_SEND);
        sendWr.set(JAVA_INT, SEND_FLAGS, IBV_SEND_SIGNALED);

        for (int i = 0; i < receives.length; i++) {
            var buffer = receive.asSlice((long)i * stride, bytes);
            var wr = arena.allocate(RECV_SIZE, 8);
            wr.set(JAVA_LONG, RECV_ID, i);
            wr.set(ADDRESS, RECV_LIST, entry(arena, buffer, lkey));
            wr.set(JAVA_INT, RECV_COUNT, 1);
            receives[i] = wr;
        }
        for (int i = 0; i < DEPTH; i++) post(postRecv, receives[i], "post_recv");
    }

    private static MethodHandle operation(MemorySegment context, int offset, FunctionDescriptor type)
            throws IOException {
        var address = context.get(ADDRESS, offset);
        if (address.address() == 0) throw new IOException("Missing verbs operation at context offset " + offset);
        return Linker.nativeLinker().downcallHandle(address, type);
    }

    private MemorySegment entry(Arena arena, MemorySegment buffer, int lkey) {
        var sge = arena.allocate(SGE_SIZE, 8);
        sge.set(JAVA_LONG, ADDR, buffer.address());
        sge.set(JAVA_INT, LENGTH, bytes);
        sge.set(JAVA_INT, SGE_LKEY, lkey);
        return sge;
    }

    int slot() { return slot; }

    void start(boolean sending, boolean receiving, int batch) throws IOException {
        sends = sending ? batch : 0;
        posted = completed = 0;
        remainingReceives = receiving ? batch : 0;
        postSends();
    }

    // The caller leaves the batch payload unchanged until every signalled send completes.
    private void postSends() throws IOException {
        while (posted < sends && posted - completed < DEPTH) {
            sendWr.set(JAVA_LONG, SEND_ID, -1L - posted);
            post(postSend, sendWr, "post_send");
            posted++;
        }
    }

    boolean poll() throws IOException {
        if (remainingReceives > 0) {
            // Leave later batches in the receive CQ even if this peer has already sent them.
            int count = poll(pair.recvCq(), Math.min(DEPTH, remainingReceives));
            for (int i = 0; i < count; i++) {
                int next = (slot + 1) % receives.length;
                check(i, IBV_WC_RECV, next);
                int length = completions.get(JAVA_INT, i * WC_SIZE + BYTE_LEN);
                if (length != bytes) throw new IOException("Expected " + bytes + " bytes, received " + length);
                // Keep the latest payload available to the caller. Repost only the previous slot.
                post(postRecv, receives[slot], "post_recv");
                slot = next;
            }
            remainingReceives -= count;
        }
        if (completed < sends) {
            int count = poll(pair.sendCq(), posted - completed);
            for (int i = 0; i < count; i++) check(i, IBV_WC_SEND, -1L - completed - i);
            completed += count;
            postSends();
        }
        return completed < sends || remainingReceives > 0;
    }

    private void check(int index, int opcode, long id) throws IOException {
        int offset = index * WC_SIZE;
        int status = completions.get(JAVA_INT, offset + STATUS);
        long actual = completions.get(JAVA_LONG, offset + WC_ID);
        if (status != 0) throw new IOException("Work request " + actual + " failed with status " + status);
        int operation = completions.get(JAVA_INT, offset + WC_OPCODE);
        if (operation != opcode || actual != id)
            throw new IOException("Unexpected completion for work request " + actual + " with opcode " + operation);
    }

    private void post(MethodHandle operation, MemorySegment request, String name) throws IOException {
        int result;
        try {
            result = (int)operation.invokeExact(pair.qp(), request, badWr);
        } catch (Throwable failure) {
            throw new IOException(name + " failed", failure);
        }
        Native.check(name, result);
    }

    private int poll(MemorySegment cq, int limit) throws IOException {
        int count;
        try {
            count = (int)pollCq.invokeExact(cq, limit, completions);
        } catch (Throwable failure) {
            throw new IOException("poll_cq failed", failure);
        }
        if (count < 0 || count > limit) throw new IOException("poll_cq returned " + count);
        return count;
    }
}
