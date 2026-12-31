package probe;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemorySegment;
import java.lang.invoke.MethodHandle;

import static java.lang.foreign.ValueLayout.*;
import static probe.NcclAbi.*;

// Separate device buffers preserve the input across repeated sums on the same stream.
final class Collective implements Measure.Work {
    private static final int HOST_TO_DEVICE = 1, DEVICE_TO_HOST = 2, NOT_READY = 600;

    private final Native api;
    private final MemorySegment comm, stream, input, output, host, status;
    private final MethodHandle enqueue, query, asyncError;
    private final int nodes, bytes;
    private final long count;
    private final boolean gather;
    private final String name;

    Collective(Arena arena, Native api, MemorySegment comm, MemorySegment stream,
               MemorySegment input, MemorySegment output, Config config, int bytes,
               boolean gather) throws IOException {
        this.api = api;
        this.comm = comm;
        this.stream = stream;
        this.input = input;
        this.output = output;
        this.bytes = bytes;
        this.gather = gather;
        nodes = config.nodes();
        count = bytes / JAVA_INT.byteSize();
        name = gather ? "ncclAllGather" : "ncclAllReduce";
        enqueue = api.function(name, gather
            ? FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_LONG, JAVA_INT, ADDRESS, ADDRESS)
            : FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_LONG, JAVA_INT, JAVA_INT, ADDRESS, ADDRESS));
        query = api.function("cudaStreamQuery", FunctionDescriptor.of(JAVA_INT, ADDRESS));
        asyncError = api.function("ncclCommGetAsyncError", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS));
        status = arena.allocate(JAVA_INT);
        host = arena.allocate(JAVA_INT, gather ? nodes * count : count);
        for (int offset = 0; offset < bytes; offset += Integer.BYTES)
            host.set(JAVA_INT, offset, Exchange.contribution(config.rank(), offset));
        api.call("cudaMemcpy", input, host, (long)bytes, HOST_TO_DEVICE);
    }

    public void once() throws IOException { batch(1); }

    public void batch(int times) throws IOException {
        try {
            for (int i = 0; i < times; i++) {
                int result = gather
                    ? (int)enqueue.invokeExact(input, output, count, INT32, comm, stream)
                    : (int)enqueue.invokeExact(input, output, count, INT32, SUM, comm, stream);
                Native.check(name, result);
            }
            // Poll through the last operation. Main's watchdog bounds the wait if a rank stalls.
            int state;
            do {
                state = (int)query.invokeExact(stream);
                if (state != NOT_READY) Native.check("cudaStreamQuery", state);
                Native.check("ncclCommGetAsyncError", (int)asyncError.invokeExact(comm, status));
                Native.check("asynchronous NCCL operation", status.get(JAVA_INT, 0));
            } while (state == NOT_READY);
        } catch (IOException failure) {
            throw failure;
        } catch (Throwable failure) {
            throw new IOException(name + " failed", failure);
        }
    }

    private int expected(int offset) {
        if (gather) return Exchange.contribution(offset / bytes, offset % bytes);
        int sum = 0;
        for (int rank = 0; rank < nodes; rank++) sum += Exchange.contribution(rank, offset);
        return sum;
    }

    public void verify(boolean batch) throws IOException {
        api.call("cudaMemcpy", host, output, host.byteSize(), DEVICE_TO_HOST);
        for (int offset = 0; offset < host.byteSize(); offset += Integer.BYTES) {
            int actual = host.get(JAVA_INT, offset);
            int expected = expected(offset);
            if (actual != expected)
                throw new IOException(name + " expected " + expected + " at byte " + offset + ", got " + actual);
        }
    }
}
