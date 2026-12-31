package probe;

import java.io.IOException;
import java.lang.foreign.*;
import java.util.Arrays;

import static java.lang.foreign.ValueLayout.*;
import static probe.NcclAbi.*;

// Only this process loads NCCL. The parent sets the network options before the JVM starts.
public final class Nccl {
    private final Arena arena;
    private final Native api;
    private final Config config;
    private final Resources resources;
    private final MemorySegment stream, input, output;
    private MemorySegment comm = MemorySegment.NULL;

    public static void main(String[] args) throws Exception {
        var config = Config.parse(args);
        Main.watchdog(config, new NcclLaunch());
        byte[] key = System.in.readNBytes(32);
        if (key.length != 32) throw new IOException("Missing NCCL control key.");
        // The parent sends nothing after the key. EOF also catches a parent killed without notice.
        Thread.ofPlatform().daemon().start(() -> {
            try { System.in.read(); }
            catch (IOException ignored) { /* The parent pipe broke. */ }
            Runtime.getRuntime().halt(2);
        });
        try (var mesh = new Mesh(config)) {
            try { mesh.openControl(key); }
            finally { Arrays.fill(key, (byte)0); }
            var measure = new Measure(mesh);
            var network = measure.setup("NCCL", config.sizes().getFirst(), () -> NcclNetwork.checkChild(config));
            if (network.isEmpty()) return;
            measure(measure, network.get(), () -> new Native(Native.library("libnccl.so.2"), Native.cuda()));
        }
    }

    static void measure(Measure measure, String network, Measure.Setup<Native> library) throws IOException {
        Mesh mesh = measure.mesh();
        Config config = mesh.config;
        int first = config.sizes().getFirst();
        try (var arena = Arena.ofConfined(); var resources = new Resources()) {
            byte[] key = mesh.newKey();
            var prepared = measure.setup("NCCL", first, () -> {
                try { return new Nccl(arena, resources, library.open(), config, key); }
                finally { Arrays.fill(key, (byte)0); }
            });
            if (prepared.isEmpty()) return;
            var nccl = prepared.get();
            // No rank starts NCCL networking before all ranks have configured their shared key.
            if (measure.setup("NCCL local TLS check", first, nccl::local).isEmpty()) return;
            var id = measure.setup("NCCL bootstrap", first, nccl::id);
            if (id.isEmpty()) return;
            byte[] shared = mesh.broadcast(id.get());
            var connected = measure.setup("NCCL initialization (check TLS support)", first,
                                          () -> nccl.connect(shared));
            if (connected.isEmpty()) return;
            System.err.println("NCCL 2.32.7 using " + network + " and GPU buffers on device 0.");
            String suffix = network.equals("IB") ? "-ib" : "-socket";
            for (int size : config.sizes()) {
                measure.run("nccl-all-reduce" + suffix, size, 1, nccl.operation(size, false));
                measure.run("nccl-all-gather" + suffix, size, config.nodes() - 1, nccl.operation(size, true));
            }
            nccl.finish();
        }
    }

    Nccl(Arena arena, Resources resources, Native api, Config config, byte[] key) throws IOException {
        this.arena = arena;
        this.resources = resources;
        this.api = api;
        this.config = config;
        var version = arena.allocate(JAVA_INT);
        api.call("ncclGetVersion", version);
        int code = version.get(JAVA_INT, 0);
        if (code != VERSION_CODE)
            throw new IOException("NCCL version " + code + " has not been checked for listener addresses and TLS.");
        api.call("cudaSetDevice", 0);
        stream = create("cudaStreamCreate", "cudaStreamDestroy");
        long max = config.sizes().getLast();
        input = create("cudaMalloc", "cudaFree", max);
        output = create("cudaMalloc", "cudaFree", max * config.nodes());
        encrypt(key);
    }

    private MemorySegment create(String allocate, String release, long... bytes) throws IOException {
        var result = arena.allocate(ADDRESS);
        if (bytes.length == 0) api.call(allocate, result);
        else api.call(allocate, result, bytes[0]);
        var ptr = result.get(ADDRESS, 0);
        if (ptr.address() == 0) throw new IOException(allocate + " returned no memory.");
        resources.add(() -> api.call(release, ptr));
        return ptr;
    }

    private void encrypt(byte[] key) throws IOException {
        var psk = arena.allocate(key.length * 2L + 1);
        for (int i = 0; i < key.length; i++) {
            int value = Byte.toUnsignedInt(key[i]);
            psk.set(JAVA_BYTE, 2L * i, (byte)Character.forDigit(value >>> 4, 16));
            psk.set(JAVA_BYTE, 2L * i + 1, (byte)Character.forDigit(value & 15, 16));
        }
        var encryption = arena.allocate(ENCRYPTION_SIZE, ENCRYPTION_ALIGN);
        encryption.set(JAVA_LONG, SIZE, INITIAL_SIZE);
        encryption.set(JAVA_INT, MAGIC, API_MAGIC);
        encryption.set(JAVA_INT, VERSION, VERSION_CODE);
        encryption.set(JAVA_INT, MODE, MODE_PSK);
        encryption.set(ADDRESS, PSK, psk);
        // This NCCL version copies the key. The first handshake checks the TLS backend.
        try { api.call("ncclSetEncryption", encryption); }
        finally { psk.fill((byte)0); }
    }

    byte[] id() throws IOException {
        var id = arena.allocate(uniqueId());
        if (config.rank() == 0) api.call("ncclGetUniqueId", id);
        return id.toArray(JAVA_BYTE);
    }

    // A build without TLS can accept the key. Exercise the local bootstrap before
    // other ranks enter a blocking group initialization waiting for this node.
    private boolean local() throws IOException {
        var handle = arena.allocate(ADDRESS);
        try {
            api.call("ncclCommInitAll", handle, 1, MemorySegment.NULL);
        } catch (IOException failure) {
            var partial = handle.get(ADDRESS, 0);
            if (partial.address() != 0) api.call("ncclCommAbort", partial);
            throw failure;
        }
        var local = handle.get(ADDRESS, 0);
        if (local.address() == 0) throw new IOException("No local communicator.");
        api.call("ncclCommDestroy", local);
        return true;
    }

    MemorySegment connect(byte[] shared) throws IOException {
        if (shared.length != ID_SIZE) throw new IOException("Wrong NCCL ID length.");
        var id = arena.allocate(uniqueId());
        id.copyFrom(MemorySegment.ofArray(shared));
        var result = arena.allocate(ADDRESS);
        var init = api.function("ncclCommInitRank",
            FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT, uniqueId(), JAVA_INT));
        int code;
        try {
            code = (int)init.invokeExact(result, config.nodes(), id, config.rank());
        } catch (Throwable failure) {
            throw new IOException("Cannot call ncclCommInitRank", failure);
        }
        comm = result.get(ADDRESS, 0);
        // Initialization can fail after NCCL has written a handle to the output slot.
        resources.add(() -> {
            if (comm.address() != 0) api.call("ncclCommAbort", comm);
        });
        Native.check("ncclCommInitRank", code);
        if (comm.address() == 0) throw new IOException("NCCL returned no communicator.");
        return comm;
    }

    Collective operation(int bytes, boolean gather) throws IOException {
        return new Collective(arena, api, comm, stream, input, output, config, bytes, gather);
    }

    void finish() throws IOException {
        api.call("ncclCommFinalize", comm);
        // Destroy consumes the handle. Never abort a communicator after handing it to destroy.
        var handle = comm;
        comm = MemorySegment.NULL;
        api.call("ncclCommDestroy", handle);
    }
}
