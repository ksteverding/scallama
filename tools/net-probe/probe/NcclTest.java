package probe;

import java.io.IOException;
import java.lang.foreign.*;
import java.net.InetAddress;
import java.nio.file.Path;
import java.security.SecureRandom;
import java.util.*;

public final class NcclTest {
    public static void main(String[] args) throws Exception {
        if (args[args.length - 1].equals("wait")) {
            byte[] key = new byte[32];
            new SecureRandom().nextBytes(key);
            new NcclLaunch().run(NcclLaunch.command(Arrays.copyOf(args, args.length - 1), Map.of()), key);
            return;
        }
        if (args[args.length - 1].equals("launch")) {
            // Reuse the same ports. The child must decline loopback before loading native libraries.
            var command = Arrays.copyOf(args, args.length - 1);
            var config = Config.parse(command);
            byte[] key;
            try (var mesh = new Mesh(config)) {
                mesh.open(System.in.readNBytes(64));
                key = mesh.newKey();
            }
            new NcclLaunch().run(NcclLaunch.command(command, Map.of()), key);
            return;
        }
        var lib = Path.of(args[args.length - 1]);
        try (var arena = Arena.ofConfined()) {
            var api = new Native(SymbolLookup.libraryLookup(lib, arena));
            if (args.length == 1) {
                policy();
                faults(api);
            } else {
                boolean mixed = args[args.length - 2].equals("mixed");
                Config config = Config.parse(Arrays.copyOf(args, args.length - (mixed ? 2 : 1)));
                try (var mesh = new Mesh(config)) {
                    mesh.openControl(System.in.readNBytes(64));
                    var measure = new Measure(mesh);
                    if (mixed) api.call("probe_test", config.rank() == 1 ? 13 : 14);
                    else measure.heading();
                    Nccl.measure(measure, "Socket", () -> api);
                    api.call("probe_test", 0);
                }
            }
        }
    }

    // Inject an error on an isolated rank. No network or driver is involved.
    private static void faults(Native api) throws IOException {
        var config = new Config(0, Collections.nCopies(4, List.of()), 3, 1, 5, List.of(1024, 65536));
        var failures = List.of("ncclAllReduce expected", "ncclAllGather expected", "asynchronous NCCL",
                               "cudaMalloc", "ncclSetEncryption", "ncclCommFinalize", "NCCL version",
                               "ncclCommInitRank", "ncclAllReduce failed", "cudaStreamQuery",
                               "ncclCommGetAsyncError", "asynchronous NCCL");
        for (int i = 0; i < failures.size(); i++) {
            api.call("probe_test", i + 1);
            try (var arena = Arena.ofConfined(); var resources = new Resources()) {
                byte[] psk = new byte[32];
                new SecureRandom().nextBytes(psk);
                var nccl = new Nccl(arena, resources, api, config, psk);
                nccl.connect(nccl.id());
                for (boolean gather : new boolean[]{false, true}) {
                    var op = nccl.operation(1024, gather);
                    op.batch(3);
                    op.verify(true);
                }
                nccl.finish();
                throw new AssertionError("Missed " + failures.get(i));
            } catch (IOException failure) {
                if (!failure.getMessage().contains(failures.get(i))) throw failure;
            }
            api.call("probe_test", 0);
        }
    }

    private static void policy() throws IOException {
        var a = InetAddress.getByAddress(new byte[]{127, 0, 0, 1});
        var b = InetAddress.getByAddress(new byte[]{127, 0, 0, 2});
        NcclNetwork.validate("eth0", a, List.of(a));
        for (var name : List.of("eth0,eth1", "eth0:1", "=eth0", "", "^lo"))
            reject(() -> NcclNetwork.validate(name, a, List.of(a)));
        reject(() -> NcclNetwork.validate("eth0", a, List.of(b)));
        reject(() -> NcclNetwork.validate("eth0", a, List.of(a, b)));

        var devices = List.of(new Link.Rdma("hca0", 1, 7, new byte[16], 0),
                              new Link.Rdma("hca1", 2, 7, new byte[16], 0));
        var settings = NcclNetwork.options(List.of("eth0", "eth1"), devices);
        if (!"7".equals(settings.get("NCCL_IB_GID_INDEX")))
            throw new AssertionError("A second VLAN can select a different IP on the same RDMA port");
        var different = List.of(devices.getFirst(), new Link.Rdma("hca1", 2, 6, new byte[16], 0));
        if (NcclNetwork.options(List.of("eth0", "eth1"), different).containsKey("NCCL_IB_GID_INDEX"))
            throw new AssertionError("Applied one GID index to two ports with different indexes");
        var child = NcclLaunch.command(new String[0], settings);
        var env = child.environment();
        NcclNetwork.check(settings, env);
        if (!"=eth0,eth1".equals(env.get("NCCL_SOCKET_IFNAME")) ||
            !"=hca0:1,hca1:2".equals(env.get("NCCL_IB_HCA")) ||
            !"AF_INET".equals(env.get("NCCL_SOCKET_FAMILY")) ||
            !"0".equals(env.get("NCCL_RAS_ENABLE")) ||
            !"0".equals(env.get("NCCL_RUN_DIAGNOSTICS")) ||
            !"none".equals(env.get("NCCL_NET_PLUGIN"))) throw new AssertionError("Unrestricted listener");
        env.put("NCCL_COMM_ID", "");
        reject(() -> NcclNetwork.check(settings, env));
        env.remove("NCCL_COMM_ID");
        env.put("NCCL_SOCKET_IFNAME", "eth");
        reject(() -> NcclNetwork.check(settings, env));
    }

    private static void reject(Resources.Release action) {
        try {
            action.run();
            throw new AssertionError("Accepted ambiguous listener settings");
        } catch (IOException expected) {
            // Refused before calling NCCL.
        }
    }
}
