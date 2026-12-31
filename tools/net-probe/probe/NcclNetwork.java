package probe;

import java.io.IOException;
import java.net.*;
import java.nio.file.*;
import java.util.*;

// NCCL opens sockets itself. Only the child receives its library settings.
// The parent and the child independently check the interface selection.
final class NcclNetwork {
    static Map<String, String> settings(Config config, boolean verbs) throws IOException {
        var names = new ArrayList<String>();
        var devices = new ArrayList<Link.Rdma>();
        for (int path = 0; path < config.paths(); path++) {
            var address = config.address(config.rank(), path).getAddress();
            if (address.isLoopbackAddress()) throw new IOException("Loopback measures TCP only.");
            var matches = NetworkInterface.networkInterfaces()
                .filter(nic -> nic.inetAddresses().anyMatch(address::equals)).toList();
            if (matches.size() != 1) throw new IOException("The local address must identify one interface.");
            var nic = matches.getFirst();
            if (!nic.isUp() || nic.isLoopback() || nic.isVirtual() || nic.subInterfaces().findAny().isPresent())
                throw new IOException("Use an active interface without address aliases.");
            var ipv4 = nic.inetAddresses().filter(Inet4Address.class::isInstance).toList();
            validate(nic.getName(), address, ipv4);
            if (names.contains(nic.getName())) throw new IOException("Give each path a different interface.");
            names.add(nic.getName());
            if (verbs) {
                var rdma = Link.inspect(Inet4Address.ofLiteral(address.getHostAddress())).rdma()
                    .orElseThrow(() -> new IOException("The RoCE mapping changed."));
                if (!rdma.device().matches("[a-zA-Z0-9_.-]{1,63}"))
                    throw new IOException("Cannot select the RDMA device by its exact name.");
                devices.add(rdma);
            }
        }
        // NCCL has just one GID index setting per process. If the paths need
        // different indexes, automatic selection must be unambiguous on both.
        if (!devices.isEmpty() && !sameIndex(devices) &&
            devices.stream().anyMatch(d -> !d.onlyIPv4(Path.of("/sys/class"))))
            return options(names, List.of());
        return options(names, devices);
    }

    private static boolean sameIndex(List<Link.Rdma> devices) {
        return devices.stream().allMatch(d -> d.index() == devices.getFirst().index());
    }

    static void validate(String name, InetAddress expected, List<InetAddress> ipv4) throws IOException {
        if (!name.matches("[a-zA-Z0-9_.-]{1,15}") || !ipv4.equals(List.of(expected)))
            throw new IOException("NCCL needs an unambiguous interface name with just the named IPv4 address.");
    }

    static Map<String, String> options(List<String> names, List<Link.Rdma> devices) {
        var settings = new HashMap<String, String>();
        settings.put("NCCL_SOCKET_FAMILY", "AF_INET");
        settings.put("NCCL_SOCKET_IFNAME", "=" + String.join(",", names));
        settings.put("NCCL_NET", devices.isEmpty() ? "Socket" : "IB");
        if (devices.isEmpty()) settings.put("NCCL_IB_DISABLE", "1");
        else {
            var ports = devices.stream().map(d -> d.device() + ":" + d.port()).toList();
            settings.put("NCCL_IB_HCA", "=" + String.join(",", ports));
            if (sameIndex(devices))
                settings.put("NCCL_IB_GID_INDEX", Integer.toString(devices.getFirst().index()));
            settings.put("NCCL_IB_ADDR_FAMILY", "AF_INET");
            settings.put("NCCL_IB_ROCE_VERSION_NUM", "2");
            settings.put("NCCL_NET_GDR_LEVEL", "LOC");
        }
        for (var plugin : List.of("ENV", "NET", "GIN", "RMA", "TUNER", "PROFILER"))
            settings.put("NCCL_" + plugin + "_PLUGIN", "none");
        for (var option : List.of("RAS_ENABLE", "OOB_NET_ENABLE", "COLLNET_ENABLE", "RUN_DIAGNOSTICS",
                                  "RUN_RAS_DIAGNOSTICS", "GDRCOPY_ENABLE", "RMA_EAGER_INIT", "MNNVL_ENABLE"))
            settings.put("NCCL_" + option, "0");
        settings.put("NCCL_COMM_BLOCKING", "1");
        settings.put("NCCL_CONF_FILE", "/dev/null");
        settings.put("NCCL_DEBUG_FILE", "/dev/null");
        return settings;
    }

    static void check(Map<String, String> expected, Map<String, String> environment) throws IOException {
        if (!environment.entrySet().containsAll(expected.entrySet()) ||
            environment.keySet().stream().anyMatch(k -> k.startsWith("NCCL_") && !expected.containsKey(k)))
            throw new IOException("The NCCL network settings changed.");
    }

    static String checkChild(Config config) throws IOException {
        var expected = settings(config, "IB".equals(System.getenv("NCCL_NET")));
        check(expected, System.getenv());
        // NCCL always reads the system file. NCCL_COMM_ID there would bypass the interface filter.
        if (!Files.notExists(Path.of("/etc/nccl.conf"), LinkOption.NOFOLLOW_LINKS))
            throw new IOException("Cannot exclude network overrides from the system NCCL configuration.");
        return expected.get("NCCL_NET");
    }
}
