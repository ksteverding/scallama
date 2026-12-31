package probe;

import java.io.IOException;
import java.io.PrintStream;
import java.io.UncheckedIOException;
import java.net.Inet4Address;
import java.net.Inet6Address;
import java.net.InetAddress;
import java.net.NetworkInterface;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HexFormat;
import java.util.List;
import java.util.Optional;

// MTUs are in bytes. Zero means that sysfs did not report the speed or MTU.
record Link(String name, int mtu, int mbps, Optional<Link.Rdma> rdma) {
    private static final Path SYS = Path.of("/sys/class");

    record Rdma(String device, int port, int index, byte[] gid, int mtu) {
        Rdma {
            gid = gid.clone();
        }

        @Override public byte[] gid() {
            return gid.clone();
        }

        // NCCL's automatic selection searches the whole port, including other VLANs.
        boolean onlyIPv4(Path root) {
            var directory = root.resolve("infiniband").resolve(device).resolve("ports")
                                .resolve(Integer.toString(port)).resolve("gids");
            boolean found = false;
            for (var entry : entries(directory)) {
                try {
                    var address = Inet6Address.ofLiteral(read(entry));
                    if (address instanceof Inet4Address) {
                        if (!address.equals(InetAddress.getByAddress(gid))) return false;
                        if (number(entry.getFileName().toString()) == index) found = true;
                    }
                } catch (IOException | IllegalArgumentException invalid) {
                    return false;
                }
            }
            return found;
        }
    }

    static Link inspect(Inet4Address local) throws IOException {
        var network = Optional.ofNullable(NetworkInterface.getByInetAddress(local));
        // Linux can bind other addresses in 127/8 with just one address listed on lo.
        if (network.isEmpty() && local.isLoopbackAddress()) {
            network = Optional.ofNullable(NetworkInterface.getByInetAddress(InetAddress.getLoopbackAddress()));
        }
        var nic = network.orElseThrow(() -> new IOException("No interface has address " + local.getHostAddress()));
        return inspect(SYS, nic.getName(), local);
    }

    static Link inspect(Path root, String name, Inet4Address local) {
        Path net = root.resolve("net").resolve(name);
        int mtu = Math.max(0, number(read(net.resolve("mtu"))));
        int speed = Math.max(0, number(read(net.resolve("speed"))));
        return new Link(name, mtu, speed, findGid(root.resolve("infiniband"), name, local));
    }

    private static Optional<Rdma> findGid(Path devices, String name, Inet4Address local) {
        for (Path device : entries(devices)) {
            for (Path port : entries(device.resolve("ports"))) {
                int portNumber = number(port.getFileName().toString());
                if (portNumber < 1 || portNumber > 255 ||
                    !read(port.resolve("link_layer")).equals("Ethernet") ||
                    !read(port.resolve("state")).equals("4: ACTIVE")) continue;

                for (Path entry : entries(port.resolve("gids"))) {
                    String slot = entry.getFileName().toString();
                    int index = number(slot);
                    if (index < 0 || index > 255 || !matches(read(entry), local)) continue;
                    if (!read(port.resolve("gid_attrs/ndevs").resolve(slot)).equals(name) ||
                        !read(port.resolve("gid_attrs/types").resolve(slot)).equals("RoCE v2")) continue;

                    // Verbs needs all 16 bytes, including the IPv4-mapped prefix.
                    byte[] gid = ByteBuffer.allocate(16).putInt(8, 0xffff).put(12, local.getAddress()).array();
                    return Optional.of(new Rdma(device.getFileName().toString(), portNumber,
                                                 index, gid, activeMtu(port)));
                }
            }
        }
        return Optional.empty();
    }

    private static boolean matches(String gid, Inet4Address local) {
        try {
            // ofLiteral returns an Inet4Address for mapped addresses and never uses DNS.
            return Inet6Address.ofLiteral(gid).equals(local);
        } catch (IllegalArgumentException _) {
            return false;
        }
    }

    private static int activeMtu(Path port) {
        // Standard Linux sysfs omits this attribute. Verbs can query the port directly.
        int bytes = number(read(port.resolve("active_mtu")).split("\\s+", 2)[0]);
        return switch (bytes) {
            case 256, 512, 1024, 2048, 4096 -> bytes;
            default -> 0;
        };
    }

    private static int number(String text) {
        try {
            return Integer.parseInt(text);
        } catch (NumberFormatException _) {
            return -1;
        }
    }

    // Missing drivers and unused or disappearing GID entries must leave TCP usable.
    private static String read(Path file) {
        try {
            return Files.readString(file).strip();
        } catch (IOException _) {
            return "";
        }
    }

    private static List<Path> entries(Path dir) {
        try (var paths = Files.list(dir)) {
            return paths.sorted().toList();
        } catch (IOException | UncheckedIOException _) {
            return List.of();
        }
    }

    void describe() {
        describe(SYS, System.err);
    }

    void describe(Path root, PrintStream out) {
        String state = read(root.resolve("net").resolve(name).resolve("operstate"));
        out.printf("Interface %s  state %s  MTU %s  speed %s%n", name,
                   state.isEmpty() ? "unknown" : state, mtu == 0 ? "unknown" : mtu + " bytes",
                   mbps == 0 ? "unknown" : mbps + " Mbit/s");
        if (!state.isEmpty() && !state.equals("unknown") && !state.equals("up"))
            out.printf("Warning: link %s is %s%n", name, state);
        if (mtu > 0 && mtu <= 1500)
            out.println("Warning: the interface uses an MTU of 1500 bytes or less");
        rdma.ifPresentOrElse(r -> out.printf("RoCE v2  device %s  port %d  GID index %d  GID %s  active MTU %s%n",
                r.device(), r.port(), r.index(), HexFormat.of().formatHex(r.gid()),
                r.mtu() == 0 ? "unknown" : r.mtu() + " bytes"),
            () -> out.println("No active RoCE v2 GID matches the local address and interface"));
    }
}
