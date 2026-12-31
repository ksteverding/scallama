package probe;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.net.Inet4Address;
import java.net.InetAddress;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.HexFormat;

final class LinkTest {
    static void run() throws Exception {
        var ip = InetAddress.getByAddress(new byte[] { 127, 0, 2, 42 });
        var local = Inet4Address.ofLiteral(ip.getHostAddress());
        String hex = HexFormat.of().formatHex(local.getAddress());
        String tail = hex.substring(0, 4) + ":" + hex.substring(4);
        String gid = "0000:".repeat(5) + "ffff:" + tail;
        Path root = Files.createTempDirectory("link-test-");
        try {
            Path net = root.resolve("net/eth1");
            write(net, "mtu", "1500");
            write(net, "speed", "-1");
            write(net, "operstate", "down");
            Link down = Link.inspect(root, "eth1", local);
            check(down.rdma().isEmpty() && down.mbps() == 0, "no driver, speed unknown");
            String warning = describe(root, down);
            check(warning.contains("link eth1 is down") && warning.contains("1500 bytes or less"), "link warnings");

            write(net, "mtu", "9000");
            write(net, "speed", "100000");
            write(net, "operstate", "up");
            Path port = root.resolve("infiniband/testnic/ports/2");
            write(port, "state", "4: ACTIVE");
            write(port, "link_layer", "Ethernet");
            entry(port, 0, "IB/RoCE v1", "eth1", gid);
            entry(port, 1, "RoCE v2", "eth2", gid);
            entry(port, 2, "RoCE v2", "eth1", "::ffff:" + hex.substring(0, 4) + ":abcd");
            entry(port, 3, "RoCE v2", "eth1", "fe80::" + tail);
            entry(port, 4, "RoCE v2", "eth1", "invalid");
            entry(port, 256, "RoCE v2", "eth1", gid);
            check(Link.inspect(root, "eth1", local).rdma().isEmpty(), "reject mismatched GIDs");

            entry(port, 7, "RoCE v2", "eth1", gid);
            Link link = Link.inspect(root, "eth1", local);
            check(link.name().equals("eth1") && link.mtu() == 9000 && link.mbps() == 100000, "Ethernet");
            Link.Rdma rdma = link.rdma().orElseThrow();
            check(rdma.device().equals("testnic") && rdma.port() == 2 && rdma.index() == 7, "GID location");
            check(HexFormat.of().formatHex(rdma.gid()).equals(gid.replace(":", "")), "GID bytes");
            check(rdma.mtu() == 0, "missing RDMA MTU");
            check(describe(root, link).contains("GID index 7"), "selected index");
            check(!rdma.onlyIPv4(root), "ambiguous address on the RDMA port");
            write(port, "gids/2", "::");
            write(port, "gids/4", "::");
            check(rdma.onlyIPv4(root), "one IPv4 address despite duplicate GIDs");
            entry(port, 8, "RoCE v2", "vlan1", "::ffff:" + hex.substring(0, 4) + ":abcd");
            check(!rdma.onlyIPv4(root), "another VLAN shares the port");

            write(port, "active_mtu", "4096 (5)");
            write(port, "gids/7", "::FFFF:" + local.getHostAddress());
            check(Link.inspect(root, "eth1", local).rdma().orElseThrow().mtu() == 4096, "RDMA MTU");
            write(port, "state", "1: DOWN");
            check(Link.inspect(root, "eth1", local).rdma().isEmpty(), "down RDMA port");
        } finally {
            try (var files = Files.walk(root)) {
                for (Path file : files.sorted(Comparator.reverseOrder()).toList()) Files.delete(file);
            }
        }
    }

    private static void entry(Path port, int index, String type, String name, String gid) throws IOException {
        write(port, "gid_attrs/types/" + index, type);
        write(port, "gid_attrs/ndevs/" + index, name);
        write(port, "gids/" + index, gid);
    }

    private static void write(Path dir, String name, String value) throws IOException {
        Path file = dir.resolve(name);
        Files.createDirectories(file.getParent());
        Files.writeString(file, value + "\n");
    }

    private static String describe(Path root, Link link) {
        var bytes = new ByteArrayOutputStream();
        try (var out = new PrintStream(bytes)) {
            link.describe(root, out);
        }
        return bytes.toString();
    }

    private static void check(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
