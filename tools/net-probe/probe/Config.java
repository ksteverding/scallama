package probe;

import java.net.*;
import java.util.*;

record Config(int rank, List<List<InetSocketAddress>> endpoints, int reps, int warmup,
              int timeout, List<Integer> sizes) {
    static final String USAGE = """
        java --enable-native-access=ALL-UNNAMED probe/Main.java RANK IP:PORT[,IP:PORT] ... < token
        Supply two to four nodes in rank order, starting at zero, and a 64-digit hex token on stdin.
        Optional trailing pairs: --reps 2000 --warmup 200 --timeout 900 --hidden-bytes N""";

    static Config parse(String[] args) {
        if (args.length < 3) throw new IllegalArgumentException(USAGE);
        int rank = Integer.parseInt(args[0]);
        var nodes = new ArrayList<List<InetSocketAddress>>();
        var named = new HashSet<InetSocketAddress>();
        int i = 1;
        while (i < args.length && !args[i].startsWith("--")) {
            var addresses = Arrays.stream(args[i++].split(",", -1)).map(Config::endpoint).toList();
            if (addresses.size() > 2 || (!nodes.isEmpty() && nodes.getFirst().size() != addresses.size()))
                throw new IllegalArgumentException("Give each node the same number of addresses, one or two.");
            for (var address : addresses)
                if (!named.add(address)) throw new IllegalArgumentException("Duplicate endpoint.");
            nodes.add(addresses);
        }
        if (nodes.size() < 2 || nodes.size() > 4 || rank < 0 || rank >= nodes.size())
            throw new IllegalArgumentException(USAGE);

        int reps = 2000, warmup = 200, timeout = 900;
        var sizes = new TreeSet<Integer>();
        for (int bytes = 1024; bytes <= 65536; bytes *= 2) sizes.add(bytes);
        for (; i < args.length; i += 2) {
            if (i + 1 == args.length) throw new IllegalArgumentException(USAGE);
            int n = Integer.parseInt(args[i + 1]);
            if (n < 1 || n > 100000) throw new IllegalArgumentException("Counts must be in 1..100000.");
            switch (args[i]) {
                case "--reps" -> reps = n;
                case "--warmup" -> warmup = n;
                case "--timeout" -> timeout = n;
                case "--hidden-bytes" -> {
                    if (n < 1024 || n > 65536 || n % 4 != 0)
                        throw new IllegalArgumentException("Use a multiple of four between 1024 and 65536 bytes.");
                    sizes.add(n);
                }
                default -> throw new IllegalArgumentException(USAGE);
            }
        }
        return new Config(rank, List.copyOf(nodes), reps, warmup, timeout, List.copyOf(sizes));
    }

    private static InetSocketAddress endpoint(String value) {
        String[] parts = value.split(":", -1);
        if (parts.length != 2 || !parts[0].matches("[0-9]+(\\.[0-9]+){3}"))
            throw new IllegalArgumentException("Use a numeric IPv4 address and a port.");
        var ip = Inet4Address.ofLiteral(parts[0]);
        int port = Integer.parseInt(parts[1]);
        if (!ip.getHostAddress().equals(parts[0]) || ip.isAnyLocalAddress() || ip.isMulticastAddress()
                || Byte.toUnsignedInt(ip.getAddress()[0]) >= 240 || port < 1 || port > 65535)
            throw new IllegalArgumentException("Name a specific unicast IPv4 address and a nonzero port.");
        return new InetSocketAddress(ip, port);
    }

    int nodes() { return endpoints.size(); }
    int paths() { return endpoints.getFirst().size(); }
    InetSocketAddress address(int peer, int path) { return endpoints.get(peer).get(path); }
    String protocol() { return "probe2 " + endpoints + " " + reps + " " + warmup + " " + timeout + " " + sizes; }
}
