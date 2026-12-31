package probe;

import java.io.IOException;
import java.net.Inet4Address;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.TimeUnit;

public final class Main {
    public static void main(String[] args) {
        if (Arrays.equals(args, new String[]{"--help"})) {
            System.err.println(Config.USAGE);
            return;
        }
        try {
            var config = Config.parse(args);
            var launch = new NcclLaunch();
            watchdog(config, launch);
            run(config, launch, args);
        } catch (Exception | LinkageError failure) {
            System.err.println("Probe failed. " + Objects.toString(failure.getMessage(), failure.getClass().getSimpleName()));
            System.exit(1);
        }
    }

    static void watchdog(Config config, NcclLaunch launch) {
        // A blocked native call cannot be interrupted by closing a Java channel.
        Thread.ofPlatform().daemon().start(() -> {
            try {
                TimeUnit.SECONDS.sleep(config.timeout());
                launch.stop();
                // A full diagnostics pipe must not keep the watchdog alive.
                var report = Thread.ofPlatform().daemon().start(() ->
                    System.err.println("Probe timed out. Check the rank list, peer processes and links."));
                report.join(100);
                Runtime.getRuntime().halt(2);
            } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
        });
    }

    private static byte[] token() throws IOException {
        byte[] line = System.in.readNBytes(64);
        int end = System.in.read();
        if (line.length != 64 || (end != -1 && end != '\n' && end != '\r')
                || !new String(line, StandardCharsets.US_ASCII).matches("[0-9a-fA-F]{64}"))
            throw new IOException("Provide a fresh random 64-digit hex token on stdin.");
        return HexFormat.of().parseHex(new String(line, StandardCharsets.US_ASCII));
    }

    private static void run(Config config, NcclLaunch launch, String[] args) throws Exception {
        var links = new ArrayList<Link>();
        for (int path = 0; path < config.paths(); path++) {
            var local = config.address(config.rank(), path).getAddress();
            var link = Link.inspect(Inet4Address.ofLiteral(local.getHostAddress()));
            link.describe();
            links.add(link);
        }
        if (links.size() == 2 && links.getFirst().name().equals(links.getLast().name()))
            System.err.println("Both addresses use the same interface.");
        ProcessBuilder command;
        byte[] childKey;
        try (var mesh = new Mesh(config)) {
            byte[] key = token();
            try { mesh.open(key); }
            finally { Arrays.fill(key, (byte)0); }
            System.err.printf("Rank %d of %d. %d warm-up and %d timed rounds. TCP_NODELAY, user-space polling.%n",
                              config.rank(), config.nodes(), config.warmup(), config.reps());
            if (BusyPoll.enable(mesh, BusyPoll.DESCRIPTORS))
                System.err.printf("SO_BUSY_POLL enabled on %d data sockets. Driver activity is unknown.%n",
                                  4 * (config.nodes() - 1));
            else
                System.err.println("SO_BUSY_POLL unavailable on at least one rank. Keeping socket defaults.");
            var measure = new Measure(mesh);
            measure.heading();
            for (int streams : new int[]{1, 4}) {
                int speed = streams == 1 ? links.getFirst().mbps() : links.stream().mapToInt(Link::mbps).min().orElse(0);
                for (int size : config.sizes()) {
                    var tcp = new Tcp(mesh.data, config.rank(), size, streams);
                    measure.transfers("tcp", Integer.toString(streams), size, tcp, speed);
                }
            }
            boolean verbs = Verbs.measure(measure, links);
            var plan = measure.setup("NCCL", config.sizes().getFirst(), () -> NcclNetwork.settings(config, verbs));
            if (plan.isEmpty()) return;
            var settings = plan.get();
            if (verbs && !mesh.agree("IB".equals(settings.get("NCCL_NET")))) {
                System.err.println("NCCL will use sockets. A node cannot select the named GIDs together.");
                settings = NcclNetwork.settings(config, false);
            }
            command = NcclLaunch.command(args, settings);
            childKey = mesh.newKey();
        }
        launch.run(command, childKey);
    }
}
