package probe;

import java.io.IOException;
import java.util.Arrays;
import java.util.Locale;
import java.util.Optional;

record Measure(Mesh mesh) {
    interface Setup<T> {
        T open() throws IOException;
    }

    <T> Optional<T> setup(String name, int size, Setup<T> setup) throws IOException {
        Optional<T> resource;
        String reason = "Check the setup on the other nodes.";
        try {
            resource = Optional.of(setup.open());
        } catch (IOException | LinkageError | IllegalCallerException unavailable) {
            reason = unavailable.getMessage();
            resource = Optional.empty();
        }
        if (mesh.agree(resource.isPresent())) return resource;
        // A later failure leaves a partial table that the caller must discard.
        if (size != mesh.config.sizes().getFirst())
            throw new IOException(name + " failed at " + size + " bytes. " + reason);
        System.err.println(name + " skipped. " + reason);
        return Optional.empty();
    }

    interface Work {
        void once() throws IOException;
        void batch(int times) throws IOException;
        void verify(boolean batch) throws IOException;
    }

    void heading() {
        if (mesh.config.rank() == 0) {
            System.out.println("way\tnodes\tbytes\tmedian_us\tp95_us\tp99_us\tgbit_s");
            System.err.printf("%-24s %5s %6s %12s %12s %12s %10s%n",
                "way", "nodes", "bytes", "median_us", "p95_us", "p99_us", "gbit_s");
        }
    }

    void transfers(String name, String paths, int size, Transfer io, int speed) throws IOException {
        for (var kind : Exchange.Kind.values()) {
            int factor = kind == Exchange.Kind.ALL ? mesh.config.nodes() - 1 : 1;
            double rate = run(name + "-" + kind.name + "-" + paths, size, factor,
                              new Exchange(kind, io, mesh.config, size));
            if (kind == Exchange.Kind.RING && size == 65536 && speed > 0 && rate < speed / 5000.0)
                System.err.println("The large transfer reached less than a fifth of the reported link speed. "
                    + "Check routing, both interfaces and CPU load.");
        }
    }

    double run(String way, int size, int factor, Work operation) throws IOException {
        Config config = mesh.config;
        var times = new long[config.reps()];
        mesh.barrier();
        for (int i = 0; i < config.warmup(); i++) operation.once();
        operation.verify(false);
        mesh.barrier();
        for (int i = 0; i < times.length; i++) {
            long start = System.nanoTime();
            operation.once();
            times[i] = System.nanoTime() - start;
        }
        operation.verify(false);
        mesh.maxima(times);

        int batch = Math.min(config.reps(), 1024);
        operation.batch(Math.min(config.warmup(), 32));
        operation.verify(true);
        mesh.barrier();
        long start = System.nanoTime();
        operation.batch(batch);
        long[] elapsed = {System.nanoTime() - start};
        operation.verify(true);
        mesh.maxima(elapsed);
        mesh.barrier();
        double rate = rate(size, factor, batch, elapsed[0]);
        if (config.rank() == 0) {
            Arrays.sort(times);
            Object[] row = {way, config.nodes(), size, percentile(times, 50),
                            percentile(times, 95), percentile(times, 99), rate};
            System.err.printf(Locale.ROOT, "%-24s %5d %6d %12.3f %12.3f %12.3f %10.4f%n", row);
            System.out.printf(Locale.ROOT, "%s\t%d\t%d\t%.3f\t%.3f\t%.3f\t%.6f%n", row);
            if (System.out.checkError()) throw new IOException("Could not write TSV.");
        }
        return rate;
    }

    static double percentile(long[] sorted, int percent) {
        return sorted[(sorted.length * percent - 1) / 100] / 1000.0;
    }

    static double rate(int bytes, int factor, int batch, long elapsed) {
        return 8.0 * bytes * factor * batch / elapsed;
    }
}
