package probe;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

public final class Checks {
    public static void main(String[] args) throws Exception {
        long[] sorted = new long[2000];
        for (int i = 0; i < sorted.length; i++) sorted[i] = (i + 1) * 1000L;
        if (Measure.percentile(sorted, 50) != 1000 || Measure.percentile(sorted, 95) != 1900 ||
            Measure.percentile(sorted, 99) != 1980 || Measure.rate(65536, 3, 65536, 1L << 32) != 24)
            throw new AssertionError("Unexpected nearest rank or bit rate");
        ControlTest.run();
        LinkTest.run();
        wrongContributions();
        stopOnReleaseFailure();
    }

    private static void wrongContributions() throws IOException {
        // On rank one a driver returning the local send buffer for both peers
        // must not look like a successful three-rank reduction.
        int size = 1028;
        Config config = new Config(1, Collections.nCopies(3, List.of()), 1, 1, 5, List.of(size));
        var echo = new Transfer() {
            final ByteBuffer local = ByteBuffer.allocate(size);
            public ByteBuffer send(int peer) { return local; }
            public ByteBuffer received(int peer) { return local; }
            public void exchange(int destinations, int sources, int batch) {}
        };
        var sum = new Exchange(Exchange.Kind.SUM, echo, config, size);
        sum.once();
        try {
            sum.verify(false);
            throw new AssertionError("Accepted three copies of rank one's input");
        } catch (IOException expected) {
            if (!expected.getMessage().contains("all-reduce expected")) throw expected;
        }
    }

    private static void stopOnReleaseFailure() {
        var resources = new Resources();
        var calls = new ArrayList<String>();
        var failure = new IOException("Could not deregister the region");
        resources.add(() -> calls.add("memory"));
        resources.add(() -> {
            calls.add("region");
            throw failure;
        });
        resources.add(() -> calls.add("queue"));
        try {
            resources.close();
            throw new AssertionError("Ignored the release failure");
        } catch (IOException caught) {
            if (caught != failure) throw new AssertionError("Replaced the release failure", caught);
        }
        if (!calls.equals(List.of("queue", "region")))
            throw new AssertionError("Unexpected release order " + calls);
    }
}
