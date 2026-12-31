package probe;

import java.io.IOException;
import java.util.ArrayDeque;

final class Resources implements AutoCloseable {
    interface Release { void run() throws IOException; }

    private final ArrayDeque<Release> stack = new ArrayDeque<>();

    void add(Release release) { stack.push(release); }

    // Stop on failure. A live queue may still refer to the next resource,
    // and a registered region must remain allocated until deregistration.
    public void close() throws IOException {
        while (!stack.isEmpty()) stack.pop().run();
    }
}
