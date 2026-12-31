package probe;

import java.io.IOException;
import java.nio.file.Path;
import java.util.*;

final class NcclLaunch {
    // Main's deadline thread can stop the child even during a blocked native call.
    private volatile Process child;

    void stop() {
        Process process = child;
        if (process != null && process.isAlive()) process.destroyForcibly();
    }

    static ProcessBuilder command(String[] args, Map<String, String> settings) {
        var command = new ArrayList<String>();
        command.add(Path.of(System.getProperty("java.home"), "bin", "java").toString());
        command.add("--enable-native-access=ALL-UNNAMED");
        var source = System.getProperty("jdk.launcher.sourcefile");
        if (source != null) command.add(Path.of(source).resolveSibling("Nccl.java").toString());
        else {
            command.add("-cp");
            command.add(System.getProperty("java.class.path"));
            command.add("probe.Nccl");
        }
        command.addAll(List.of(args));
        var builder = new ProcessBuilder(command);
        var env = builder.environment();
        env.keySet().removeIf(k -> k.startsWith("NCCL_"));
        env.putAll(settings);
        return builder.redirectOutput(ProcessBuilder.Redirect.INHERIT).redirectError(ProcessBuilder.Redirect.INHERIT);
    }

    void run(ProcessBuilder builder, byte[] key) throws IOException, InterruptedException {
        try {
            child = builder.start();
            // Keep the pipe open until normal exit so the child can detect a lost parent.
            try (var pipe = child.getOutputStream()) {
                pipe.write(key);
                pipe.flush();
                Arrays.fill(key, (byte)0);
                if (child.waitFor() != 0) throw new IOException("NCCL process failed.");
            }
        } finally {
            Arrays.fill(key, (byte)0);
            stop();
        }
    }
}
