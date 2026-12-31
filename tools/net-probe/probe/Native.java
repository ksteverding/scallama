package probe;

import java.io.IOException;
import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.nio.ByteOrder;
import java.util.Arrays;

import static java.lang.foreign.ValueLayout.*;

// Setup only. Calls in the timed loop have fixed method handles.
final class Native {
    private final SymbolLookup symbols;

    Native(SymbolLookup... sources) {
        symbols = Arrays.stream(sources).reduce(SymbolLookup::or).orElseThrow();
    }

    static SymbolLookup library(String... names) throws IOException {
        if (ADDRESS.byteSize() != 8 || ByteOrder.nativeOrder() != ByteOrder.LITTLE_ENDIAN
                || !System.getProperty("os.name").equals("Linux"))
            throw new IOException("Native measurements need little-endian 64-bit Linux.");
        for (String name : names) {
            try {
                // Keep drivers loaded until process exit, including on teardown errors.
                return SymbolLookup.libraryLookup(name, Arena.global());
            } catch (IllegalArgumentException ignored) {
                // Try the next installed version.
            }
        }
        throw new IOException("Could not load " + String.join(" or ", names));
    }

    static SymbolLookup cuda() throws IOException {
        return library("libcudart.so.13", "libcudart.so.12", "libcudart.so");
    }

    MethodHandle function(String symbol, FunctionDescriptor descriptor) throws IOException {
        var address = symbols.find(symbol).orElseThrow(() -> new IOException("Missing " + symbol));
        return Linker.nativeLinker().downcallHandle(address, descriptor);
    }

    private static MemoryLayout type(Object value) {
        return switch (value) {
            case Byte ignored -> JAVA_BYTE;
            case Integer ignored -> JAVA_INT;
            case Long ignored -> JAVA_LONG;
            case MemorySegment ignored -> ADDRESS;
            default -> throw new IllegalArgumentException("Unknown native argument type");
        };
    }

    private Object invoke(String symbol, boolean pointer, Object[] args) throws IOException {
        var types = Arrays.stream(args).map(Native::type).toArray(MemoryLayout[]::new);
        var descriptor = symbol.equals("ibv_free_device_list") ? FunctionDescriptor.ofVoid(types)
            : FunctionDescriptor.of(pointer ? ADDRESS : JAVA_INT, types);
        var handle = function(symbol, descriptor);
        try {
            return handle.invokeWithArguments(args);
        } catch (Throwable failure) {
            throw new IOException("Cannot call " + symbol, failure);
        }
    }

    MemorySegment pointer(String symbol, Object... args) throws IOException {
        if (invoke(symbol, true, args) instanceof MemorySegment result && result.address() != 0) return result;
        throw new IOException(symbol + " returned a null pointer");
    }

    void call(String symbol, Object... args) throws IOException {
        if (invoke(symbol, false, args) instanceof Integer code) check(symbol, code);
    }

    static void check(String symbol, int code) throws IOException {
        if (code != 0) throw new IOException(symbol + " failed with status " + code);
    }
}
