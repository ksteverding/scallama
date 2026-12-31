package probe;

import java.io.IOException;
import java.nio.ByteBuffer;

// A rank owns one pair of native-order buffers per peer. Bit p selects peer p.
// A batch repeats the same message and leaves the last receive available.
interface Transfer {
    ByteBuffer send(int peer);
    ByteBuffer received(int peer);
    void exchange(int destinations, int sources, int batch) throws IOException;
}
