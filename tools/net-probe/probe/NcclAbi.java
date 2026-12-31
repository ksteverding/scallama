package probe;

import java.lang.foreign.MemoryLayout;

import static java.lang.foreign.MemoryLayout.PathElement.groupElement;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;

// Linux LP64. nccl-layout.c checks these values against NCCL 2.32.7.
final class NcclAbi {
    private NcclAbi() {}

    static final int INT_SIZE = 4, UINT_SIZE = 4, SIZE_T_SIZE = 8;
    static final int POINTER_SIZE = 8, COMM_SIZE = 8, STREAM_SIZE = 8;
    static final int RESULT_SIZE = 4, TYPE_SIZE = 4, OP_SIZE = 4, ENCRYPTION_MODE_SIZE = 4;
    static final int SUCCESS = 0, INT32 = 2, SUM = 0;

    static final int ID_BYTES = 128;
    static final int ID_SIZE = Math.toIntExact(uniqueId().byteSize());
    static final int ID_ALIGN = Math.toIntExact(uniqueId().byteAlignment());
    static final int ID_INTERNAL = Math.toIntExact(uniqueId().byteOffset(groupElement("internal")));

    static final int ENCRYPTION_SIZE = 32, ENCRYPTION_ALIGN = 8;
    static final int SIZE = 0, MAGIC = 8, VERSION = 12, MODE = 16, PSK = 24;
    static final int INITIAL_SIZE = ENCRYPTION_SIZE, API_MAGIC = 0xcafebeef, VERSION_CODE = 23207;
    static final int MODE_NONE = 0, INITIAL_PSK = 0, MODE_PSK = 1;

    // ncclCommInitRank takes the struct containing the byte array by value.
    static MemoryLayout uniqueId() {
        return MemoryLayout.structLayout(MemoryLayout.sequenceLayout(ID_BYTES, JAVA_BYTE).withName("internal"));
    }
}
