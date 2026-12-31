package probe;

// Linux LP64. verbs-layout.c checks sizes, byte offsets and masks against verbs.h.
final class VerbsAbi {
    private VerbsAbi() {}

    // The trailing pthread fields differ between glibc on AArch64 and x86-64.
    // Only the layout check needs these two full sizes.
    static final int CONTEXT_SIZE = "aarch64".equals(System.getProperty("os.arch")) ? 336 : 328;
    static final int QP_SIZE = "aarch64".equals(System.getProperty("os.arch")) ? 168 : 160;

    static final int SYSFS_NAME_MAX = 64;
    static final int OPS_SIZE = 256, OPS = 8;
    static final int POLL_CQ = 96, POST_SEND = 208, POST_RECV = 216;
    static final int PORT_SIZE = 56, PORT_STATE = 0, ACTIVE_MTU = 8, LINK_LAYER = 46;
    static final int GID_SIZE = 16;
    static final int MR_SIZE = 48, LKEY = 36;

    static final int INIT_SIZE = 64, SEND_CQ = 8, RECV_CQ = 16;
    static final int CAP_SIZE = 20, CAP = 32;
    static final int MAX_SEND_WR = 32, MAX_RECV_WR = 36, MAX_SEND_SGE = 40, MAX_RECV_SGE = 44;
    static final int QP_TYPE = 52;
    static final int QP_NUM = 52;

    static final int ATTR_SIZE = 144, STATE = 0, PATH_MTU = 8, RQ_PSN = 20, SQ_PSN = 24, DEST_QPN = 28;
    static final int AH_SIZE = 32, AH = 56, ROUTE_SIZE = 24, ROUTE = 56;
    static final int DGID = 56, SGID_INDEX = 76, HOP_LIMIT = 77, IS_GLOBAL = 85, AH_PORT = 86;
    static final int MAX_RD_ATOMIC = 126, MAX_DEST_RD_ATOMIC = 127, MIN_RNR_TIMER = 128;
    static final int PORT_NUM = 129, TIMEOUT = 130, RETRY_CNT = 131, RNR_RETRY = 132;
    static final int INIT_MASK = 0x39, RTR_MASK = 0x129181, RTS_MASK = 0x12e01;

    static final int SGE_SIZE = 16, ADDR = 0, LENGTH = 8, SGE_LKEY = 12;
    static final int SEND_SIZE = 128, SEND_ID = 0, SEND_LIST = 16, SEND_COUNT = 24;
    static final int OPCODE = 28, SEND_FLAGS = 32;
    static final int RECV_SIZE = 32, RECV_ID = 0, RECV_LIST = 16, RECV_COUNT = 24;
    static final int WC_SIZE = 48, WC_ID = 0, STATUS = 8, WC_OPCODE = 12, BYTE_LEN = 20;
}
