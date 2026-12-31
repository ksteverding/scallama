package probe;

// Linux x86-64 and AArch64. socket-layout.c checks these against the system headers.
final class SocketAbi {
    private SocketAbi() {}

    static final int AF_INET = 2, SOCK_STREAM = 1, IPPROTO_TCP = 6;
    static final int SOL_SOCKET = 1, SO_TYPE = 3, SO_PROTOCOL = 38, SO_BUSY_POLL = 46;
    static final int SOCKLEN_SIZE = 4, ADDR_SIZE = 16, ADDR_ALIGN = 4;
    static final int FAMILY = 0, PORT = 2, ADDRESS = 4;
}
