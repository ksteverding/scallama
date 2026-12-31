#include <netinet/in.h>
#include <stddef.h>
#include <stdio.h>
#include <sys/socket.h>

#define CONSTANT(name) printf(#name "=%d\n", (name))
#define VALUE(name, expr) printf(#name "=%zu\n", (expr))

int main(void) {
    CONSTANT(AF_INET);
    CONSTANT(SOCK_STREAM);
    CONSTANT(IPPROTO_TCP);
    CONSTANT(SOL_SOCKET);
    CONSTANT(SO_TYPE);
    CONSTANT(SO_PROTOCOL);
    CONSTANT(SO_BUSY_POLL);

    VALUE(SOCKLEN_SIZE, sizeof(socklen_t));
    VALUE(ADDR_SIZE, sizeof(struct sockaddr_in));
    VALUE(ADDR_ALIGN, _Alignof(struct sockaddr_in));
    VALUE(FAMILY, offsetof(struct sockaddr_in, sin_family));
    VALUE(PORT, offsetof(struct sockaddr_in, sin_port));
    VALUE(ADDRESS, offsetof(struct sockaddr_in, sin_addr));
    return 0;
}
