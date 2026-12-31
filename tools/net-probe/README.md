# Measure a small exchange between nodes

Copy this directory to each of two, three or four Linux nodes with JDK 25.
Run one command per node from the copy. No sbt, installation or engine build
is needed. Only rank zero writes the TSV to standard output. The table and
diagnostics go to standard error.

Choose a fresh random 32-byte token for each run, encoded as one line of
64 hexadecimal digits. For example, supply the output of `openssl rand -hex 32`
to each node through a secure channel. Keep the token out of the command line.
In these examples `token` is a file you supply and remove yourself.

```sh
java --enable-native-access=ALL-UNNAMED probe/Main.java 0 A:P B:P < token > pair.tsv
java --enable-native-access=ALL-UNNAMED probe/Main.java 1 A:P B:P < token
```

Replace each letter with the corresponding decimal IPv4 address or port.
To use two paths on four nodes, give every node the same ordered list.
Start this command with rank 0, 1, 2 or 3 on the corresponding node.
Redirect output only on rank zero.

```sh
java --enable-native-access=ALL-UNNAMED probe/Main.java 0 A:P,E:P B:P,F:P C:P,G:P D:P,H:P --hidden-bytes 12288 < token > four.tsv
```

Every pair must be reachable on each path, even for the ring measurement.
Two nodes can connect directly. Use a switch for three or four nodes.
A ring of four cables leaves opposite nodes without a direct link.
Put matching interfaces in the
same position and check routing, preferably with separate subnets. The probe
finds the device, MTU, speed and matching active RoCE v2 GID for each named
local address. A GID index is local to a device. Compare the mapped addresses
and interface names when diagnosing a mismatch.

On [DGX Spark](https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html)
each QSFP port has two Linux interfaces sharing a cable. Do not add their
reported link speeds. An MTU of 1500 is normal for the
[switched setup](https://build.nvidia.com/spark/connect-multiple-sparks/advance).
A warning about a slow 64 KiB transfer means the payload rate fell below a
fifth of the local link speed (the lower value with two paths). Check both
paths and CPU load. This threshold cannot identify the cause.

## What the numbers mean

The default run covers powers of two from 1 to 64 KiB. Add the byte count
of one hidden state with `--hidden-bytes` (a multiple of four within that
range). For example, 6144 elements at two bytes each occupy 12288 bytes.
Read the corresponding all-reduce row for one completed sum of that many
bytes. The probe uses 32-bit integers so it can check every word exactly.
Each rank contributes a different power of eight times a million, plus
the byte offset and one. This catches a missing or duplicated rank.
It measures communication and addition, without a model.

* `tcp-ring-1` sends one message per rank around the ring until it comes
  home, including forwarding copies. Throughput measures a separate stream
  to the next rank while receiving from the previous one.
* `tcp-all-to-all-1` sends to every other rank at once and echoes each
  message to its origin. Throughput counts one direction to all peers,
  or (nodes − 1) × bytes per rank per exchange.
* `tcp-all-reduce-1` exchanges every input with every other rank and adds
  them locally. Throughput counts the result bytes per rank.
* The suffix `-4` splits the same message across four TCP connections per
  pair, alternating between the supplied interfaces. One connection uses
  the first path. TCP uses TCP_NODELAY and busy polls nonblocking channels
  in user space. Each rank needs a free CPU core.

On Linux x86-64 and AArch64 the probe also asks for `SO_BUSY_POLL` on the
data sockets. The JDK has no public option for this. During setup the probe
matches its own TCP descriptors in `/proc/self/fd` by both IPv4 addresses
and ports. It keeps positive defaults and requests 50 microseconds on
sockets where the option is off. If any rank cannot confirm the setting,
all ranks restore their defaults. No system settings change. On a
nonblocking read Linux can try the receive queue without waiting for that
interval. Reading the setting back cannot tell whether the driver polled.
On loopback only, a rank pauses briefly after 64 polls without progress
so a peer can run on the same CPU. Use loopback to check correctness.
Measure network latency on separate machines.

The probe warms up for 200 rounds and times 2000 rounds per row. It takes
the longest local elapsed time for each repetition, then reports nearest-rank
percentiles in microseconds. No synchronized clocks are needed. Throughput
in decimal Gb/s uses a separate warmed batch of up to 1024 repetitions and
the slowest rank's elapsed time. The TSV header is tab separated.

```text
way	nodes	bytes	median_us	p95_us	p99_us	gbit_s
```

Use the same options everywhere. `--warmup` and `--reps` change the counts
for a short check. Short runs are sensitive to the time it takes to release
all ranks at the start of a batch. `--timeout` bounds the whole run in
seconds (default 900).
Each Java TCP connection proves knowledge of the token in both directions with
HMAC-SHA256 over fresh challenges, endpoints, ranks, options and stream.
Control records use AES-GCM. The TCP and RDMA payloads are synthetic and
travel in the clear. Use a trusted test network. The probe closes its
Java listeners after each setup and writes no result files itself.
Discard partial output if any rank fails.

## RDMA

If every named path has a matching GID, the probe tries libibverbs and
the CUDA runtime. Each rank calls `cudaHostAlloc` and registers that host
buffer with `ibv_reg_mr` on each device. NVIDIA's
[Spark porting guide](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/1.0.0/porting/cuda.html)
explains why the integrated GPU cannot use GPUDirect RDMA.

The `rdma-` rows use the same messages and checks as TCP. The suffix is the
number of paths. Each peer pair has one reliable connected queue pair per
path, with up to 16 outstanding SENDs and 16 posted receives. The probe
exchanges GIDs, queue pair numbers, packet sequence numbers and active MTUs
over the protected control connection. It uses the smaller active MTU,
polls both completion queues and checks the received lengths. The network
must support the selected MTU end to end.

A missing device, GID or library at first setup skips RDMA for everyone.
Once RDMA starts, a failure at any size ends the run. Keep the interfaces,
GID tables and addresses stable during a run. Native layouts target
little-endian 64-bit Linux. Verify the layouts on the target architecture
before relying on measurements.

## NCCL

Use the stock Linux NCCL 2.32.7 library built with the
[OpenSSL 3 backend](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/setup.html#configuring-tcp-encryption)
and CUDA Runtime 12 or 13. The probe checks that exact NCCL release because
it opens its own listeners. Missing support on one rank skips NCCL for
everyone. Loopback runs use TCP only.

* `nccl-all-reduce-ib` and `nccl-all-reduce-socket` time one sum of
  `bytes` on GPU 0. Throughput counts the result bytes on one rank.
* `nccl-all-gather-ib` and `nccl-all-gather-socket` take `bytes` per rank,
  in rank order. Each rank receives a result of nodes × bytes. Throughput
  counts (nodes − 1) × bytes from the other ranks.

Times include enqueueing and polling until the stream completes. The
throughput batch waits once at the end. The probe keeps separate input
and output buffers on the GPU and checks every output word after each
warm-up and timed phase. Upload and readback are outside the measurements.

The probe starts a child JVM for NCCL with its own library settings. The
child reopens the first named TCP endpoint for authenticated control.
The parent passes a fresh group key through a pipe. The child processes
exchange a separate key for NCCL over the encrypted control connections.
Each checks a local communicator before starting the group. NCCL uses
TLS 1.3 with the shared key on its TCP sockets, including bootstrap.
An error never triggers a retry without TLS.

Allow ephemeral TCP ports on the named addresses for NCCL. It selects
the exact interface names and IPv4 family. Linux routes outgoing NCCL
connections. Each participating interface must have just the requested
IPv4 address and no aliases. The child disables plugins, diagnostics and
the RAS service. It skips NCCL if a system `/etc/nccl.conf` could override
address selection. Leave the network configuration unchanged until exit.

After successful RDMA measurements the child uses NCCL's built-in IB
transport on the selected RoCE ports with GPUDirect RDMA disabled.
The RoCE payload bypasses TLS. A common GID index on the local ports
can differ between ranks. With different local indexes NCCL selects
automatically only when each port has a single IPv4 address. Otherwise,
or without RDMA, the group uses the built-in Socket transport. NCCL
chooses how many of the permitted paths to use.

## Checks

From the repository root run `python3 -I tools/net-probe/test.py -v`.
It compiles into a temporary directory, checks statistics, link discovery
and authenticated control messages, and runs separate processes on loopback.
The two-rank test uses the same source launcher as the examples.
The checks also cover socket layouts, per-socket polling and fallback
when a rank cannot identify its data sockets.
With `cc` and the rdma-core development headers installed, the tests also
compare Java constants with the C header and exercise the native calls
using a local recording library. It echoes sends on each queue pair and
checks one rank's buffers for one or three peers, with one or two paths.
The cases include delayed completions, early arrivals, failure to create
a queue pair, post and poll errors, short messages, wrong completion IDs
and opcodes, and resource release. They need neither a device nor a CUDA
installation.

The NCCL checks need the matching `/usr/include/nccl.h` or NVIDIA's
[2.32.7 header template](https://raw.githubusercontent.com/NVIDIA/nccl/v2.32.7-1/src/nccl.h.in)
at `target/fetched/nccl/nccl.h.in` in the checkout. They declare opaque
CUDA handles, compare NCCL layouts, then run four processes against a
recording library. These checks cannot establish TLS interoperability,
device behavior or network speed.

For a live test with Python 3.10 or newer run `python3 -I test-nodes.py`
in this directory on every node, with the same arguments and token
redirection as the Java command. Start the ranks together with the same
token. This test consumes the TSV. Use the Java commands above to save it.
Without a node list the test skips. Rank zero checks that each reported
transport produced results for every size. Other ranks check that their
standard output was empty and skip the native result checks.
On a real cluster confirm the expected native tests ran, compare selected
devices with `ibdev2netdev`, and check interface counters during the run.

## Sources

* [DGX Spark User Guide, ConnectX-7 Networking](https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html),
  December 2026, NVIDIA copyright and [notices](https://docs.nvidia.com/dgx/dgx-spark/notices.html).
* Linux v6.12 [network](https://github.com/torvalds/linux/blob/v6.12/Documentation/ABI/testing/sysfs-class-net)
  and [InfiniBand](https://github.com/torvalds/linux/blob/v6.12/Documentation/ABI/stable/sysfs-class-infiniband)
  sysfs interfaces, GPL-2.0 with Linux syscall note.
* Linux v6.12 [socket options](https://github.com/torvalds/linux/blob/v6.12/include/uapi/asm-generic/socket.h)
  (GPL-2.0 with Linux syscall note), [TCP](https://github.com/torvalds/linux/blob/v6.12/net/ipv4/tcp.c#L2692-L2695),
  [busy polling](https://github.com/torvalds/linux/blob/v6.12/include/net/busy_poll.h#L102-L131)
  and [busy_read](https://github.com/torvalds/linux/blob/v6.12/Documentation/admin-guide/sysctl/net.rst#L167-L179),
  GPL-2.0. [GNU libc 2.40 socket headers](https://github.com/bminor/glibc/blob/glibc-2.40/socket/sys/socket.h),
  LGPL-2.1 or later.
* OpenJDK 25 [source launcher](https://openjdk.org/jeps/458) and
  [network classes](https://github.com/openjdk/jdk/tree/jdk-25%2B36/src/java.base/share/classes/java/net),
  GPL-2.0 with Classpath exception for the source. Oracle's
  [Java SE 25 API](https://docs.oracle.com/en/java/javase/25/docs/api/java.base/java/nio/channels/SocketChannel.html)
  and [extended options](https://docs.oracle.com/en/java/javase/25/docs/api/jdk.net/jdk/net/ExtendedSocketOptions.html)
  describe nonblocking sockets and the available options, copyright Oracle.
* [rdma-core v56.1](https://github.com/linux-rdma/rdma-core/tree/v56.1/libibverbs)
  headers and manuals, GPLv2 or OpenIB.org BSD. Checked with
  [Debian 56.1-1](https://deb.debian.org/debian/pool/main/r/rdma-core/libibverbs-dev_56.1-1_amd64.deb).
* [NVIDIA Spark porting guide 1.0.0](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/1.0.0/porting/cuda.html)
  and [DOCA 3.6.1 on RoCE](https://networking-docs.nvidia.com/doca/archive/3-6-1/rdma-over-converged-ethernet),
  [CUDA Runtime API 13.0](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__MEMORY.html)
  and [Spark cluster setup](https://build.nvidia.com/spark/connect-multiple-sparks/advance) (September 2026),
  NVIDIA copyright.
* NVIDIA [NCCL v2.32.7-1](https://github.com/NVIDIA/nccl/tree/v2.32.7-1/src),
  [Apache 2.0 with listed exceptions](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/LICENSE.txt).
  See [bootstrap](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/bootstrap.cc),
  [interface selection](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/os/linux.cc),
  [GID selection](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/transport/net_ib/connect.cc),
  [TLS](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/misc/crypt.cc)
  and [configuration files](https://github.com/NVIDIA/nccl/blob/v2.32.7-1/src/misc/param.cc).
* NVIDIA NCCL 2.32.3 [settings](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)
  and [communicators](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html),
  CUDA Runtime 13.0 [types](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__TYPES.html)
  and [streams](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__STREAM.html),
  NVIDIA copyright.
