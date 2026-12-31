"""Run the probe's Java checks and independent ranks on Linux loopback with JDK 25."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import errno
from ipaddress import IPv4Address
import os
from pathlib import Path
import re
import runpy
import secrets
import socket
import shutil
import subprocess
import tempfile
import time
import unittest


HERE = Path(__file__).resolve().parent
JAVA = ["java", "--enable-native-access=ALL-UNNAMED"]
validate = runpy.run_path(str(HERE / "test-nodes.py"))["validate"]


def endpoints(nodes, addresses=1):
    # Hold the ports together until the whole list is ready, then let the ranks bind them.
    with ExitStack() as sockets:
        def reserve(index):
            host = str(IPv4Address(0x7f000001 + index))
            listener = sockets.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
            listener.bind((host, 0))
            return f"{host}:{listener.getsockname()[1]}"

        return [",".join(reserve(rank + link * nodes) for link in range(addresses))
                for rank in range(nodes)]


def busy_poll_available():
    if os.uname().machine not in ("x86_64", "aarch64") or not Path("/proc/self/fd").is_dir():
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            if not sock.getsockopt(socket.SOL_SOCKET, 46):
                sock.setsockopt(socket.SOL_SOCKET, 46, 50)
            return sock.getsockopt(socket.SOL_SOCKET, 46) > 0
        except OSError:
            return False


class ProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        target = HERE.parents[1] / "target"
        target.mkdir(exist_ok=True)
        classes = tempfile.TemporaryDirectory(prefix="net-probe-", dir=target)
        cls.addClassCleanup(classes.cleanup)
        sources = sorted((HERE / "probe").rglob("*.java"))
        scratch = f"-Djava.io.tmpdir={classes.name}"
        subprocess.run(["java", scratch, "-m", "jdk.compiler/com.sun.tools.javac.Main",
                        "-d", classes.name, *sources], cwd=HERE, check=True, timeout=60)
        cls.work = Path(classes.name)
        cls.compiled = [*JAVA, scratch, "-cp", classes.name]
        cls.source = [*JAVA, scratch]

    def cc(self, name, *args):
        if not shutil.which("cc"):
            self.skipTest("No C compiler")
        output = self.work / name
        subprocess.run(["cc", "-std=gnu11", "-Wall", "-Wextra", "-Werror", *args,
                        "-o", output], cwd=HERE, check=True, timeout=30)
        return output

    def verbs_headers(self):
        include = HERE.parents[1] / "target/fetched/verbs/include"
        for base in (Path("/usr/include"), include):
            if (base / "infiniband/verbs.h").exists():
                return f"-I{base}"
        self.skipTest("Missing rdma-core development headers")

    def compare_layouts(self, oracle, *args):
        def values(command):
            rows = subprocess.check_output(command, cwd=HERE, text=True, timeout=20)
            return sorted(rows.splitlines())

        self.maxDiff = None
        expected = values([oracle])
        self.assertEqual(values([*self.compiled, "probe.Layouts", *args]), expected)
        print(f"{oracle.name} matched {len(expected)} values", flush=True)

    def test_verbs_layout(self):
        self.compare_layouts(self.cc("verbs-layout", self.verbs_headers(), "verbs-layout.c"))

    def test_socket_layout(self):
        self.compare_layouts(self.cc("socket-layout", "socket-layout.c"), "socket")

    def test_verbs_calls(self):
        lib = self.cc("record-verbs.so", self.verbs_headers(), "-shared", "-fPIC", "record-verbs.c")
        subprocess.run([*self.compiled, "probe.VerbsTest", lib], cwd=HERE, check=True, timeout=30)

    def nccl_headers(self):
        include = self.work / "include"
        include.mkdir(exist_ok=True)
        template = HERE.parents[1] / "target/fetched/nccl/nccl.h.in"
        if template.exists():
            header = template.read_text()
            for key, value in (("Major", "2"), ("Minor", "32"), ("Patch", "7"),
                               ("Version", "23207"), ("Suffix", "")):
                header = header.replace("${nccl:" + key + "}", value)
        else:
            installed = Path("/usr/include/nccl.h")
            header = installed.read_text() if installed.exists() else ""
            if not re.search(r"^#define\s+NCCL_VERSION_CODE\s+23207\b", header, re.MULTILINE):
                self.skipTest("Missing NCCL 2.32.7 header")
        (include / "nccl.h").write_text(header)
        # Only the NCCL ABI is under test here. CUDA stream and event types are opaque.
        (include / "cuda_fp16.h").touch()
        (include / "cuda_runtime.h").write_text(
            "#include <stddef.h>\n#define CUDART_VERSION 0\n"
            "typedef struct CUstream_st *cudaStream_t;\n"
            "typedef struct CUevent_st *cudaEvent_t;\n")
        return f"-I{include}"

    def test_nccl_layout(self):
        self.compare_layouts(self.cc("nccl-layout", self.nccl_headers(), "nccl-layout.c"), "nccl")

    def test_nccl_calls(self):
        lib = self.cc("record-nccl.so", self.nccl_headers(), "-shared", "-fPIC", "record-nccl.c")
        subprocess.run([*self.compiled, "probe.NcclTest", lib], cwd=HERE, check=True, timeout=30)
        results = self.ranks(endpoints(4), [secrets.token_hex(32)] * 4, entry="probe.NcclTest",
                             timeout=30, extra=["--hidden-bytes", "12288", lib])
        for rank, result in enumerate(results):
            self.assertEqual(result.returncode, 0, result.stderr)
            if rank:
                self.assertEqual(result.stdout, "")
        validate(results[0].stdout, 4, hidden_bytes=[12288], nccl="socket", tcp=False)

    def test_nccl_source_launcher(self):
        results = self.ranks(endpoints(2), [secrets.token_hex(32)] * 2, entry="probe.NcclTest",
                             source=True, timeout=30, extra=["launch"])
        for result in results:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("NCCL skipped. Loopback", result.stderr)
            self.assertEqual(result.stdout, "")

    def test_nccl_mixed_tls(self):
        lib = self.cc("record-mixed.so", self.nccl_headers(), "-shared", "-fPIC", "record-nccl.c")
        results = self.ranks(endpoints(2), [secrets.token_hex(32)] * 2, entry="probe.NcclTest",
                             timeout=10, extra=["mixed", lib])
        for result in results:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("TLS", result.stderr)
            self.assertEqual(result.stdout, "")

    def test_nccl_parent_exit(self):
        peers = endpoints(2)
        host, port = peers[0].split(":")
        args = [*self.compiled, "probe.NcclTest", "0", *peers, "--timeout", "7", "wait"]
        with subprocess.Popen(args, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as parent:
            try:
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    with socket.socket() as check:
                        try:
                            check.bind((host, int(port)))
                        except OSError as failure:
                            self.assertEqual(failure.errno, errno.EADDRINUSE)
                            break
                    time.sleep(0.02)
                else:
                    self.fail("NCCL child never bound the control listener")
                parent.terminate()
                parent.wait(timeout=3)
                # Both processes inherited these pipes. EOF requires both to exit.
                parent.communicate(timeout=2)
                with socket.socket() as check:
                    check.bind((host, int(port)))
            finally:
                if parent.poll() is None:
                    parent.kill()
                parent.communicate(timeout=10)

    def test_java_checks(self):
        subprocess.run([*self.compiled, "probe.Checks"], cwd=HERE, check=True, timeout=30)

    def ranks(self, peers, tokens, *, source=False, timeout=3, reps=None, warmup=3,
              entry="probe.Main", extra=()):
        main = [*self.source, entry.replace(".", "/") + ".java"] if source else [*self.compiled, entry]

        def launch(rank):
            args = [*main, str(rank), *peers, "--reps", str(reps[rank] if reps else 12),
                    "--warmup", str(warmup), "--timeout", str(timeout), *extra]
            # Each worker drains both pipes and kills and reaps its own child on timeout.
            return subprocess.run(args, cwd=HERE, input=tokens[rank] + "\n", text=True,
                                  capture_output=True, timeout=timeout + (15 if source else 5))

        with ThreadPoolExecutor(max_workers=len(tokens)) as workers:
            results = list(workers.map(launch, range(len(tokens))))
        for result in results:
            self.assertFalse(any(key in result.stdout + result.stderr for key in tokens),
                             "a rank printed a token")
        return results

    def check_exchange(self, nodes, *, addresses=1, source=False, hidden=()):
        peers = endpoints(nodes, addresses)
        extra = [arg for size in hidden for arg in ("--hidden-bytes", str(size))]
        results = self.ranks(peers, [secrets.token_hex(32)] * nodes, source=source, timeout=20, extra=extra)
        for rank, result in enumerate(results):
            self.assertEqual(result.returncode, 0, f"rank {rank}: {result.stderr}")
            self.assertIn("user-space polling", result.stderr)
            if busy_poll_available():
                self.assertIn(f"SO_BUSY_POLL enabled on {4 * (nodes - 1)} data sockets", result.stderr)
            else:
                self.assertIn("SO_BUSY_POLL", result.stderr)
            if rank:
                self.assertEqual(result.stdout, "")
        leader = results[0]
        for name in ("P95", "P99", "RDMA", "NCCL"):
            self.assertIn(name, leader.stderr.upper())
        validate(leader.stdout, nodes, hidden_bytes=hidden)

    def test_one_rank_unavailable(self):
        results = self.ranks(endpoints(3), [secrets.token_hex(32)] * 3, entry="probe.SetupTest", timeout=10)
        for result in results:
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_two_ranks_from_sources(self):
        self.check_exchange(2, source=True)

    def test_three_ranks_two_addresses(self):
        self.check_exchange(3, addresses=2, hidden=[1028, 12288])

    def test_four_ranks(self):
        self.check_exchange(4)

    def check_rejected(self, results, reason):
        for result in results:
            self.assertGreater(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertTrue(result.stderr.strip())
        self.assertRegex("\n".join(result.stderr for result in results), "(?i)" + reason)

    def test_wrong_token(self):
        results = self.ranks(endpoints(2), [secrets.token_hex(32) for _ in range(2)])
        self.check_rejected(results, "authentication failed")

    def test_mismatched_configuration(self):
        results = self.ranks(endpoints(2), [secrets.token_hex(32)] * 2, reps=[12, 13])
        self.check_rejected(results, "authentication failed")

    def test_absent_peer(self):
        results = self.ranks(endpoints(2), [secrets.token_hex(32)], timeout=2)
        self.check_rejected(results, "timed out|timeout|deadline|time limit")

    def test_timeout_with_stalled_stderr(self):
        # A runner can stop draining the diagnostics while a rank is waiting.
        read, write = os.pipe()
        try:
            os.set_blocking(write, False)
            with self.assertRaises(BlockingIOError):
                while True:
                    os.write(write, bytes(4096))
            os.set_blocking(write, True)
            result = subprocess.run([*self.compiled, "probe.Main", "0", *endpoints(2),
                                     "--timeout", "1"], cwd=HERE, stderr=write,
                                    input=secrets.token_hex(32).encode(), timeout=4)
            self.assertEqual(result.returncode, 2)
        finally:
            os.close(write)
            os.close(read)

    def test_wildcard_peer(self):
        peers = endpoints(2)
        peers[1] = f"{IPv4Address(0)}:{peers[1].split(':')[1]}"
        results = self.ranks(peers, [secrets.token_hex(32)])
        self.check_rejected(results, "unicast IPv4")


if __name__ == "__main__":
    unittest.main()
