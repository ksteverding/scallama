"""Optional end-to-end checks. Run on each node with the probe's rank arguments."""
from itertools import takewhile
import math
from pathlib import Path
import subprocess
import sys
import unittest


COLUMNS = "way\tnodes\tbytes\tmedian_us\tp95_us\tp99_us\tgbit_s"


def validate(output, nodes, *, hidden_bytes=(), rdma_paths=0, nccl="", tcp=True):
    """Require each requested result exactly once on rank zero."""
    sizes = {1024 << power for power in range(7)}.union(hidden_bytes)
    ways = [("tcp", 1), ("tcp", 4)] if tcp else []
    if rdma_paths:
        ways.append(("rdma", rdma_paths))
    expected = {(f"{name}-{operation}-{count}", str(nodes), str(size))
                for name, count in ways for operation in ("ring", "all-to-all", "all-reduce")
                for size in sizes}
    if nccl:
        expected.update((f"nccl-all-{operation}-{nccl}", str(nodes), str(size))
                        for operation in ("reduce", "gather") for size in sizes)
    lines = iter(output.splitlines())
    if next(lines, "") != COLUMNS:
        raise AssertionError(f"Expected TSV header {COLUMNS!r}")
    for line in lines:
        row = line.split("\t")
        if len(row) != 7:
            raise AssertionError(f"Expected seven fields in {line!r}")
        key = tuple(row[:3])
        if key not in expected:
            raise AssertionError(f"Unexpected or duplicate result {key}")
        expected.remove(key)
        median, p95, p99, rate = map(float, row[3:])
        if not (0 < median <= p95 <= p99 < math.inf and 0 < rate < math.inf):
            raise AssertionError(f"Invalid measurements in {line!r}")
    if expected:
        raise AssertionError(f"Missing results {sorted(expected)}")


class NodeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if len(sys.argv) == 1:
            raise unittest.SkipTest("Supply rank and endpoints on two to four nodes")
        result = subprocess.run(["java", "--enable-native-access=ALL-UNNAMED", "probe/Main.java",
                                 *sys.argv[1:]], cwd=Path(__file__).resolve().parent,
                                stdout=subprocess.PIPE, text=True, check=True)
        cls.rank = int(sys.argv[1])
        peers = list(takewhile(lambda arg: not arg.startswith("--"), sys.argv[2:]))
        cls.nodes = len(peers)
        cls.paths = len(peers[0].split(","))
        options = sys.argv[2 + cls.nodes:]
        cls.hidden = [int(value) for key, value in zip(options[::2], options[1::2], strict=True)
                      if key == "--hidden-bytes"]
        cls.output = result.stdout
        cls.rdma = any(line.startswith("rdma-") for line in cls.output.splitlines())
        cls.nccl = any(line.startswith("nccl-") for line in cls.output.splitlines())

    def test_tcp(self):
        if self.rank:
            self.assertEqual(self.output, "")
        else:
            tcp = "".join(line for line in self.output.splitlines(keepends=True)
                          if not line.startswith(("rdma-", "nccl-")))
            validate(tcp, self.nodes, hidden_bytes=self.hidden)

    def test_rdma(self):
        if self.rank:
            self.skipTest("Only rank zero checks the combined TSV")
        if not self.rdma:
            self.skipTest("No common RDMA path, see each rank's diagnostics")
        self.check_all()

    def test_nccl(self):
        if self.rank:
            self.skipTest("Only rank zero checks the combined TSV")
        if not self.nccl:
            self.skipTest("NCCL unavailable, see each rank's diagnostics")
        self.check_all()

    def check_all(self):
        network = "ib" if self.rdma and any(line.startswith("nccl-all-reduce-ib\t")
                                           for line in self.output.splitlines()) else "socket"
        validate(self.output, self.nodes, hidden_bytes=self.hidden, rdma_paths=self.paths if self.rdma else 0,
                 nccl=network if self.nccl else "")


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
