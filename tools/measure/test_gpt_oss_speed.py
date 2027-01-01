"""Exercise port discovery, process ownership and the card handoff without a listener."""
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from unittest.mock import patch

import gpt_oss_speed as speed


class SpeedTest(unittest.TestCase):
    def test_owned_server_and_idle_handoff(self):
        for busy in (False, True):
            with self.subTest(busy=busy), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "bin").mkdir()
                launcher = root / "bin/scallama"
                launcher.write_text("""#!/bin/bash
[[ " $* " == *" --port 0 "* && " $* " == *" --parallel 1 "* ]] || exit 2
echo "$$" > pid
echo 'serving fixture on cuda (context 8192) at http://127.0.0.1:32769/v1'
exec sleep 60
""")
                launcher.chmod(0o755)
                calls = []

                def idle():
                    if (root / "pid").exists():
                        self.assertFalse(Path("/proc", (root / "pid").read_text().strip()).exists())
                        if busy:
                            raise subprocess.CalledProcessError(1, "wait_card_idle")

                def request(engine, url, model, channel, tokens, context):
                    self.assertEqual(url, "http://127.0.0.1:" + ("32769" if engine == "scallama" else "11434"))
                    calls.append((engine, channel, tokens))
                    return tokens, 180

                out = io.StringIO()
                with (patch.object(speed, "ROOT", root), patch.object(speed, "wait_card_idle", side_effect=idle) as waits,
                      patch.object(speed, "partial_pool", return_value=False),
                      patch.object(speed, "request", side_effect=request), patch.object(speed, "post") as unload,
                      patch.dict(speed.os.environ, OLLAMA_PORT="11434"), patch("sys.argv", ["speed"]), redirect_stdout(out)):
                    if busy:
                        with self.assertRaises(subprocess.CalledProcessError):
                            speed.main()
                        unload.assert_not_called()
                    else:
                        speed.main()
                        unload.assert_called_once()
                    self.assertEqual(waits.call_count, 2)
                engines = ["scallama"] if busy else ["scallama", "ollama"]
                self.assertEqual(len(out.getvalue().splitlines()), 2 * len(engines))
                order = [("analysis", 64), ("final", 64), ("analysis", 256), ("final", 256),
                         ("final", 256), ("analysis", 256)]
                self.assertEqual(calls, [(engine, ch, n) for engine in engines for ch, n in order])

    def test_partial_pool_warms_both_engines_before_matched_samples(self):
        calls = []

        def server(model, context, log, timeout):
            log.write_text("experts: 1294 of 4608 on the card, striped seed\n")
            return nullcontext("http://localhost")

        def request(engine, url, model, channel, tokens, context):
            calls.append((engine, channel, tokens))
            return min(tokens, 250), len(calls)
        with (patch.object(speed, "server", side_effect=server),
              patch.object(speed, "wait_card_idle"), patch.object(speed, "partial_pool", return_value=True),
              patch.object(speed, "request", side_effect=request), patch.object(speed, "post"),
              patch("sys.argv", ["speed", "--tokens", "64"]), redirect_stdout(io.StringIO()) as out):
            speed.main()
        warm = [(ch, n) for ch in ("analysis", "final") for n in (300, 50)]
        timed = [("analysis", 64), ("final", 64)]
        self.assertIn("1294 of 4608 on the card, striped seed", out.getvalue())
        for engine in ("scallama", "ollama"):
            self.assertEqual([(ch, n) for e, ch, n in calls if e == engine], timed + warm + timed + timed[::-1])
            self.assertIn(f"{engine} gpt-oss:20b reasoning fresh: 64 tokens", out.getvalue())
            self.assertIn(f"{engine} gpt-oss:20b final before warm-up:", out.getvalue())
            self.assertIn(f"{engine} gpt-oss:20b final warmed (300 warm-up tokens/channel):", out.getvalue())
        self.assertIn("7.00 and 10.00 tokens/s", out.getvalue())

    def test_partial_pool_reads_the_allocation_before_the_first_request(self):
        for cached, total, partial in [(0, 100, True), (50, 100, True), (100, 100, False)]:
            data = {"expert_cache": {"cached_bytes": cached, "total_bytes": total}}
            with patch.object(speed, "urlopen", return_value=io.StringIO(json.dumps(data))) as get:
                self.assertEqual(speed.partial_pool("http://localhost/"), partial)
                get.assert_called_once_with("http://localhost/stats", timeout=30)

    def test_dead_server_never_receives_a_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bin").mkdir()
            launcher = root / "bin/scallama"
            launcher.write_text("#!/bin/sh\necho 'could not load weights'\nexit 1\n")
            launcher.chmod(0o755)
            with patch.object(speed, "ROOT", root), self.assertRaisesRegex(SystemExit, "could not load weights"):
                with speed.server("fixture", 8192, root / "log", 5):
                    self.fail("a URL was accepted without a ready server")

    def test_shutdown_profile_reaches_the_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bin").mkdir()
            launcher = root / "bin/scallama"
            launcher.write_text("""#!/bin/bash
exec 3> >(cat)
reader=$!
trap 'echo "kernel 12 calls" >&3; exec 3>&-; wait "$reader"; exit' TERM
echo 'serving fixture at http://127.0.0.1:32769/v1'
while true; do sleep 0.05; done
""")
            launcher.chmod(0o755)
            log = root / "log"
            with patch.object(speed, "ROOT", root), speed.server("fixture", 8192, log, 5):
                pass
            self.assertIn("kernel 12 calls", log.read_text())


if __name__ == "__main__":
    unittest.main()
