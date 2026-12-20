"""The measurement wrappers: a suite is named, and a failed rebuild is not passed over."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent


class WrapperTest(unittest.TestCase):
    def test_a_suite_without_a_name_prints_usage_and_does_not_run(self):
        run = subprocess.run([HERE / "suite.sh"], capture_output=True, text=True, timeout=30)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("usage:", run.stderr)

    def test_shortfall_parses_and_names_the_switch_that_turns_drafting_off(self):
        run = subprocess.run(["bash", "-n", str(HERE / "shortfall.sh")], capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        script = (HERE / "shortfall.sh").read_text()
        self.assertIn("DRAFTING=off", script)
        self.assertIn("--assistant off", script)

    def test_rebuild_stops_when_the_launcher_fails_without_an_error_line(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tools" / "measure").mkdir(parents=True)
            (root / "tools" / "measure" / "common.sh").write_text((HERE / "common.sh").read_text())
            (root / "bin").mkdir()
            launcher = root / "bin" / "scallama"
            launcher.write_text("#!/bin/bash\nexit 1\n")
            launcher.chmod(0o755)
            env = dict(os.environ, SCALLAMA_SCRATCH=str(root / "scratch"))
            run = subprocess.run(
                ["bash", "-c", 'source "$1/tools/measure/common.sh"; rebuild', "_", str(root)],
                capture_output=True, text=True, timeout=30, env=env)
            self.assertNotEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("build failed", run.stderr)
            self.assertIn("target/build.log", run.stderr)

    def test_generation_stops_on_a_failed_run_and_puts_the_working_tree_back(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tools" / "measure" / "prompts").mkdir(parents=True)
            for name in ("common.sh", "generation.sh", "prompts/short.txt"):
                (root / "tools" / "measure" / name).write_text((HERE / name).read_text())
            (root / "bin").mkdir()
            # The launcher builds, and fails at the first `generate`; the card is cool.
            for path, body in ((root / "bin" / "scallama", '[ "$2" = version ] && exit 0\necho "no such model" >&2; exit 3\n'),
                               (root / "bin" / "nvidia-smi", "echo 40\n")):
                path.write_text("#!/bin/bash\n" + body)
                path.chmod(0o755)
            git = ["git", "-c", "user.name=t", "-c", "user.email=none"]
            subprocess.run(git + ["init", "-q"], cwd=root, check=True)
            subprocess.run(git + ["add", "-A"], cwd=root, check=True)
            subprocess.run(git + ["commit", "-q", "-m", "base"], cwd=root, check=True)
            (root / "edited.txt").write_text("work in progress\n")
            env = dict(os.environ, SCALLAMA_SCRATCH=str(root.parent / (root.name + "-scratch")), PATH=f"{root / 'bin'}:{os.environ['PATH']}")
            run = subprocess.run(["bash", str(root / "tools" / "measure" / "generation.sh"), "1", "some:model"],
                                 capture_output=True, text=True, timeout=60, env=env, cwd=root)
            self.assertNotEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("no such model", run.stderr)
            self.assertNotIn("tokens/s", run.stdout)
            self.assertEqual((root / "edited.txt").read_text(), "work in progress\n")
            self.assertEqual(subprocess.run(["git", "stash", "list"], cwd=root, capture_output=True, text=True).stdout, "")


if __name__ == "__main__":
    unittest.main()
