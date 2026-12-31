"""The launcher's choice of the JVM's vector module, with a stand-in for java.

Run with python3 -B -m unittest discover -s tools/measure -p test_launcher.py.
"""
import os
from pathlib import Path
import pty
import select
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
LAUNCHER = HERE.parents[1] / "bin" / "scallama"
MODULE = "--add-modules=jdk.incubator.vector"
RESTART = 75

# What the engine does: say what it was given, then what MODE makes it do. The record is the
# file the launcher named, as scallama.VectorModule writes it.
FAKE_JAVA = """#!/bin/bash
mkdir -p "$CASE"
printf '%s\\n' "$*" >> "$CASE/java.log"
printf 'launcher=%s record=%s\\n' "${SCALLAMA_LAUNCHER:-}" "${SCALLAMA_VECTOR_RECORD:-}" >> "$CASE/env.log"
count=$(cat "$CASE/count" 2>/dev/null || echo 0)
count=$((count + 1))
echo "$count" > "$CASE/count"
module=false
creating=false
cache=""
config=""
for word in "$@"; do
  case "$word" in
    --add-modules=jdk.incubator.vector) module=true ;;
    -XX:AOTMode=create) creating=true ;;
    -XX:AOTCache=*) cache="${word#-XX:AOTCache=}" ;;
    -XX:AOTConfiguration=*) config="${word#-XX:AOTConfiguration=}" ;;
  esac
done
if [[ -n "$config" ]]; then echo recorded > "$config"; fi
case "${MODE:-ordinary}" in
  ordinary) exit 0 ;;
  pid) echo $$; exit 0 ;;
  partial)
    printf 'progress' >&2
    read -r line
    echo "$line"
    exit 0 ;;
  retry-pid)
    if ! $module; then exit 75; fi
    echo $$
    exit 0 ;;
  restart)
    if ! $module; then
      if [[ -n "${SCALLAMA_VECTOR_RECORD:-}" ]]; then
        mkdir -p "$(dirname "$SCALLAMA_VECTOR_RECORD")"
        echo "tiny computed on the processor" > "$SCALLAMA_VECTOR_RECORD"
      fi
      exit 75
    fi
    exit 0 ;;
  restart-fails)
    if ! $module; then exit 75; fi
    exit 7 ;;
  heap-restart)
    if [[ " $* " != *" -Dscallama.heap.restarted=true "* ]]; then
      if [[ -n "${SCALLAMA_VECTOR_RECORD:-}" ]]; then
        mkdir -p "$(dirname "$SCALLAMA_VECTOR_RECORD")"
        printf '14g' > "$SCALLAMA_VECTOR_RECORD.heap"
      fi
      exit 75
    fi
    exit 0 ;;
  always-restart) exit 75 ;;
  aot)
    if $creating; then
      sleep "${CREATE_DELAY:-0}"
      echo kept > "$cache"
    fi
    exit 0 ;;
  restart-stdin)
    if ! $module; then exit 75; fi
    read -r line
    printf '%s' "$line" > "$CASE/input"
    exit 0 ;;
  fast-75)
    if ! $module; then exit 75; fi
    exit 0 ;;
  interrupt)
    echo $$ > "$CASE/java.pid"
    trap 'echo int >> "$CASE/signal"; exit 130' INT
    trap 'echo term >> "$CASE/signal"; exit 143' TERM
    echo ready > "$CASE/ready"
    sleep 30 &
    wait $! ;;
  patient)
    echo $$ > "$CASE/java.pid"
    trap 'echo term >> "$CASE/signal"' TERM
    sleep 0.5
    exit 0 ;;
  sleep)
    echo $$ > "$CASE/java.pid"
    trap 'echo term >> "$CASE/signal"; sleep 0.3; exit 143' TERM
    sleep 30 &
    wait $! ;;
esac
exit 0
"""


def real_jdk():
    if home := os.environ.get("JAVA_HOME"):
        return Path(home)
    return Path(shutil.which("java")).resolve().parents[1]


class LauncherTest(unittest.TestCase):
    modules = ""

    def prepare(self, root):
        jdk = root / "jdk"
        (jdk / "bin").mkdir(parents=True, exist_ok=True)
        java = jdk / "bin" / "java"
        java.write_text(FAKE_JAVA)
        java.chmod(0o755)
        (jdk / "release").write_text(f'JAVA_VERSION="25.0.1"\nMODULES="{self.modules}"\n')
        (root / "bin").mkdir(exist_ok=True)
        launcher = root / "bin" / "scallama"
        launcher.write_text(LAUNCHER.read_text())
        launcher.chmod(0o755)
        (root / "lib").mkdir(exist_ok=True)
        jar = root / "lib" / "scallama.jar"
        if not jar.exists():
            jar.write_text("")
        nvidia = jdk / "bin" / "nvidia-smi"
        nvidia.write_text('#!/bin/sh\necho called >> "$CASE/smi.log"\n')
        nvidia.chmod(0o755)
        return launcher, jdk

    def environment(self, root, jdk, mode, extra):
        env = dict(os.environ, CASE=str(root), MODE=mode, JAVA_HOME=str(jdk),
                   SCALLAMA_CACHE_DIR=str(root / "cache"))
        for name in ("SCALLAMA_HEAP", "SCALLAMA_VECTOR", "SCALLAMA_AOT", "SCALLAMA_BACKEND", "SCALLAMA_LAUNCHER", "SCALLAMA_VECTOR_RECORD"):
            env.pop(name, None)
        env["PATH"] = str(root / "jdk/bin") + os.pathsep + env["PATH"]
        env.update(extra or {})
        return env

    def clear(self, root):
        for name in ("java.log", "env.log", "count", "signal", "java.pid", "input", "ready"):
            (root / name).unlink(missing_ok=True)

    def start(self, root, *args, mode="ordinary", extra=None, cwd=None, input=None):
        launcher, jdk = self.prepare(root)
        return subprocess.run([str(launcher), *args], capture_output=True, text=True, timeout=30,
                              env=self.environment(root, jdk, mode, extra), cwd=cwd, input=input)

    def start_async(self, root, *args, mode="ordinary", extra=None, cwd=None):
        launcher, jdk = self.prepare(root)
        return subprocess.Popen([str(launcher), *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                text=True, env=self.environment(root, jdk, mode, extra), cwd=cwd, start_new_session=True)

    def log(self, root):
        return (root / "java.log").read_text().splitlines()

    def record(self, root):
        return list((root / "cache" / "vector").glob("*.need"))

    def test_a_resident_run_gets_no_module_and_no_record(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.start(root, "run", "tiny", "hello")
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(len(self.log(root)), 1, self.log(root))
            self.assertNotIn(MODULE, self.log(root)[0])
            self.assertIn("launcher=1", (root / "env.log").read_text())
            self.assertEqual(self.record(root), [])

    def test_the_engine_starts_again_once_and_the_record_is_honoured_next_time(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.start(root, "run", "tiny", "hello", mode="restart")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            lines = self.log(root)
            self.assertEqual(len(lines), 2, lines)
            self.assertNotIn(MODULE, lines[0])
            self.assertIn(MODULE, lines[1])
            self.assertEqual(len(self.record(root)), 1)
            # The next start takes the module from the record before the engine reads anything.
            self.clear(root)
            run = self.start(root, "run", "tiny", "hello")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            lines = self.log(root)
            self.assertEqual(len(lines), 1, lines)
            self.assertIn(MODULE, lines[0])

    def test_the_second_status_is_passed_through_and_no_more_than_twice(self):
        for mode, status in (("restart-fails", 7), ("always-restart", RESTART)):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                root = Path(tmp)
                run = self.start(root, "run", "tiny", "hello", mode=mode)
                self.assertEqual(run.returncode, status, run.stdout + run.stderr)
                self.assertEqual(len(self.log(root)), 2, self.log(root))

    def test_a_heap_request_restarts_once_with_the_larger_heap(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.start(root, "serve", "--model", "tiny", mode="heap-restart")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            lines = self.log(root)
            self.assertEqual(len(lines), 2, lines)
            self.assertIn("-Xmx6g", lines[0])
            self.assertNotIn(MODULE, lines[0])
            self.assertIn("-Xmx14g", lines[1])
            self.assertIn("-Dscallama.heap.restarted=true", lines[1])
            self.assertNotIn("restarted", lines[0])
            self.assertIn(MODULE, lines[1])
            self.assertEqual(list((root / "cache/vector").glob("*.heap")), [])
            self.clear(root)
            run = self.start(root, "serve", "--model", "tiny")
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(len(self.log(root)), 1, self.log(root))
            self.assertIn("-Xmx6g", self.log(root)[0])

    def test_a_heap_request_restarts_once_without_a_cache_dir(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.start(root, "serve", "--model", "tiny", mode="heap-restart", extra={"SCALLAMA_CACHE_DIR": ""})
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            lines = self.log(root)
            self.assertEqual(len(lines), 2, lines)
            self.assertIn("-Xmx6g", lines[0])
            self.assertIn("-Xmx14g", lines[1])
            self.assertIn(MODULE, lines[1])

    def test_a_fresh_record_restarts_once_with_the_larger_heap(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = self.start(root, "serve", "--model", "tiny", mode="restart")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertEqual(len(self.record(root)), 1)
            self.clear(root)
            run = self.start(root, "serve", "--model", "tiny", mode="heap-restart")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            lines = self.log(root)
            self.assertEqual(len(lines), 2, lines)
            self.assertIn(MODULE, lines[0])
            self.assertIn("-Xmx6g", lines[0])
            self.assertNotIn("restarted", lines[0])
            self.assertIn(MODULE, lines[1])
            self.assertIn("-Xmx14g", lines[1])
            self.assertIn("-Dscallama.heap.restarted=true", lines[1])
            self.assertEqual(list((root / "cache/vector").glob("*.heap")), [])
            env = (root / "env.log").read_text().splitlines()
            self.assertEqual(len(env), 2, env)
            self.assertIn("launcher=serve ", env[0])
            self.assertIn("record=", env[0])
            self.assertEqual(len(self.record(root)), 1)

    def test_a_plain_start_with_a_fresh_record_has_the_module_and_one_jvm(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = self.start(root, "serve", "--model", "tiny", mode="restart")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.clear(root)
            run = self.start(root, "serve", "--model", "tiny")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            lines = self.log(root)
            self.assertEqual(len(lines), 1, lines)
            self.assertIn(MODULE, lines[0])
            self.assertIn("-Xmx6g", lines[0])
            self.assertNotIn("-XX:AOT", lines[0])

    def test_a_fresh_record_path_keeps_the_exit_status_and_forwards_signals(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = self.start(root, "serve", "--model", "tiny", mode="restart")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.clear(root)
            run = self.start(root, "serve", "--model", "tiny", mode="restart-fails")
            self.assertEqual(run.returncode, 7, run.stdout + run.stderr)
            self.assertEqual(len(self.log(root)), 1, self.log(root))
            self.assertIn(MODULE, self.log(root)[0])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = self.start(root, "serve", "--model", "tiny", mode="restart")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.clear(root)
            process = self.start_async(root, "serve", "--model", "tiny", mode="sleep")
            try:
                deadline = time.time() + 10
                while time.time() < deadline and not (root / "java.pid").exists():
                    time.sleep(0.05)
                self.assertTrue((root / "java.pid").exists(), "the stand-in java did not start")
                os.kill(process.pid, signal.SIGTERM)
                status = process.wait(timeout=10)
            finally:
                if process.poll() is None:
                    process.kill()
            self.assertEqual(status, 143)
            self.assertEqual((root / "signal").read_text().splitlines()[0], "term")

    def test_a_user_heap_is_kept_across_a_vector_restart(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.start(root, "run", "tiny", "hello", mode="restart", extra={"SCALLAMA_HEAP": "3g"})
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            lines = self.log(root)
            self.assertEqual(len(lines), 2, lines)
            self.assertIn("-Xmx3g", lines[0])
            self.assertIn("-Xmx3g", lines[1])
            self.assertNotIn("heap.restarted", lines[1])
            self.assertIn(MODULE, lines[1])

    def test_the_override_forbids_or_asks_for_the_module(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.start(root, "run", "tiny", "hello", mode="always-restart",
                             extra={"SCALLAMA_VECTOR": "0"})
            self.assertEqual(run.returncode, RESTART, run.stdout + run.stderr)
            self.assertEqual(len(self.log(root)), 1, self.log(root))
            self.assertNotIn(MODULE, self.log(root)[0])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.start(root, "run", "tiny", "hello", extra={"SCALLAMA_VECTOR": "1"})
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual(len(self.log(root)), 1, self.log(root))
            self.assertIn(MODULE, self.log(root)[0])

    def test_an_auto_server_can_ask_for_vectors_after_device_selection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.start(root, "serve", "--model", "tiny", "--backend", "auto")
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("launcher=serve ", (root / "env.log").read_text())

    def test_cpu_loads_can_use_vectors_when_the_runtime_has_the_module(self):
        self.modules = "java.base jdk.incubator.vector java.net.http"
        for extra, args, vector in (
            ({}, ("serve", "--backend=cpu"), True),
            ({"SCALLAMA_BACKEND": "cpu", "SCALLAMA_CACHE_DIR": ""}, ("serve",), True),
            ({"SCALLAMA_BACKEND": "cpu"}, ("serve", "--backend", "cuda"), False),
            ({"SCALLAMA_VECTOR": "0"}, ("serve", "--backend", "cpu"), False),
            ({}, ("serve", "--backend", "auto"), False),
            ({}, ("embed", "--backend", "cpu"), False),
            ({}, ("chat", "--backend", "cpu"), True),
            ({}, ("bench", "--backend", "cpu"), True),
            ({}, ("generate", "--backend", "cpu", "--prompt=hello"), False),
        ):
            with self.subTest(args=args, extra=extra), TemporaryDirectory() as tmp:
                root = Path(tmp)
                run = self.start(root, *args, "--model", "tiny", extra=extra)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertEqual(len(self.log(root)), 1, self.log(root))
                self.assertEqual(MODULE in self.log(root)[0], vector)
                self.assertFalse(self.record(root))

    def test_explicit_bench_cache_keeps_the_cpu_scalar_path(self):
        self.modules = "java.base jdk.incubator.vector"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = ("bench", "--backend", "cpu", "--model", "tiny")
            for phase, flag in (("warm", "-XX:AOTMode=record"), ("use", "-XX:AOTMode=on")):
                self.clear(root)
                run = self.start(root, *args, mode="aot", extra={"SCALLAMA_AOT": phase})
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn(flag, self.log(root)[0])
                self.assertNotIn(MODULE, self.log(root)[0])
                self.assertIn("without the vector module", run.stderr)
                forced = self.start(root, *args, extra={"SCALLAMA_VECTOR": "1", "SCALLAMA_AOT": phase})
                self.assertNotEqual(forced.returncode, 0)
                self.assertIn("not comparable", forced.stderr)

    def test_plain_cpu_loads_keep_working_on_a_runtime_without_vectors(self):
        for extra, args in ((None, ("generate", "--model", "tiny", "--prompt", "hello", "--backend", "cpu")),
                            ({"SCALLAMA_BACKEND": "cpu"}, ("generate", "--model=tiny", "--prompt=hello"))):
            with self.subTest(extra=extra), TemporaryDirectory() as tmp:
                root = Path(tmp)
                run = self.start(root, *args, extra=extra)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertEqual(len(self.log(root)), 1, self.log(root))
                self.assertNotIn(MODULE, self.log(root)[0])

    def test_the_module_means_no_ahead_of_time_cache(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # `bench` records even a short run, and a cache made from it is read by the next chat.
            run = self.start(root, "bench", "--model", "tiny", mode="aot")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("-XX:AOTMode=record", self.log(root)[0])
            # The cache the first run recorded is made once the command has ended.
            deadline = time.time() + 10
            while time.time() < deadline and not list((root / "cache" / "jvm").glob("*.aot")):
                time.sleep(0.05)
            self.assertEqual(len(list((root / "cache" / "jvm").glob("*.aot"))), 1)
            self.clear(root)
            run = self.start(root, "chat", "--model", "tiny", mode="aot")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("-XX:AOTCache=", self.log(root)[0])
            self.assertNotIn("-XX:AOTMode=record", self.log(root)[0])
            self.clear(root)
            run = self.start(root, "chat", "--model", "tiny", mode="aot", extra={"SCALLAMA_VECTOR": "1"})
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn(MODULE, self.log(root)[0])
            self.assertNotIn("-XX:AOTCache=", self.log(root)[0])
            self.assertNotIn("-XX:AOTMode=record", self.log(root)[0])

    def test_timed_bench_reads_the_cache_completed_by_its_warmup(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = ("bench", "--model", "tiny")
            warm = self.start(root, *args, mode="aot", extra={"SCALLAMA_AOT": "warm", "CREATE_DELAY": "0.3"})
            self.assertEqual(warm.returncode, 0, warm.stderr)
            caches = list((root / "cache/jvm").glob("*.aot"))
            self.assertEqual(len(caches), 1)
            self.assertFalse(list((root / "cache/jvm").glob("*.recording")))
            self.clear(root)
            timed = self.start(root, *args, mode="aot", extra={"SCALLAMA_AOT": "use"})
            self.assertEqual(timed.returncode, 0, timed.stderr)
            self.assertEqual(len(self.log(root)), 1)
            self.assertIn(f"-XX:AOTCache={caches[0]}", self.log(root)[0])
            caches[0].unlink()
            missing = self.start(root, *args, mode="aot", extra={"SCALLAMA_AOT": "use"})
            self.assertNotEqual(missing.returncode, 0)

    def test_vector_bench_cannot_claim_a_warmed_measurement(self):
        for hint in (False, True):
            with self.subTest(hint=hint), TemporaryDirectory() as tmp:
                root = Path(tmp)
                args = ("bench", "--model", "tiny")
                extra = {} if hint else {"SCALLAMA_VECTOR": "1"}
                if hint:
                    self.assertEqual(self.start(root, *args, mode="restart").returncode, 0)
                    self.assertTrue(self.record(root))
                for phase in ("warm", "use"):
                    run = self.start(root, *args, extra=dict(extra, SCALLAMA_AOT=phase))
                    self.assertNotEqual(run.returncode, 0)
                    self.assertIn("not comparable", run.stderr)

    def test_missing_signal_options_exec_with_vectors_before_recording(self):
        for helper, option in (("env", "--default-signal"), ("setpriv", "--pdeathsig")):
            with self.subTest(helper=helper), TemporaryDirectory() as tmp:
                root = Path(tmp)
                launcher, jdk = self.prepare(root)
                stub = jdk / "bin" / helper
                stub.write_text(f'#!/bin/sh\ncase "$1" in {option}*) exit 1;; esac\nexec "$@"\n')
                stub.chmod(0o755)
                with subprocess.Popen([launcher, "serve", "--model=tiny"], stdout=subprocess.PIPE,
                                      text=True, env=self.environment(root, jdk, "pid", {})) as process:
                    output, _ = process.communicate(timeout=10)
                    self.assertEqual(process.returncode, 0)
                    self.assertEqual(int(output), process.pid)
                line, = self.log(root)
                self.assertIn(MODULE, line)
                self.assertNotIn("-XX:AOT", line)
                self.assertFalse(list((root / "cache/jvm").glob("*.recording")))

    def test_a_cache_that_cannot_be_written_does_not_stop_java(self):
        # A read-only cache directory must cost only the cache. Here `jvm/` cannot be made at
        # all, so the ahead-of-time setup has to stand aside and let the run ask for the module.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cache").mkdir()
            (root / "cache" / "jvm").write_text("not a directory")
            run = self.start(root, "chat", "--model", "tiny", mode="restart")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            lines = self.log(root)
            self.assertEqual(len(lines), 2, lines)
            self.assertNotIn("-XX:AOTMode=record", lines[0])
            self.assertIn(MODULE, lines[1])

    def test_a_server_that_asks_for_the_module_leaves_no_recording(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.start(root, "serve", "--model", "tiny", mode="restart")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            lines = self.log(root)
            self.assertEqual(len(lines), 2, lines)
            self.assertIn("-XX:AOTMode=record", lines[0])
            self.assertNotIn(MODULE, lines[0])
            self.assertNotIn("-XX:AOTMode=record", lines[1])
            self.assertIn(MODULE, lines[1])
            self.assertEqual(list((root / "cache" / "jvm").glob("*")), [])

    def test_a_signal_reaches_the_child(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            process = self.start_async(root, "run", "tiny", "hello", mode="sleep")
            try:
                deadline = time.time() + 10
                while time.time() < deadline and not (root / "java.pid").exists():
                    time.sleep(0.05)
                self.assertTrue((root / "java.pid").exists(), "the stand-in java did not start")
                os.kill(process.pid, signal.SIGTERM)
                status = process.wait(timeout=10)
            finally:
                if process.poll() is None:
                    process.kill()
            self.assertEqual(status, 143)
            self.assertEqual((root / "signal").read_text().splitlines()[0], "term")

    def test_a_terminal_and_a_pipe_keep_their_input_across_the_retry(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            master, slave = pty.openpty()
            launcher, jdk = self.prepare(root)
            env = self.environment(root, jdk, "restart-stdin", None)
            process = subprocess.Popen([str(launcher), "chat", "--model", "tiny"], stdin=slave, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, env=env)
            os.close(slave)
            try:
                os.write(master, b"hello\n")
                deadline = time.time() + 10
                while time.time() < deadline and not (root / "input").exists():
                    time.sleep(0.05)
                self.assertTrue((root / "input").exists(), "the child did not read the terminal")
                self.assertEqual((root / "input").read_text(), "hello")
                self.assertEqual(process.wait(timeout=10), 0)
            finally:
                if process.poll() is None:
                    process.kill()
                os.close(master)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.start(root, "run", "tiny", "hello", mode="restart-stdin", input="piped\n")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual((root / "input").read_text(), "piped")

    def test_a_fast_restart_status_is_still_reaped_and_restarted(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.start(root, "run", "tiny", "hello", mode="fast-75")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            lines = self.log(root)
            self.assertEqual(len(lines), 2, lines)
            self.assertNotIn(MODULE, lines[0])
            self.assertIn(MODULE, lines[1])

    def test_a_second_signal_is_forwarded_while_the_child_exits(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            process = self.start_async(root, "run", "tiny", "hello", mode="sleep")
            try:
                deadline = time.time() + 10
                while time.time() < deadline and not (root / "java.pid").exists():
                    time.sleep(0.05)
                self.assertTrue((root / "java.pid").exists(), "the stand-in java did not start")
                os.kill(process.pid, signal.SIGTERM)
                time.sleep(0.1)
                os.kill(process.pid, signal.SIGTERM)
                status = process.wait(timeout=10)
            finally:
                if process.poll() is None:
                    process.kill()
            self.assertEqual(status, 143)
            self.assertGreaterEqual(len((root / "signal").read_text().splitlines()), 2)

    def test_a_signal_in_the_fork_window_is_forwarded_once_the_pid_is_known(self):
        # The stop check and the record of the child's pid are two steps; a signal between
        # them finds no pid to forward to. BASH_ENV puts a DEBUG trap in the launcher at that
        # step, which holds it there while the test sends TERM.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            debug = root / "fork-window.bash"
            debug.write_text(
                "set -T\n"
                "trap 'if [[ \"${BASH_COMMAND:-}\" == \"child=\\$!\" ]]; then "
                ": > \"$CASE/forking\"; sleep 2; fi' DEBUG\n"
            )
            process = self.start_async(root, "run", "tiny", "hello", mode="sleep",
                                       extra={"BASH_ENV": str(debug)})
            try:
                deadline = time.time() + 10
                while time.time() < deadline and not (root / "forking").exists():
                    time.sleep(0.05)
                self.assertTrue((root / "forking").exists(), "the launcher did not reach the fork")
                os.kill(process.pid, signal.SIGTERM)
                status = process.wait(timeout=10)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
            self.assertEqual(status, 143)
            self.assertIn("term", (root / "signal").read_text().splitlines())

    def test_a_signalled_child_that_exits_well_keeps_its_own_status(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            process = self.start_async(root, "run", "tiny", "hello", mode="patient")
            try:
                deadline = time.time() + 10
                while time.time() < deadline and not (root / "java.pid").exists():
                    time.sleep(0.05)
                self.assertTrue((root / "java.pid").exists(), "the stand-in java did not start")
                os.kill(process.pid, signal.SIGTERM)
                status = process.wait(timeout=10)
            finally:
                if process.poll() is None:
                    process.kill()
            self.assertEqual(status, 0)
            self.assertIn("term", (root / "signal").read_text().splitlines())

    def test_an_interrupt_is_not_inherited_as_ignored(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            process = self.start_async(root, "run", "tiny", "hello", mode="interrupt")
            try:
                deadline = time.time() + 10
                while time.time() < deadline and not (root / "ready").exists():
                    time.sleep(0.05)
                self.assertTrue((root / "ready").exists(), "the stand-in java did not start")
                os.kill(process.pid, signal.SIGINT)
                deadline = time.time() + 5
                while time.time() < deadline and not (root / "signal").exists():
                    time.sleep(0.05)
                self.assertTrue((root / "signal").exists(), "the child never received the interrupt")
                self.assertIn("int", (root / "signal").read_text().splitlines())
                status = process.wait(timeout=10)
            finally:
                if process.poll() is None:
                    process.kill()
            self.assertEqual(status, 130)

    def test_run_options_after_the_model_name_are_parsed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.start(root, "run", "tiny", "hello", "--gpu", "1", mode="restart")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual(len(self.record(root)), 1)
            self.clear(root)
            run = self.start(root, "run", "tiny", "hello", "--gpu", "0")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertNotIn(MODULE, self.log(root)[0])

    def test_a_draft_option_does_not_swallow_the_next_option(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.start(root, "run", "tiny", "hello", "--draft", "drafter", "--gpu", "1", mode="restart")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual(len(self.record(root)), 1)
            self.clear(root)
            run = self.start(root, "run", "tiny", "hello", "--draft", "drafter", "--gpu", "0")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertNotIn(MODULE, self.log(root)[0])

    def test_the_placement_inputs_key_the_record(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.start(root, "generate", "--model", "tiny", "--context", "8192", "--prompt", "hello", mode="restart")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual(len(self.record(root)), 1)
            self.clear(root)
            run = self.start(root, "generate", "--model", "tiny", "--prompt", "hello")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertNotIn(MODULE, self.log(root)[0])

    def test_serve_keys_the_record_by_embedding_model(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            serve = ("serve", "--model=tiny")
            run = self.start(root, *serve, "--embedding-model", "encoder", mode="restart")
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(len(self.record(root)), 1)
            for options, uses in [((), False), (("--embedding-model=other",), False),
                                  (("--embedding-model=encoder",), True)]:
                with self.subTest(options=options):
                    run = self.start(root, *serve, *options)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(MODULE in self.log(root)[-1], uses)

    def test_a_replaced_weight_file_or_another_directory_does_not_reuse_a_record(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model.gguf"
            model.write_text("one")
            run = self.start(root, "generate", "--model", str(model), "--prompt", "hello", mode="restart")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual(len(self.record(root)), 1)
            replacement = root / "replacement"
            replacement.write_text("two")
            os.replace(replacement, model)
            self.clear(root)
            run = self.start(root, "generate", "--model", str(model), "--prompt", "hello")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertNotIn(MODULE, self.log(root)[0])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = root / "first", root / "second"
            first.mkdir()
            second.mkdir()
            (first / "model.gguf").write_text("one")
            (second / "model.gguf").write_text("two")
            run = self.start(root, "generate", "--model", "model.gguf", "--prompt", "hello", mode="restart", cwd=first)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual(len(self.record(root)), 1)
            self.clear(root)
            run = self.start(root, "generate", "--model", "model.gguf", "--prompt", "hello", cwd=second)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertNotIn(MODULE, self.log(root)[0])

    def test_a_record_older_than_the_memory_it_was_decided_in_is_not_taken(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.start(root, "run", "tiny", "hello", mode="restart")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            record = self.record(root)[0]
            old = time.time() - 7200
            os.utime(record, (old, old))
            self.clear(root)
            run = self.start(root, "run", "tiny", "hello")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertNotIn(MODULE, self.log(root)[0])
            self.assertEqual(self.record(root), [])

    def test_a_record_whose_timestamp_cannot_be_read_is_not_taken(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.start(root, "run", "tiny", "hello", mode="restart")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual(len(self.record(root)), 1)
            fake = root / "fakebin"
            fake.mkdir()
            find = fake / "find"
            find.write_text("#!/bin/bash\nexit 1\n")
            find.chmod(0o755)
            path = str(fake) + os.pathsep + os.environ["PATH"]
            self.clear(root)
            run = self.start(root, "run", "tiny", "hello", mode="restart", extra={"PATH": path})
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            lines = self.log(root)
            self.assertEqual(len(lines), 2, lines)
            self.assertNotIn(MODULE, lines[0])

    def test_no_card_probe_on_a_miss_a_restart_or_a_hit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in ("ordinary", "restart", "ordinary"):
                run = self.start(root, "run", "tiny", "hello", mode=mode)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertFalse((root / "smi.log").exists(), mode)
            self.assertIn(MODULE, self.log(root)[-1])

    def test_only_an_engine_with_the_same_effective_slots_uses_the_record(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.start(root, "serve", "--model", "tiny", mode="restart")
            self.assertEqual(run.returncode, 0, run.stderr)
            for args, uses in [
                (("run", "tiny", "hello"), False),
                (("serve", "--model", "tiny", "--help"), False),
                (("run", "tiny", "hello", "--parallel", "4"), True),
                (("serve", "--model=tiny", "--parallel=+04"), True),
                (("serve", "--model=tiny", "--assistant=drafter"), False),
                (("serve", "--model=tiny", "--draft=on"), False),
                (("serve", "--model=tiny", "--draft=off"), True),
                (("bench", "--model=tiny"), True),
            ]:
                with self.subTest(args=args):
                    run = self.start(root, *args)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(MODULE in self.log(root)[-1], uses)
            self.start(root, "run", "tiny", mode="restart")
            for args in (("inspect", "--model", "tiny"), ("tokenize", "--model=tiny", "--prompt=hi")):
                run = self.start(root, *args, mode="always-restart")
                self.assertEqual(run.returncode, RESTART)
                self.assertNotIn(MODULE, self.log(root)[-1])
                self.assertEqual((root / "env.log").read_text().splitlines()[-1], "launcher= record=")

    def test_options_after_an_escaped_prompt_or_a_bare_switch(self):
        for before in (("--", "--parallel=8"), ("hello", "--prefix-sharing")):
            with self.subTest(before=before), TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.start(root, "run", "tiny", *before, "--parallel", "3", mode="restart")
                self.start(root, "run", "tiny", "hello", "--parallel=3")
                self.assertIn(MODULE, self.log(root)[-1])
                self.start(root, "run", "tiny", "hello")
                self.assertNotIn(MODULE, self.log(root)[-1])

    def test_a_settled_command_execs_java(self):
        for args, extra, mode in [
            (("list",), {}, "pid"),
            (("serve", "--help"), {}, "pid"),
            (("serve", "--model=tiny"), {"SCALLAMA_VECTOR": "0"}, "pid"),
            (("run", "tiny"), {"SCALLAMA_VECTOR": "1"}, "pid"),
            (("run", "tiny"), {"SCALLAMA_LAUNCHER": "0"}, "pid"),
            (("run", "tiny"), {"SCALLAMA_LAUNCHER": "1"}, "pid"),
            (("run", "tiny"), {}, "retry-pid"),
        ]:
            with self.subTest(args=args, extra=extra, mode=mode), TemporaryDirectory() as tmp:
                root = Path(tmp)
                launcher, jdk = self.prepare(root)
                with subprocess.Popen([launcher, *args], stdout=subprocess.PIPE, text=True,
                                      env=self.environment(root, jdk, mode, extra)) as process:
                    output, _ = process.communicate(timeout=10)
                    self.assertEqual(process.returncode, 0)
                    self.assertEqual(int(output), process.pid)

    def test_partial_stderr_arrives_before_java_reads_stdin(self):
        for extra in ({}, {"SCALLAMA_VECTOR": "1"}):
            with self.subTest(extra=extra), TemporaryDirectory() as tmp:
                root = Path(tmp)
                launcher, jdk = self.prepare(root)
                with subprocess.Popen([launcher, "run", "tiny"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, env=self.environment(root, jdk, "partial", extra)) as process:
                    try:
                        self.assertTrue(select.select([process.stderr], [], [], 3)[0], "stderr was buffered")
                        self.assertEqual(os.read(process.stderr.fileno(), 8), b"progress")
                    finally:
                        output, _ = process.communicate(b"hello\n", timeout=5)
                    self.assertEqual(output, b"hello\n")

    def test_real_jdk_prefers_java_home_to_path(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, jdk = self.prepare(root)
            _, configured = self.prepare(root / "other")
            with patch.dict(os.environ, JAVA_HOME=str(configured), PATH=str(jdk / "bin")):
                self.assertEqual(real_jdk(), configured)
                del os.environ["JAVA_HOME"]
                self.assertEqual(real_jdk(), jdk)

    def test_quit_dumps_threads_and_killing_the_launcher_ends_java(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            launcher, _ = self.prepare(root)
            jdk = real_jdk()
            main = root / "Main.java"
            main.write_text('package scallama; public class Main { public static void main(String[] args)'
                            ' throws Exception { System.out.println("ready " + ProcessHandle.current().pid());'
                            ' System.in.read(); } }')
            subprocess.run([jdk / "bin/java", "-m", "jdk.compiler/com.sun.tools.javac.Main", "-d", root, main], check=True)
            with ZipFile(root / "lib/scallama.jar", "w") as jar:
                jar.write(root / "scallama/Main.class", "scallama/Main.class")
            for extra in ({}, {"SCALLAMA_VECTOR": "0"}):
                env = self.environment(root, jdk, "ordinary", extra)
                log = root / "dump"
                with log.open("w") as out, subprocess.Popen([launcher, "serve", "--model=tiny"], stdin=subprocess.PIPE,
                        stdout=out, stderr=out, env=env, start_new_session=True) as process:
                    try:
                        self.wait_for(lambda: "ready " in log.read_text(), "JVM did not start")
                        pid = int(log.read_text().split("ready ")[1].splitlines()[0])
                        with self.subTest(extra=extra, signal="QUIT"):
                            process.send_signal(signal.SIGQUIT)
                            self.wait_for(lambda: "Full thread dump" in log.read_text(), "JVM did not dump threads")
                        with self.subTest(extra=extra, signal="KILL"):
                            # A pidfd becomes readable on exit, including before an orphan is reaped.
                            child = os.pidfd_open(pid)
                            try:
                                process.kill()
                                self.assertEqual(process.wait(timeout=5), -signal.SIGKILL)
                                self.assertTrue(select.select([child], [], [], 3)[0], "JVM outlived launcher")
                            finally:
                                os.close(child)
                    finally:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass

    def wait_for(self, condition, message):
        deadline = time.monotonic() + 6
        while not condition() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(condition(), message)

    def test_a_reader_of_the_cache_keeps_the_writers_recording_lock(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.start(root, "bench", "--model", "tiny", mode="aot")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            jvm = root / "cache" / "jvm"
            deadline = time.time() + 10
            # The writer moves the cache into place first and gives its own lock back after that.
            while time.time() < deadline and (not list(jvm.glob("*.aot")) or list(jvm.glob("*.recording"))):
                time.sleep(0.05)
            aot = list(jvm.glob("*.aot"))[0]
            lock = Path(str(aot) + ".recording")
            lock.mkdir()
            self.clear(root)
            run = self.start(root, "chat", "--model", "tiny", mode="aot")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("-XX:AOTCache=", self.log(root)[0])
            self.assertNotIn(MODULE, self.log(root)[0])
            self.assertTrue(lock.is_dir(), "a reader removed the writer's recording lock")

    def test_a_cache_that_a_crash_left_empty_is_not_read_and_is_recorded_anew(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            jvm = root / "cache" / "jvm"
            self.assertEqual(self.start(root, "bench", "--model", "tiny", mode="aot").returncode, 0)
            deadline = time.time() + 10
            while time.time() < deadline and (not list(jvm.glob("*.aot")) or list(jvm.glob("*.recording"))):
                time.sleep(0.05)
            aot = list(jvm.glob("*.aot"))[0]
            aot.write_bytes(b"")
            self.clear(root)
            run = self.start(root, "chat", "--model", "tiny", mode="aot")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertNotIn("-XX:AOTCache=", self.log(root)[0])
            self.assertIn("-XX:AOTMode=record", self.log(root)[0])

    def test_a_bench_that_asks_for_the_module_keeps_the_previous_cache(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.start(root, "bench", "--model", "tiny", mode="aot")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            deadline = time.time() + 10
            while time.time() < deadline and not list((root / "cache" / "jvm").glob("*.aot")):
                time.sleep(0.05)
            self.assertEqual(len(list((root / "cache" / "jvm").glob("*.aot"))), 1)
            self.clear(root)
            run = self.start(root, "bench", "--model", "tiny", mode="restart")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual(len(list((root / "cache" / "jvm").glob("*.aot"))), 1)
            self.clear(root)
            run = self.start(root, "chat", "--model", "tiny", mode="aot")
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("-XX:AOTCache=", self.log(root)[0])


if __name__ == "__main__":
    unittest.main()
