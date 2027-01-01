import contextlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import embed_bench as bench


class EmbeddingBenchmarkTest(unittest.TestCase):
    def test_ollama_card_identity_requires_a_local_runner_on_only_the_measured_uuid(self):
        for url, devices, expected in (
                ("http://localhost:11434", ["GPU-a"], True),
                ("http://[::1]:11434", ["GPU-b"], False),
                ("http://127.0.0.1:11434", ["GPU-a", "GPU-b"], False),
                ("http://127.0.0.1:11434", [], False),
                ("http://remote:11434", ["GPU-a"], False)):
            apps = "".join(f"{gpu}, 104, /opt/bin/ollama\n" for gpu in devices)
            apps += "GPU-b, 101, /usr/bin/unrelated\n"
            with self.subTest(url=url, devices=devices), patch.object(bench, "endpoint_processes", return_value={104}), patch.object(bench, "runner_on_device", return_value=True), patch.object(bench.subprocess, "check_output", side_effect=["GPU-a\n", apps]):
                snapshot = bench.ollama_placement(url)
                self.assertEqual(snapshot["verified"], expected)
                if devices and "remote" not in url:
                    self.assertEqual([app["uuid"] for app in snapshot["runners"]], devices)
                    self.assertEqual(snapshot["runners"][0]["pid"], 104)

    def test_unrelated_local_gpu_runner_cannot_verify_the_measured_endpoint(self):
        with patch.object(bench.subprocess, "check_output", side_effect=["GPU-a\n", "GPU-a, 104, /bin/ollama\n"]), \
                patch.object(bench, "endpoint_processes", return_value={100, 101}, create=True):
            self.assertFalse(bench.ollama_placement("http://127.0.0.1:11434")["verified"])

    def test_inaccessible_second_device_cannot_hide_split_placement(self):
        apps = "GPU-a, 104, /bin/ollama\nGPU-b, 104, /bin/ollama\n"
        with patch.object(bench.subprocess, "check_output", side_effect=["GPU-a\n", apps]), \
                patch.object(bench, "endpoint_processes", return_value={104}), \
                patch.object(bench, "runner_on_device", side_effect=lambda r: r["uuid"] == "GPU-a"):
            self.assertFalse(bench.ollama_placement("http://127.0.0.1:11434")["verified"])

    def test_listener_inode_and_ancestry_identify_the_runner_and_verify_its_gpu_fd(self):
        with TemporaryDirectory() as temp:
            proc = Path(temp)
            (proc / "net").mkdir()
            (proc / "net/tcp").write_text("header\n0: 0100007F:2CAA 0 0A 0 0 0 0 0 99\n")
            for pid, parent in ((100, 1), (104, 100), (200, 1)):
                (proc / str(pid) / "fd").mkdir(parents=True)
                (proc / str(pid) / "stat").write_text(f"{pid} (a name) S {parent}")
            (proc / "100/fd/3").symlink_to("socket:[99]")
            self.assertEqual(bench.endpoint_processes("http://127.0.0.1:11434", proc), {100, 104})
            runner = dict(pid=104, process="/bin/ollama", uuid="GPU-a")
            (proc / "ollama").touch()
            (proc / "104/exe").symlink_to(proc / "ollama")
            info = proc / "driver/nvidia/gpus/pci/information"
            info.parent.mkdir(parents=True)
            info.write_text("GPU UUID: GPU-a\nDevice Minor: 3\n")
            self.assertFalse(bench.runner_on_device(runner, proc))
            (proc / "104/fd/4").symlink_to("/dev/nvidia3")
            self.assertTrue(bench.runner_on_device(runner, proc))
            self.assertFalse(bench.runner_on_device(dict(runner, uuid="GPU-b"), proc))
            (proc / "200/fd/3").symlink_to("socket:[99]")
            self.assertFalse(bench.endpoint_processes("http://127.0.0.1:11434", proc))

    def test_ollama_residency_requires_every_reported_byte(self):
        args = SimpleNamespace(engine="ollama", model="all-minilm")
        for vram, total, expected in ((1, 2, False), (2, 2, True), (0, 0, False), (2, None, False)):
            model = {"name": "all-minilm:latest", "size_vram": vram, "size": total}
            self.assertEqual(bench.card(args, lambda path: ({"models": [model]}, 0)), expected)

    def test_partial_offload_marks_just_that_engines_cell(self):
        with TemporaryDirectory() as tmp, patch.object(bench, "MODELS", ("all-minilm",)), \
                patch.object(bench, "connection", side_effect=lambda url: contextlib.nullcontext(None)), \
                patch.object(bench, "embed", return_value={"tokens": 16, "seconds": 0.1}), \
                patch.object(bench, "ollama_placement", return_value={"verified": True, "measured_uuid": "GPU-a", "endpoint_runners": [{"uuid": "GPU-a", "pid": 104}]}), \
                patch.object(bench.subprocess, "run"), contextlib.redirect_stderr(StringIO()):
            folder = Path(tmp)
            for engine in ("scallama", "ollama"):
                checks = [True] * 12
                if engine == "ollama":
                    checks[1] = False  # Evicted during timing of the first cell.
                with patch.object(bench, "card", side_effect=checks):
                    bench.measure(SimpleNamespace(url="http://localhost", engine=engine, model="all-minilm", output=folder / f"{engine}-all-minilm.json"))
            with contextlib.redirect_stdout(StringIO()) as out:
                bench.table(folder)
            rows = [line for line in out.getvalue().splitlines() if line.startswith("| all-minilm")]
            self.assertIn("incomplete GPU residency", rows[0])
            self.assertNotIn("incomplete", "".join(rows[1:]))

    def test_wrong_card_after_warmup_suppresses_only_the_ollama_rates(self):
        with TemporaryDirectory() as tmp, patch.object(bench, "MODELS", ("all-minilm",)), \
                patch.object(bench, "connection", side_effect=lambda url: contextlib.nullcontext(None)), \
                patch.object(bench, "embed", return_value={"tokens": 16, "seconds": 0.1}), \
                patch.object(bench.subprocess, "run"), patch.object(bench, "card", return_value=True), \
                contextlib.redirect_stderr(StringIO()):
            folder = Path(tmp)
            good = {"verified": True, "measured_uuid": "GPU-a", "endpoint_runners": [{"pid": 100, "uuid": "GPU-a"}]}
            wrong = dict(good, verified=False, runners=[{"pid": 100, "uuid": "GPU-b"}])
            with patch.object(bench, "ollama_placement", side_effect=[good, wrong] + [good] * 10):
                for engine in ("scallama", "ollama"):
                    output = folder / f"{engine}-all-minilm.json"
                    bench.measure(SimpleNamespace(url="http://localhost", engine=engine, model="all-minilm", output=output))
            self.assertEqual(json.loads(output.read_text())["placement"]["short/1"], [good, wrong])
            with contextlib.redirect_stdout(StringIO()) as printed:
                bench.table(folder)
            rows = [line for line in printed.getvalue().splitlines() if line.startswith("| all-minilm")]
            self.assertIn("| 10.0 | 160.0 | card unverified | — |", rows[0])
            self.assertNotIn("unverified", "".join(rows[1:]))

    def test_process_name_only_archive_and_runner_restart_cannot_verify_a_cell(self):
        old = {"verified": True, "measured_uuid": "GPU-a", "runners": [{"pid": 1, "uuid": "GPU-a"}]}
        self.assertFalse(bench.same_card([old, old]))
        linked = dict(old, endpoint_runners=old["runners"])
        self.assertFalse(bench.same_card([linked, dict(linked, endpoint_runners=[{"pid": 2, "uuid": "GPU-a"}])]))

    def test_remote_ollama_is_refused_before_the_first_request(self):
        with self.assertRaisesRegex(ValueError, "OLLAMA_HOST"), patch.object(bench, "connection") as connect:
            bench.measure(SimpleNamespace(url="http://remote:11434", engine="ollama"))
        connect.assert_not_called()

    def test_attention_comparison_prices_the_default_against_the_best_forced_route(self):
        with TemporaryDirectory() as tmp, patch.object(bench, "MODELS", ("all-minilm",)):
            folder = Path(tmp)
            for way, seconds in (("auto", 2), ("portable", 4), ("grouped", 1)):
                data = {f"{s}/{n}": [{"tokens": n * 16, "seconds": seconds}] for s in ("short", "long") for n in (1, 16, 128)}
                data["full_gpu"] = {key: True for key in data}
                (folder / f"{way}-all-minilm.json").write_text(json.dumps(data))
            with contextlib.redirect_stdout(StringIO()) as out:
                bench.attention_table(folder, ("auto", "portable", "grouped"))
            self.assertIn("50.0%", out.getvalue())
            self.assertIn("grouped", out.getvalue())

    @patch.object(bench, "connection")
    def test_diagnostics_record_first_call_and_warm_steps(self, connection):
        def response(args, request, texts):
            tokens = sum(len(t.split()) + 2 for t in texts) if len(texts) == 16 else 16
            return {"tokens": tokens, "seconds": 0.01}

        texts = bench.profile_texts(0)
        self.assertEqual(len(set(texts)), 16)
        self.assertNotEqual(texts, bench.profile_texts(1))
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(StringIO()):
            args = SimpleNamespace(url="http://local", model="mxbai-embed-large", output=Path(tmp) / "times.json", step_log=None)
            with patch.object(bench, "embed", side_effect=response) as embed, patch.object(bench, "card", return_value=True) as card:
                bench.diagnose(args)
                self.assertEqual([len(c.args[2]) for c in embed.call_args_list],
                                 [1] * (1 + bench.warm_count(1) + bench.timed_count(1)) + [16] * (bench.warm_count(16) + 6))
                self.assertEqual(card.call_count, 4)
                self.assertEqual(connection.call_count, 2)
            rows = json.loads(args.output.read_text())
            self.assertEqual([r["tokens"] for r in rows["362/16"]], [5792] * 6)
            self.assertEqual(len(rows["short/1"]), bench.timed_count(1))
            self.assertEqual(len(rows["short/1-first"]), 1)
            with patch.object(bench, "embed", return_value={"tokens": 16, "seconds": 0.01}), patch.object(bench, "card", return_value=True):
                with self.assertRaisesRegex(ValueError, "5,792"):
                    bench.diagnose(args)
            with patch.object(bench, "embed", side_effect=response), patch.object(bench, "card", side_effect=[True, False]):
                with self.assertRaisesRegex(ValueError, "fallback"):
                    bench.diagnose(args)

    def test_cell_reuses_one_socket_and_requires_a_complete_reply(self):
        with patch.object(bench, "HTTPConnection") as factory:
            client = factory.return_value
            resp = client.getresponse.return_value.__enter__.return_value
            resp.status = 200
            resp.read.return_value = b'{"tokens": 3}'
            with bench.connection("http://localhost:1234") as request:
                for _ in range(3):
                    self.assertEqual(request("/api/embed", {"input": ["test"]})[0]["tokens"], 3)
                resp.status = 500
                with self.assertRaisesRegex(ValueError, "500"):
                    request("/stats")
                client.sock = None
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    request("/stats")
            client.connect.assert_called_once()
            client.close.assert_called_once()
            self.assertEqual(resp.read.call_count, 4)

    def test_engines_get_identical_cells_with_separate_warmup_and_timing(self):
        def response(args, request, texts):
            return {"tokens": sum(map(len, texts)), "seconds": 0.01}

        with TemporaryDirectory() as tmp, patch.object(bench, "MODELS", ("all-minilm",)), \
                patch.object(bench, "connection", side_effect=lambda url: contextlib.nullcontext(MagicMock())) as connect, \
                patch.object(bench, "embed", side_effect=response), patch.object(bench, "card", return_value=True), \
                patch.object(bench, "ollama_placement", return_value={"verified": True, "measured_uuid": "GPU-a", "endpoint_runners": [{"uuid": "GPU-a", "pid": 104}]}), \
                patch.object(bench.subprocess, "run"), contextlib.redirect_stderr(StringIO()):
            folder = Path(tmp)
            for engine in ("scallama", "ollama"):
                output = folder / f"{engine}-all-minilm.json"
                bench.measure(SimpleNamespace(url="http://localhost", engine=engine, model="all-minilm", output=output))
                data = json.loads(output.read_text())
                self.assertGreaterEqual(len(data["short/1"]), 30)
                self.assertGreaterEqual(len(data["warmup"]["short/1"]), 50)
            self.assertEqual(connect.call_count, 12)
            with contextlib.redirect_stdout(StringIO()) as table:
                bench.table(folder)
            self.assertIn("one kept-open HTTP connection per cell", table.getvalue())
            del data["warmup"]
            output.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "different warm-up protocols"):
                bench.table(folder)

    def test_step_means_exclude_warmup_and_count_all_split_passes(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "server.log"
            log.write_text("encoder layers count=16 us=10000.0\n")
            start = log.stat().st_size
            with log.open("a") as stream:
                stream.write("encoder queue count=2 us=15.0\nencoder layers count=16 us=50.0\n")
                stream.write("encoder http-write count=1 us=7.0\nencoder layers count=8 us=30.0\n")
                stream.write("encoder layers count=8 us=20.0\n")
            def finish_write(_):
                with log.open("a") as stream:
                    stream.write("encoder http-write count=1 us=3.0\n")
            with patch.object(bench, "sleep", side_effect=finish_write) as wait:
                self.assertEqual(bench.step_means(log, start, 2), {"queue": 0.0075, "layers": 0.05, "http-write": 0.005})
                wait.assert_called_once()

    def test_every_timed_singleton_length_finishes_trials_before_timing(self):
        lengths = [16] * 37 + [17, 18, 19]
        rows = bench.warm_short(lambda turn: {"tokens": lengths[turn - 1]}, len(lengths), bench.warm_count(1))
        for length in set(lengths):
            self.assertGreaterEqual(sum(r["tokens"] == length for r in rows), 208)

    def test_inputs_vary_within_a_batch_and_repeat_across_engines(self):
        for size, low, high in (("short", 10, 20), ("long", 350, 450)):
            for count in (1, 16, 128):
                texts = bench.inputs(size, count, 1)
                self.assertEqual(len(set(texts)), count)
                self.assertTrue(all(low < len(t.split()) < high for t in texts))
                self.assertEqual(bench.inputs(size, count, 1), texts)
                self.assertNotEqual(bench.inputs(size, count, 0), texts)

    def test_table_uses_measured_token_counts_and_detects_unequal_work(self):
        with TemporaryDirectory() as tmp, patch.object(bench, "MODELS", ("all-minilm",)):
            folder = Path(tmp)
            for engine, seconds in (("scallama", 1), ("ollama", 2)):
                data = {f"{size}/{count}": [{"tokens": count * tokens, "seconds": seconds}]
                        for size, tokens in (("short", 16), ("long", 394)) for count in (1, 16, 128)}
                data["full_gpu"] = {key: True for key in data}
                data["placement"] = {key: [{"verified": True, "measured_uuid": "GPU-a", "endpoint_runners": [{"uuid": "GPU-a", "pid": 104}]}] * 2 for key in data["full_gpu"]}
                path = folder / f"{engine}-all-minilm.json"
                path.write_text(json.dumps(data))
            output = StringIO()
            with contextlib.redirect_stdout(output):
                bench.table(folder)
            self.assertIn("| all-minilm | long | 16 | 6304 | 16.0 | 6304.0 | 8.0 | 3152.0 |", output.getvalue())
            data["long/16"][0]["tokens"] -= 1
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "token counts differ"):
                bench.table(folder)


if __name__ == "__main__":
    unittest.main()
