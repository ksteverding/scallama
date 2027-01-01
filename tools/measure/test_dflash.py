"""Exercise the trial schedule, accounting and restart without a card or models."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import dflash


QWEN = "qwen4:35b-a3b"


class DFlashTest(unittest.TestCase):
    def test_conditional_match_and_target_specific_lengths(self):
        # With p = 1/2 the seven accepted-prefix probabilities sum to 127/128.
        self.assertEqual(dflash.means(1 + 127/128), {2: 0.75, 4: 0.9375, 8: 0.996094})
        self.assertEqual(dflash.sources(QWEN)["DFlash2"][0], 3.008)
        self.assertEqual(dflash.sources("inkling-2-mini")["DSpark"][0], 3.81)
        self.assertEqual(dflash.means(4.704), {2: 1.546191, 4: 2.637755, 8: 3.952397})
        muse = dflash.means(dflash.sources("muse-glimmer-1.5:30b")["DFlash2"][0])
        self.assertEqual(muse[2], 1.32)
        self.assertEqual(muse[4], 2.11)
        self.assertTrue(2.4 + 3 * .08 < muse[8] < 2.4 + 3 * .29)

    def test_same_cases_in_opposite_order(self):
        for model in dflash.MODELS:
            plan = list(dflash.schedule(model, 2))
            self.assertEqual({s.requests for s in plan}, {1, 2, 4})
            for width in dflash.WIDTHS:
                steps = [s for s in plan if s.requests == width]
                first = [s for s in steps if s.trial == 1]
                self.assertEqual([s.tag() for s in first], [s.tag() for s in reversed(steps) if s.trial == 2])
                self.assertEqual(first[0].kind, "plain")
                self.assertEqual(sum(s.kind == "prediction" for s in first), int(width == 1 and model in dflash.PREDICTION))
                self.assertCountEqual([s.proposals for s in first if s.kind == "synthetic"], [2, 4, 8] * 3)

    def test_charge_once_per_batch_pass_only_for_the_synthetic_drafter(self):
        step = dflash.Step(QWEN, 1, 4, "synthetic", 2, 1.5)
        sample = dflash.result(step, 16, ["60", "900000", "10", "20", "40", "72", "40"])
        self.assertEqual(sample["mean_accepted"], 0.5)
        self.assertEqual(dflash.rate(step, sample, 10), 60000)
        self.assertEqual(dflash.rate(step._replace(kind="prediction"), sample, 10), dflash.rate(step, sample, 0))
        for bad in (["64", "900000", "10", "20"], ["60", "0", "10", "20"], ["60", "900000", "0", "0"]):
            with self.assertRaises(ValueError):
                dflash.result(step, 16, bad + ["40", "72", "40"])

    def test_one_setting_has_to_meet_both_baselines_and_the_four_request_threshold(self):
        args = SimpleNamespace(models=[QWEN], draft_us=1, trials=2)
        records = {}
        for step in dflash.schedule(QWEN, 2):
            # Synthetic 110 at one request but 89 at four, or 109 and 90.
            if step.kind == "synthetic":
                speed = (110 if step.requests == 1 else 89) if step.proposals == 2 else (
                    109 if step.requests == 1 else 90)
                records[step] = dict(tokens=speed, measured_ns=999999000, batch_passes=1)
            else:
                speed = 100 if step.kind == "prediction" else 90
                records[step] = dict(tokens=speed, measured_ns=10**9, batch_passes=0)
        self.assertIn("Stop.", dflash.verdict(args, records))
        _, n, mean = next(dflash.settings(QWEN))
        for trial in (1, 2):
            step = dflash.Step(QWEN, trial, 4, "synthetic", n, mean)
            records[step]["tokens"] = 90
        report = dflash.verdict(args, records)
        self.assertIn("Proceed with", report)
        self.assertIn("DFlash 2 proposals", report.splitlines()[-1])
        self.assertRegex(report, r"1\.222x\s+1\.100x\s+1\.000x\s+pass")
        records[step] = {"fail": "token mismatch"}
        self.assertIn("Stop.", dflash.verdict(args, records))
        records[step] = dict(tokens=90, measured_ns=999999000, batch_passes=1)
        records[dflash.Step(QWEN, 1, 1, "prediction", 1)] = {"skip": "no room"}
        self.assertIn("Stop.", dflash.verdict(args, records))

    def test_resume_starts_with_the_first_unfinished_step(self):
        with (tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch.object(dflash, "source_id", return_value="build"),
              patch.object(dflash, "command", return_value=["trial"]),
              patch.object(dflash, "model_ids", return_value={QWEN: "original"}) as weights,
              patch.object(dflash.subprocess, "check_output", return_value="card"),
              patch.object(dflash.subprocess, "Popen") as popen):
            args = SimpleNamespace(out=Path(tmp), models=[QWEN], tokens=16, draft_us=1, trials=2, plan=False)
            plan = list(dflash.schedule(QWEN, 2))
            proc = popen.return_value.__enter__.return_value
            proc.stdout = [f"DFLASH\t{plan[0].tag()}\t15\t123\t0\t0\t0\t0\t15\n"]
            proc.wait.return_value = 1
            with self.assertRaises(RuntimeError):
                dflash.run(args)
            saved = args.out / "results.json"
            self.assertEqual(len(json.loads(saved.read_text())["rows"]), 1)
            args.plan = True
            args.draft_us = 2
            with self.assertRaisesRegex(ValueError, "options changed"):
                dflash.run(args)
            args.draft_us = 1
            state = json.loads(saved.read_text())
            state["rows"][0]["step"]["requests"] = 4
            with patch.object(Path, "read_text", return_value=json.dumps(state)):
                with self.assertRaisesRegex(ValueError, "Unexpected saved step"):
                    dflash.run(args)
            args.plan = False
            weights.return_value = {QWEN: "replacement"}
            with self.assertRaisesRegex(ValueError, "weights changed"):
                dflash.run(args)
            weights.return_value = {QWEN: "original"}
            proc.stdout = [f"DFLASH\t{s.tag()}\tskip\tmodel does not fit\n" for s in plan[1:]]
            proc.wait.return_value = 0
            dflash.run(args)
            self.assertEqual(popen.call_args.args[0][4:], [s.tag() for s in plan[1:]])
            self.assertEqual(len(json.loads(saved.read_text())["rows"]), len(plan))
            report = (args.out / "verdict.txt").read_text()
            self.assertIn("model does not fit", report)
            self.assertIn("Stop.", report)
            dflash.run(args)
            self.assertEqual(popen.call_count, 2)


if __name__ == "__main__":
    unittest.main()
