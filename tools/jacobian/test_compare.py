"""Run from the source tree with python3 -I tools/jacobian/test_compare.py."""

import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest


class CompareTest(unittest.TestCase):
    def setUp(self):
        self.module = run_path(str(Path(__file__).with_name("compare.py")))

    def test_overlap_and_gate_require_strictly_more_than_five_mean_and_majority_of_cells(self):
        overlap = self.module["overlap_summary"]
        gate = self.module["evaluate_gate"]

        # 2 prompts x 2 source layers = 4 cells.
        # Intersections: [6, 6, 5, 6] -> mean 5.75 > 5, 3 of 4 cells > 5 -> passes.
        ref = [
            [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]],
            [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]],
        ]
        cand_pass = [
            [[0, 1, 2, 3, 4, 5, 10, 11, 12, 13], [1, 0, 2, 3, 4, 5, 10, 11, 12, 13]],
            [[0, 1, 2, 3, 4, 10, 11, 12, 13, 14], [10, 1, 2, 3, 4, 5, 6, 11, 12, 13]],
        ]
        summary = overlap(ref, cand_pass)
        self.assertEqual(summary["cells"], 4)
        self.assertAlmostEqual(summary["top10_mean"], 5.75)
        self.assertEqual(summary["top10_gt5"], 3)
        self.assertAlmostEqual(summary["top5_mean"], 4.75)
        self.assertEqual(summary["top1_matches"], 2)
        self.assertTrue(gate(summary))

        # Mean > 5 (5.5), but only 2 of 4 cells > 5 (not a strict majority) -> fails.
        cand_tie = [
            [[0, 1, 2, 3, 4, 5, 6, 7, 10, 11], [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]],
            [[0, 1, 2, 3, 4, 10, 11, 12, 13, 14], [0, 1, 2, 3, 4, 5, 10, 11, 12, 13]],
        ]
        tie_summary = overlap(ref, cand_tie)
        self.assertAlmostEqual(tie_summary["top10_mean"], 6.0)
        self.assertEqual(tie_summary["top10_gt5"], 2)
        self.assertFalse(gate(tie_summary))

        # Exactly 5.0 mean with 3 of 4 cells > 5 (e.g., [6, 6, 6, 2] -> mean 5.0) -> fails.
        cand_mean5 = [
            [[0, 1, 2, 3, 4, 5, 10, 11, 12, 13], [0, 1, 2, 3, 4, 5, 10, 11, 12, 13]],
            [[0, 1, 2, 3, 4, 5, 10, 11, 12, 13], [0, 1, 10, 11, 12, 13, 14, 15, 16, 17]],
        ]
        mean5_summary = overlap(ref, cand_mean5)
        self.assertAlmostEqual(mean5_summary["top10_mean"], 5.0)
        self.assertEqual(mean5_summary["top10_gt5"], 3)
        self.assertFalse(gate(mean5_summary))

    def test_intermediate_concept_counts_exact_case_optional_leading_space_and_distractors(self):
        concepts = self.module["concept_counts"]
        vocab = [
            "France", " France", "  France", "france", "Italy", " Italy",
            "Germany", "Japan", "Paris", " Paris", "Rome", "Berlin", "Tokyo", "other",
        ]
        # 4 prompts x 16 layers (0..15); only blocks 8..15 are counted for the primary window.
        # Put false hits in block 7 to verify layers outside 8..15 are excluded.
        j_tokens = [[[13] * 10 for _ in range(16)] for _ in range(4)]
        l_tokens = [[[13] * 10 for _ in range(16)] for _ in range(4)]

        # Block 7 (outside 8..15): must not be counted.
        j_tokens[0][7][0] = 0  # "France"

        # Prompt 0 (France / Paris):
        # Block 8: J has " France" (1), logit has "france" (3, wrong case) -> J alone.
        j_tokens[0][8][0] = 1
        l_tokens[0][8][0] = 3
        # Block 9: J has "  France" (2, two leading spaces, invalid), logit has "France" (0) -> logit alone.
        j_tokens[0][9][0] = 2
        l_tokens[0][9][0] = 0
        # Block 10: both have France (J has both "France" and " France", counted once per cell!).
        j_tokens[0][10][0] = 0
        j_tokens[0][10][1] = 1
        l_tokens[0][10][0] = 1
        # Block 11: J has distractor country " Italy" (5) and distractor capital "Berlin" (11);
        # logit has expected capital " Paris" (9) and distractor country "Germany" (6).
        j_tokens[0][11][0] = 5
        j_tokens[0][11][1] = 11
        l_tokens[0][11][0] = 9
        l_tokens[0][11][1] = 6

        counts = concepts(j_tokens, l_tokens, vocab, range(8, 16))
        self.assertEqual(counts["cells"], 32)
        self.assertEqual(counts["country"], {"j_only": 1, "logit_only": 1, "both": 1, "neither": 29})
        self.assertEqual(counts["capital"], {"j_only": 0, "logit_only": 1, "both": 0, "neither": 31})
        self.assertEqual(counts["distractor_country"], {"j_only": 0, "logit_only": 0, "both": 1, "neither": 31})
        self.assertEqual(counts["distractor_capital"], {"j_only": 1, "logit_only": 0, "both": 0, "neither": 31})

    def test_compare_captures_rejects_mismatched_prompt_ids_or_vocab(self):
        compare_captures = self.module["compare_captures"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            vocab = [f"t{i}" for i in range(12)]
            top = {
                "ids": [[1, 2]] * 4,
                "max_error": 1e-5,
                "jacobian": {"tokens": [[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]] * 16] * 4,
                             "logits": [[[0.0] * 10] * 16] * 4},
                "logit": {"tokens": [[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]] * 17] * 4,
                          "logits": [[[0.0] * 10] * 17] * 4},
            }
            for name in ("bf16", "q8", "q4"):
                d = root / name
                d.mkdir()
                (d / "vocab.json").write_text(json.dumps(vocab))
                (d / "top.json").write_text(json.dumps(top))

            # Matching captures succeed.
            report = compare_captures(root / "bf16", root / "q8", root / "q4")
            self.assertTrue(report["gate"]["passed"])

            # Mismatched IDs fail loudly.
            bad = json.loads((root / "q4/top.json").read_text())
            bad["ids"] = [[1, 3]] * 4
            (root / "q4/top.json").write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                compare_captures(root / "bf16", root / "q8", root / "q4")


if __name__ == "__main__":
    unittest.main()
