"""Run from the source tree with python3 -I tools/jacobian/test_reference.py."""

from math import sqrt
from pathlib import Path
from runpy import run_path
import unittest

import numpy as np


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        reference = run_path(str(Path(__file__).with_name("reference.py")))
        self.project = reference["project"]
        self.top_ids = reference["top_ids"]

    def test_each_source_uses_its_own_matrix_before_final_normalization(self):
        states = np.array([[[1, 2], [3, -1], [-1, 2]],
                           [[-2, 1], [1, 4], [3, 0]]], dtype=np.float32)
        matrices = np.array([[[1, 2], [-1, 1]],
                             [[0.5, -1], [2, 3]]], dtype=np.float16)
        gain = np.array([2, 0.5], dtype=np.float32)
        head = np.array([[1, -1], [2, 0], [0, 3]], dtype=np.float32)
        jacobian, logit = self.project(states, matrices, gain, head, 0.25)

        def scores(x, y):
            rms = sqrt((x * x + y * y) / 2 + 0.25)
            return [(2 * x - y / 2) / rms, 4 * x / rms, 1.5 * y / rms]

        # Each output coordinate is the dot product of a matrix row with the state.
        expected_j = [[scores(5, 1), scores(2.5, 3)],
                      [scores(0, 3), scores(-3.5, 14)]]
        # Only the logit lens includes the unchanged target block.
        expected_logit = [[scores(1, 2), scores(3, -1), scores(-1, 2)],
                          [scores(-2, 1), scores(1, 4), scores(3, 0)]]
        for actual, expected in ((jacobian, expected_j), (logit, expected_logit)):
            self.assertEqual(actual.dtype, np.float32)
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    def test_top_ids_breaks_ties_by_lower_id_even_at_the_cutoff(self):
        scores = np.array([[[2, 4, 1, 2, 2, 5], [0, -1, 3, 3, 2, 1]],
                           [[1, 1, 1, 1, 1, 1], [-3, -2, -1, -4, -5, 0]]], dtype=np.float32)
        np.testing.assert_array_equal(self.top_ids(scores, 3),
                                      [[[5, 1, 0], [2, 3, 4]], [[0, 1, 2], [5, 2, 1]]])
        np.testing.assert_array_equal(self.top_ids(scores[0, 0], 2), [5, 1])

    def test_top_ids_rejects_nonfinite_scores_anywhere_in_the_vocabulary(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.top_ids(np.array([[1, 2], [3, value]], dtype=np.float32), 1)


if __name__ == "__main__":
    unittest.main()
