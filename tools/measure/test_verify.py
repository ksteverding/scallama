"""The verdict of a fast-versus-exact comparison over the full vocabulary."""
import json
import math
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # the script beside this test, from any directory
import verify


def normalized(scores):
    total = math.log(sum(math.exp(s) for s in scores))
    return [s - total for s in scores]


class VerifyVerdictTest(unittest.TestCase):
    def verdict(self, exact, fast, experts=False, model="model"):
        def logprobs(model, prompt, exact_mode):
            return (exact if exact_mode else fast), experts

        with mock.patch.object(verify, "logprobs", side_effect=logprobs), \
                mock.patch.object(verify, "record") as record:
            verify.check_fast_vs_exact(model)
        return record.call_args.args[1], record.call_args.args[2]

    def test_equal_distributions_pass_and_serialize_as_strict_json(self):
        scores = normalized([3.0, 1.0, 0.0, -2.0])
        result, detail = self.verdict(scores, scores)
        self.assertEqual(result, "pass")
        self.assertEqual(detail["max_kl"], 0.0)
        json.dumps(detail, allow_nan=False)

    def test_a_flip_far_from_a_tie_fails_with_finite_figures(self):
        exact = normalized([3.0, 0.0, -1.0, -2.0])
        fast = normalized([0.0, 3.0, -1.0, -2.0])
        result, detail = self.verdict(exact, fast)
        self.assertEqual(result, "fail")
        self.assertTrue(all(math.isfinite(v["kl"]) for v in detail["prompts"].values()))
        json.dumps(detail, allow_nan=False)

    def test_a_templated_model_is_asked_without_raw_and_any_other_with_it(self):
        asked = []

        def run(args, timeout):
            asked.append(args)
            return mock.Mock(returncode=0, stdout="[0.0]", stderr="")

        templated = sorted(verify.TEMPLATED)[0]
        with mock.patch.object(verify, "run", side_effect=run):
            verify.logprobs(templated, "text", False)
            verify.logprobs("another:1b", "text", False)
        self.assertNotIn("--raw", asked[0])
        self.assertIn("--raw", asked[1])

    def test_verification_requires_real_passes_and_no_failures(self):
        passed = [{"name": name, "result": "pass"} for name in ("fast_vs_exact", "known_answers")]
        self.assertTrue(verify.is_verified(passed + [{"name": "tool_call", "result": "skipped"}]))
        self.assertFalse(verify.is_verified(passed + [{"name": "concurrent", "result": "fail"}]))
        for required in passed:
            others = [row for row in passed if row != required]
            self.assertFalse(verify.is_verified(others))
            for result in ("fail", "known", "skipped"):
                self.assertFalse(verify.is_verified(others + [dict(required, result=result)]))

    def test_a_call_cut_off_in_the_reasoning_is_asked_again_with_room_and_a_missing_one_is_not(self):
        def reply(finish, **message):
            return 200, {"choices": [{"finish_reason": finish, "message": message}]}
        call = {"function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
        for first, budgets, verdict in (
                (reply("length", reasoning_content="We need"), [300, verify.REASONING_BUDGET], "pass"),
                (reply("tool_calls", tool_calls=[call]), [300], "pass"),
                (reply("stop", reasoning_content="We need", content="It is sunny."), [300], "fail")):
            asked = []

            class Server:
                def chat(self, messages, max_tokens, **_):
                    asked.append(max_tokens)
                    return first if len(asked) == 1 else reply("tool_calls", tool_calls=[call])
            with mock.patch.object(verify, "results", []) as results, mock.patch.object(verify, "say"):
                verify.check_tool(Server())
                self.assertEqual((asked, results[0]["result"]), (budgets, verdict))

    def test_a_greedy_difference_is_a_known_limit_only_while_experts_are_split(self):
        log = "weights 19.5 GB in 15 s\nexperts: 5448 of 10240 on the card, striped seed\nserving m\n"
        split = verify.split_experts(log)
        self.assertEqual(split, "experts: 5448 of 10240 on the card")
        self.assertIsNone(verify.split_experts("experts: 10240 of 10240 on the card\n"))
        self.assertIsNone(verify.split_experts("experts at load: all fit with a context of 10527 per slot.\n"))
        self.assertEqual(verify.greedy_result(["a", "a"], split)[0], "pass")
        self.assertEqual(verify.greedy_result(["a", "b"], split)[0], "skipped")
        self.assertEqual(verify.greedy_result(["a", "b"], None)[0], "fail")
        self.assertEqual(verify.greedy_result(["", ""], split)[0], "fail")

    def test_gemma4_12b_must_meet_the_same_bound_as_other_dense_models(self):
        result, _ = self.verdict(normalized([4.0, 1.0]), normalized([1.0, 4.0]), model="gemma4:12b")
        self.assertEqual(result, "fail")

    def test_uniform_scores_do_not_verify_missing_work_on_either_side(self):
        # An unwritten zero buffer becomes a perfectly normalized uniform softmax.
        flat = normalized([0.0, 0.0, 0.0])
        real = normalized([0.0, 0.0, -0.01])
        for ref, got in ((flat, real), (real, flat), (flat, flat)):
            with self.assertRaisesRegex(ValueError, "all equal"):
                verify.prediction_difference(ref, got)
        self.assertTrue(verify.prediction_difference(real, real)["ok"])

    def test_finite_scores_must_normalize_before_computing_kl(self):
        real = normalized([4.0, 2.0, 1.0])
        # A constant offset leaves both winners unchanged. With too much
        # mass in the candidate the computed KL would be clamped to zero.
        for offset in (0.01, -0.001, 900.0):
            changed = [x + offset for x in real]
            for ref, got in ((real, changed), (changed, real)):
                with self.assertRaisesRegex(ValueError, "unit mass"):
                    verify.prediction_difference(ref, got)

    def test_expert_limits_apply_to_kl_but_not_to_the_tie_gap(self):
        exact = normalized([2.0, 0.0])
        fast = normalized([0.5, 0.0])
        dense, scores = self.verdict(exact, fast)
        sparse, other = self.verdict(exact, fast, experts=True)
        self.assertEqual((dense, sparse), ("fail", "pass"))
        self.assertEqual(other["max_kl"], scores["max_kl"])
        self.assertEqual(other["kl_ceiling"], verify.EXPERTS_KL_CEILING)
        # A wrong winner outside the reference tie gap still fails.
        result, _ = self.verdict(normalized([0.75, 0.0]), normalized([0.0, 0.01]), experts=True)
        self.assertEqual(result, "fail")

    def test_a_score_that_is_not_finite_is_refused_not_written(self):
        with self.assertRaises(ValueError):
            verify.prediction_difference([0.0, float("-inf")], [0.0, -1.0])


if __name__ == "__main__":
    unittest.main()
