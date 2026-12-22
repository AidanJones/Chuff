import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from chuff_mpu.sim import unresolved_state_policy as usp


class UnresolvedStateTests(unittest.TestCase):
    def test_scenarios_are_deterministic_and_feedback_is_explicit(self):
        plan = usp.protocol()
        for case in usp.CASES:
            first = usp.scenario(5700, case, plan)
            self.assertEqual(first, usp.scenario(5700, case, plan))
            tokens, feedback = first
            self.assertEqual(len(tokens), plan["steps"])
            if case == "useful_one_off":
                self.assertTrue(feedback[49])
                self.assertEqual(tokens[48], 3)
            if case == "sustained_mismatch":
                self.assertEqual(set(tokens[32:64]), {3})
            if case == "irreducible_noise":
                self.assertEqual(len(set(tokens[32:64])), 4)

    def test_bounded_policy_limits_and_feedback(self):
        plan = usp.protocol()
        actor = usp.BoundedPolicy("bounded_unresolved", plan)
        plan_settings = usp._monitor_plan()["settings"]
        model = __import__("chuff_mpu.context_replication", fromlist=["build_training", "make_predictor"]).make_predictor(
            "online_order1",
            __import__("chuff_mpu.context_replication", fromlist=["build_training"]).build_training(usp._monitor_plan()),
            plan_settings)
        for step, token in enumerate([0, 1, 2] * 10 + [3, 0, 1] + [0, 1, 2] * 5):
            result = model.observe(token)
            output = actor.observe(step, token, result["nll"], step == 33)
            self.assertLessEqual(len(actor.pending), plan["budgets"]["pending_entries"])
            self.assertLessEqual(len(actor.permanent), plan["budgets"]["permanent_prototypes"])
        self.assertTrue(actor.feedback_alert == 33)

    def test_build_audit_and_policy_contrast(self):
        plan = usp.protocol()
        plan["evaluation_seeds"] = [5700, 5701]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "plan.json"
            p.write_text(json.dumps(plan))
            out = Path(td) / "out"
            with patch.object(usp, "protocol", return_value=plan):
                usp.build(p, out)
                usp.audit(out)
            report = json.loads((out / "report.json").read_text())
            noise = report["cases"]["irreducible_noise"]
            self.assertGreaterEqual(noise["two_sighting"]["false_admissions"]["mean"], .0)
            self.assertEqual(noise["bounded_unresolved"]["abstention_coverage"]["mean"], 1.0)
            maintained = report["cases"]["sustained_mismatch"]["bounded_unresolved"]
            self.assertGreaterEqual(maintained["mismatch_observations"]["mean"], 3)


if __name__ == "__main__":
    unittest.main()
