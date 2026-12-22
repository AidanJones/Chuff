import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from chuff_mpu.context_replication import build_training
from chuff_mpu.sim import importance_policy_experiment as ipe


class ImportancePolicyTests(unittest.TestCase):
    def test_scenarios_are_deterministic_and_declare_feedback(self):
        plan = ipe.protocol()
        for condition in ipe.CONDITIONS:
            first = ipe.scenario(7500, condition, plan)
            self.assertEqual(first, ipe.scenario(7500, condition, plan))
            tokens, feedback = first
            self.assertEqual(len(tokens), plan["steps"])
            self.assertEqual(len(feedback), plan["steps"])
            if condition == "recurring_useful":
                self.assertTrue(all(feedback[slot + 1] for slot in plan["event_slots"]))
                for slot in plan["event_slots"]:
                    self.assertEqual(tokens[slot:slot + 4], [3] * 4)
            elif condition == "one_off_foreground":
                self.assertEqual(tokens[48], 3)
                self.assertTrue(feedback[49])
                self.assertEqual(sum(feedback), 1)
            elif condition in ("unchanged", "recurring_nuisance", "random_distractors"):
                self.assertFalse(any(feedback))

    def test_policies_have_equal_budgets_and_only_importance_reads_feedback(self):
        plan = ipe.protocol()
        self.assertEqual(plan["budgets"], dict(
            permanent_prototypes=4, pending_entries=8, pending_ttl_steps=16,
            response_buffer_entries=4, response_ttl_steps=3))
        monitor = ipe._monitor_plan()
        training = build_training(monitor)
        internal = dict(plan, _settings=monitor["settings"])
        for policy in ipe.POLICIES:
            rows = ipe.run_stream(7500, "one_off_foreground", policy, internal, training)
            feedback_rows = [row for row in rows if row["feedback"]]
            self.assertEqual(len(feedback_rows), 1)
            if policy == "learning_progress_importance":
                self.assertEqual(sum(row["feedback_response"] for row in rows), 1)
                self.assertEqual(sum(row["effective_feedback"] for row in rows), 1)
            else:
                self.assertEqual(sum(row["feedback_response"] for row in rows), 0)
                self.assertEqual(sum(row["effective_feedback"] for row in rows), 0)
            summary = ipe.summarize_rows(rows)
            self.assertEqual(summary["permanent_admissions"], 0)
            self.assertEqual(summary["false_admissions"], 0)

    def test_useful_recurrence_and_nuisance_separation(self):
        plan = ipe.protocol()
        monitor = ipe._monitor_plan()
        training = build_training(monitor)
        internal = dict(plan, _settings=monitor["settings"])
        useful = {policy: ipe.summarize_rows(ipe.run_stream(
            7500, "recurring_useful", policy, internal, training)) for policy in ipe.POLICIES}
        for policy in ipe.POLICIES:
            self.assertEqual(useful[policy]["permanent_admissions"], 1)
            self.assertEqual(useful[policy]["false_admissions"], 0)
            self.assertEqual(useful[policy]["repeat_recognition_rate"], 1.0)
        nuisance = {policy: ipe.summarize_rows(ipe.run_stream(
            7500, "recurring_nuisance", policy, internal, training)) for policy in ipe.POLICIES}
        self.assertEqual(nuisance["recurrence"]["false_admissions"], 1)
        self.assertEqual(nuisance["learning_progress"]["false_admissions"], 0)

    def test_small_build_audit_and_report_contract(self):
        plan = json.loads(json.dumps(ipe.protocol()))
        plan["evaluation_seeds"] = [7400]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "plan.json"
            path.write_text(json.dumps(plan))
            out = Path(td) / "out"
            with patch.object(ipe, "protocol", return_value=plan):
                ipe.build(path, out)
            ipe.audit(out)
            report = json.loads((out / "report.json").read_text())
            one_off = report["conditions"]["one_off_foreground"]
            self.assertEqual(one_off["recurrence"]["feedback_response_count"]["mean"], 0.0)
            self.assertEqual(one_off["learning_progress"]["unresolved_coverage"]["mean"], 1.0)
            self.assertEqual(one_off["learning_progress_importance"]["feedback_response_latency"]["mean"], 1.0)
            self.assertEqual(one_off["learning_progress_importance"]["permanent_admissions"]["mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
