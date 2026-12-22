import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from chuff_mpu import temporal_action_prediction as tap
from chuff_mpu.dream import surprise_score


class TemporalActionTests(unittest.TestCase):
    def test_simulation_is_deterministic_and_has_delayed_responses(self):
        plan = tap.protocol()
        first = tap.simulate(5200, "stable", plan)
        second = tap.simulate(5200, "stable", plan)
        self.assertEqual(first, second)
        due = [row for row in first if row["due_action"] is not None]
        self.assertGreater(len(due), 10)
        for row in due:
            self.assertEqual(row["observation"], {"0": 1, "1": 2, "2": 0}[str(row["due_action"])])
        # An action at step t does not affect observation t.
        for row in first:
            if row["due_action"] is not None:
                self.assertIsNone(row["action"])

    def test_predictors_score_before_update_and_keep_budget(self):
        config = tap.TemporalConfig()
        dream = tap.DreamInterpolationPredictor(5200, config)
        temporal = tap.TemporalPredictor("temporal_action", 5200, config)
        passive = tap.TemporalPredictor("temporal_passive", 5200, config)
        for token in (0, 1, 2, 1, 0):
            for model in (dream, temporal, passive):
                result = model.observe(token, 0)
                self.assertAlmostEqual(sum(result["probabilities"]), 1.0, places=10)
                self.assertAlmostEqual(result["nll"], -np.log(result["probabilities"][token]), places=10)
                self.assertGreaterEqual(result["cosine_surprise"], 0)
        self.assertLessEqual(len(dream.store), config.memory_budget)
        self.assertEqual(temporal.exogenous.shape, (3, 3))
        self.assertEqual(temporal.response.shape, (3, 3))

    def test_error_detects_bad_prediction(self):
        self.assertAlmostEqual(surprise_score([1, 0], [1, 0]), 0.0, places=6)
        self.assertGreater(surprise_score([1, 0], [0, 1]), .9)

    def test_build_audit_and_condition_effects(self):
        plan = tap.protocol()
        plan["evaluation_seeds"] = [5200, 5201]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "plan.json"
            p.write_text(json.dumps(plan))
            out = Path(td) / "out"
            with patch.object(tap, "protocol", return_value=plan):
                tap.build(p, out)
                tap.audit(out)
            report = json.loads((out / "report.json").read_text())
            for condition in plan["conditions"]:
                item = report["conditions"][condition]
                self.assertLess(item["temporal_action"]["metrics"]["nll"]["mean"],
                                item["dream_interpolation"]["metrics"]["nll"]["mean"])
                self.assertLess(item["temporal_action"]["metrics"]["nll"]["mean"],
                                item["temporal_passive"]["metrics"]["nll"]["mean"])


if __name__ == "__main__":
    unittest.main()
