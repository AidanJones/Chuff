"""Causal input boundaries, matched scenarios and auditable pilot controls."""

from copy import deepcopy
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from chuff_mpu.context_prediction import MODES, TokenPredictor
from chuff_mpu.sim.audit_context import audit
from chuff_mpu.sim.context_experiment import (aggregate, build, context_delay, digest, protocol, recovery_delay,
                                             run_stream, scenario, summarize, training_data)


class ContextPredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = protocol()
        cls.training = training_data(cls.plan)

    def test_predictions_precede_current_observation_and_branches_are_private(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                first = TokenPredictor(mode, self.training, self.plan["settings"])
                for token in (0, 1, 2, 0):
                    first.observe(token)
                branch = deepcopy(first)
                expected = first.observe(1)
                different = branch.observe(3)
                self.assertEqual(expected["probabilities"], different["probabilities"])
                self.assertNotEqual(expected["nll"], different["nll"])
                self.assertNotIn(3, first.seen)
                self.assertIn(3, branch.seen)

    def test_invalid_token_preserves_state(self):
        for mode in MODES:
            model = TokenPredictor(mode, self.training, self.plan["settings"])
            reference = deepcopy(model)
            for token in (True, -1, 4, 1., "1", None):
                with self.assertRaises(ValueError):
                    model.observe(token)
            self.assertEqual(model.observe(0), reference.observe(0))

    def test_unknown_slot_is_not_observed_during_training(self):
        self.assertEqual(self.training["seen"], [0, 1, 2])
        for mode in MODES:
            model = TokenPredictor(mode, self.training, self.plan["settings"])
            self.assertTrue(model.observe(3)["first_seen"])
            self.assertFalse(model.observe(3)["first_seen"])

    def test_case_and_noise_pairing_preserve_latent_schedule_and_marginals(self):
        length = self.plan["phase_length"]
        baseline = scenario(3300, "unchanged", 0., self.plan)[0]
        for case in self.plan["cases"]:
            clean = scenario(3300, case, 0., self.plan)
            noisy = scenario(3300, case, .02, self.plan)
            np.testing.assert_array_equal(clean[0], noisy[0])
            np.testing.assert_array_equal(clean[0][:length], baseline[:length])
            np.testing.assert_array_equal(clean[0][2*length:], baseline[2*length:])
            self.assertFalse(clean[2].any())
            self.assertFalse(np.any(noisy[1][noisy[0] != 3] == 3))
        rule = scenario(3300, "unsupported_rule", 0., self.plan)[0]
        np.testing.assert_array_equal(np.bincount(rule[length:2*length]), np.bincount(baseline[length:2*length]))
        one = scenario(3300, "one_off", 0., self.plan)[0]
        self.assertEqual(int(np.sum(one == 3)), 1)

    def test_model_relative_rejection_does_not_diagnose_randomness(self):
        # Controlled likelihoods test rejection mechanics, not a required pilot outcome.
        training = deepcopy(self.training)
        for name, pattern in (("A", (0, 1, 2)), ("B", (0, 2, 1))):
            matrix = np.full((4, 4), 1e-6)
            for source, target in zip(pattern, pattern[1:]+pattern[:1]):
                matrix[source, target] = 1-3e-6
            matrix[3] = .25
            training[name] = matrix
        rule = [0, 1, 2, 0, 2, 1]*4
        # This prefix can also occur in an IID process. No provenance enters observe.
        first = TokenPredictor("bank3", training, self.plan["settings"])
        second = TokenPredictor("bank3", training, self.plan["settings"])
        outputs = [first.observe(token) for token in rule]
        self.assertEqual(outputs, [second.observe(token) for token in rule])
        self.assertEqual(outputs[-1]["context"], "unexplained")

    def test_probabilities_state_capacity_and_fixed_tables(self):
        frozen = TokenPredictor("frozen", self.training, self.plan["settings"])
        original = frozen.table.copy()
        for mode in MODES:
            model = frozen if mode == "frozen" else TokenPredictor(mode, self.training, self.plan["settings"])
            for token in (0, 1, 2, 3)*20:
                row = model.observe(token)
                self.assertAlmostEqual(sum(row["probabilities"]), 1.)
                self.assertTrue(np.all(np.asarray(row["probabilities"]) > 0))
                self.assertTrue(np.isfinite(row["nll"]))
            if mode.startswith("bank"):
                self.assertEqual(len(model.evidence), self.plan["settings"]["context_window"])
                self.assertIsNone(model.table)
            else:
                self.assertIsNone(model.bank)
                self.assertEqual(model.table.size, 64 if mode == "online_order2" else 16)
        np.testing.assert_array_equal(frozen.table, original)

    def test_recovery_requires_available_sustained_evidence_and_preserves_censoring(self):
        self.assertEqual(recovery_delay([0.]*96, 0., self.plan), 24)
        self.assertIsNone(recovery_delay([0.]*12, 0., self.plan))
        self.assertIsNone(recovery_delay([2.]*96, 0., self.plan))
        self.assertEqual(recovery_delay([2.]*5+[0.]*24, 0., self.plan), 29)
        self.assertEqual(context_delay(["B", "A", "B", "B", "B"], "B", 3), 5)
        self.assertIsNone(context_delay(["B", "B"], "B", 3))
        with self.assertRaises(ValueError):
            aggregate([], self.plan)

    def test_offline_audit_replays_and_detects_rehashed_prediction_tampering(self):
        small = deepcopy(self.plan)
        small.update(development_seeds=[3300, 3301], phase_length=12, training_length=120)
        with tempfile.TemporaryDirectory() as temporary, \
                patch("chuff_mpu.sim.context_experiment.protocol", return_value=small), \
                patch("chuff_mpu.sim.audit_context.protocol", return_value=small):
            folder = Path(temporary)
            plan = folder/"protocol.json"
            plan.write_text(json.dumps(small))
            output = folder/"result"
            build(plan, output)
            audit(output)
            with self.assertRaises(FileExistsError):
                build(plan, output)
            with gzip.open(output/"observations.jsonl.gz", "rt") as stream:
                rows = [json.loads(line) for line in stream]
            rows[10]["predictions"]["frozen"]["nll"] += .1
            with gzip.open(output/"observations.jsonl.gz", "wt") as stream:
                stream.writelines(json.dumps(r)+"\n" for r in rows)
            manifest = json.loads((output/"manifest.json").read_text())
            manifest["output_sha256"]["observations.jsonl.gz"] = digest((output/"observations.jsonl.gz").read_bytes())
            (output/"manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(AssertionError):
                audit(output)


if __name__ == "__main__":
    unittest.main()
