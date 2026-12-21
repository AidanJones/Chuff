"""Frozen context replication: scenarios, predictors, probes, audit controls."""

from copy import deepcopy
import gzip
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from chuff_mpu.context_prediction import MODES as LEGACY_MODES, TokenPredictor, fit
from chuff_mpu.context_replication import (MODES, RESOURCE_COUNTS, IIDSeenPredictor,
                                           build_training, make_predictor, noisy_tokens)
from chuff_mpu.sim.audit_context_replication import audit
from chuff_mpu.sim import context_replication_experiment as cre
from chuff_mpu.sim.context_experiment import (PATTERNS, digest, protocol as legacy_protocol,
                                              scenario as legacy_scenario, training_data as legacy_training)
from chuff_mpu.sim.context_replication_experiment import (CASES, UNSEEN_FAMILIES, aggregate,
    context_delay, expected_target, markdown, parameter_sensitivity, protocol, recovery_delay,
    run_stream, scenario, summarize, threshold_sensitivity, _case_order)


class ReplicationScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = protocol()
        cls.training = build_training(cls.plan)

    def test_observed_scenarios_match_frozen_pilot_exactly(self):
        legacy_plan = legacy_protocol()
        for seed in (3400, 3401):
            for case in legacy_plan["cases"]:
                for noise in (0.0, 0.02):
                    with self.subTest(seed=seed, case=case, noise=noise):
                        old = legacy_scenario(seed, case, noise, legacy_plan)
                        new = scenario(seed, case, noise, self.plan)
                        np.testing.assert_array_equal(old[0], new[0])
                        np.testing.assert_array_equal(old[1], new[1])
                        np.testing.assert_array_equal(old[2], new[2])

    def test_unseen_families_are_distinct_and_use_seen_symbols(self):
        for name, pattern in UNSEEN_FAMILIES.items():
            self.assertTrue(set(pattern) <= {0, 1, 2})
            latent, observed, corrupted = scenario(3400, name, 0.0, self.plan)
            self.assertEqual(set(latent.tolist()), {0, 1, 2})
            self.assertFalse(corrupted.any())
            np.testing.assert_array_equal(observed, latent)
            length = self.plan["phase_length"]
            middle = latent[length:2 * length]
            expected = np.resize(np.array(pattern), length)
            np.testing.assert_array_equal(middle, expected)
            # Initial and return phases remain rule A.
            np.testing.assert_array_equal(latent[:length], np.resize(np.array([0, 1, 2]), length))
            np.testing.assert_array_equal(latent[2 * length:], np.resize(np.array([0, 1, 2]), length))
            self.assertNotIn(name, legacy_protocol()["cases"])

    def test_order3_family_is_not_deterministic_order2(self):
        pattern = UNSEEN_FAMILIES["unseen_order3"]
        cyclic = pattern + pattern[:2]
        pairs = {}
        ambiguous = False
        for index in range(len(pattern)):
            pair = tuple(cyclic[index:index + 2])
            if pair in pairs and pairs[pair] != cyclic[index + 2]:
                ambiguous = True
            pairs[pair] = cyclic[index + 2]
        self.assertTrue(ambiguous)


class ReplicationPredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = protocol()
        cls.training = build_training(cls.plan)

    def test_training_tables_match_legacy_and_controls_differ(self):
        legacy = legacy_training(legacy_protocol())
        for key in ("A", "B", "order2", "seen"):
            if key == "seen":
                self.assertEqual(self.training["seen"], legacy["seen"])
            else:
                np.testing.assert_array_equal(self.training[key], legacy[key])
        self.assertEqual(self.training["mixed_order1"].shape, (4, 4))
        self.assertEqual(self.training["mixed_order2"].shape, (16, 4))
        self.assertFalse(np.array_equal(self.training["mixed_order1"], self.training["A"]))
        self.assertFalse(np.array_equal(self.training["mixed_order2"], self.training["order2"]))
        self.assertEqual(set(RESOURCE_COUNTS), set(MODES))

    def test_all_modes_score_before_update_and_reject_invalid_tokens(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                model = make_predictor(mode, self.training, self.plan["settings"])
                reference = deepcopy(model)
                for token in (True, -1, 4, 1.0, "1", None):
                    with self.assertRaises(ValueError):
                        model.observe(token)
                first = model.observe(0)
                second = reference.observe(0)
                self.assertEqual(first["probabilities"], second["probabilities"])
                self.assertAlmostEqual(sum(first["probabilities"]), 1.0)
                self.assertTrue(np.isfinite(first["nll"]))
                self.assertTrue(first["first_seen"] is False)

    def test_iid_seen_is_uniform_over_seen_symbols_with_floor(self):
        model = make_predictor("iid_seen", self.training, self.plan["settings"])
        self.assertIsInstance(model, IIDSeenPredictor)
        probabilities = model.probabilities
        self.assertAlmostEqual(probabilities[3], self.plan["settings"]["probability_floor"])
        for symbol in (0, 1, 2):
            self.assertAlmostEqual(probabilities[symbol], (1 - 4 * 0.001) / 3 + 0.001)
        output = model.observe(0)
        self.assertAlmostEqual(output["nll"], -math.log(probabilities[0]))
        first_unseen = model.observe(3)
        self.assertTrue(first_unseen["first_seen"])
        self.assertFalse(model.observe(3)["first_seen"])

    def test_frozen_order2_table_is_immutable_and_mixed_predictors_are_fixed(self):
        frozen = make_predictor("frozen_order2", self.training, self.plan["settings"])
        original = frozen.table.copy()
        for token in (0, 1, 2, 3) * 10:
            frozen.observe(token)
        np.testing.assert_array_equal(frozen.table, original)
        for mode in ("mixed_order1", "mixed_order2"):
            model = make_predictor(mode, self.training, self.plan["settings"])
            table = model.table.copy()
            for token in (0, 1, 2, 3) * 10:
                model.observe(token)
            np.testing.assert_array_equal(model.table, table)

    def test_expected_targets_and_false_switch_helper_boundaries(self):
        self.assertEqual(expected_target("known_context", 0, self.plan), "A")
        self.assertEqual(expected_target("known_context", 1, self.plan), "B")
        self.assertEqual(expected_target("unchanged", 1, self.plan), "A")
        self.assertEqual(expected_target("one_off", 1, self.plan), "A")
        for case in ("new_symbol", "unsupported_rule", "stochastic", *UNSEEN_FAMILIES):
            self.assertIsNone(expected_target(case, 1, self.plan))

    def test_matched_history_probe_isolates_frozen_predictor(self):
        small = deepcopy(self.plan)
        small.update(phase_length=24, training_length=120, reserved_seeds=[3400])
        training = build_training(small)
        rows = list(run_stream(3400, "known_context", 0.0, small, training))
        self.assertTrue(all(row["probes"] == {} for row in rows[:48]))
        self.assertTrue(all(set(row["probes"]) == set(MODES) for row in rows[48:]))
        summary = summarize(rows, small)
        self.assertAlmostEqual(summary["modes"]["frozen"]["matched_history_return_delta"], 0.0, places=12)
        self.assertAlmostEqual(summary["modes"]["iid_seen"]["matched_history_return_delta"], 0.0, places=12)
        self.assertAlmostEqual(
            summary["modes"]["frozen"]["matched_history_phase2_nll"],
            summary["modes"]["frozen"]["phases"][2]["nll"], places=12)


class ReplicationSummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = protocol()
        cls.training = build_training(cls.plan)

    def test_summarize_reports_calibration_false_switch_and_stochastic_reference(self):
        small = deepcopy(self.plan)
        small.update(phase_length=24, training_length=120, reserved_seeds=[3400])
        for case in ("known_context", "unchanged", "stochastic", "unseen_order3"):
            rows = list(run_stream(3400, case, 0.0, small, build_training(small)))
            summary = summarize(rows, small)
            for mode in MODES:
                item = summary["modes"][mode]
                for phase in item["phases"]:
                    for key in ("nll", "entropy", "brier", "nll_minus_entropy", "contexts", "windows"):
                        self.assertIn(key, phase)
                self.assertIn("matched_history_return_delta", item)
                if mode.startswith("bank"):
                    self.assertEqual(set(item["false_switch"]), {"0", "1", "2"})
                else:
                    self.assertIsNone(item["false_switch"])
                if case == "stochastic":
                    self.assertAlmostEqual(item["middle_minus_optimal"],
                                           item["phases"][1]["nll"] - math.log(3))
                else:
                    self.assertIsNone(item["middle_minus_optimal"])

    def test_threshold_sensitivity_uses_posteriors_and_targets(self):
        small = deepcopy(self.plan)
        small.update(reserved_seeds=[3400, 3401], phase_length=24, training_length=120,
                     noise_probabilities=[0.0], observed_families=["known_context"],
                     unseen_families={}, sensitivity=dict(small["sensitivity"], confidence_thresholds=[0.8, 0.95]))
        training = build_training(small)
        rows = []
        for seed in small["reserved_seeds"]:
            rows.extend(run_stream(seed, "known_context", 0.0, small, training))
        result = threshold_sensitivity(rows, small)
        self.assertEqual(result["schema"], "chuff.context-token-threshold-sensitivity.v1")
        entries = [r for r in result["results"] if r["threshold"] == 0.8 and r["bank"] == "bank3"
                   and r["case"] == "known_context"]
        self.assertEqual(len(entries), 1)
        self.assertAlmostEqual(sum(entries[0]["middle_context_fractions"].values()), 1.0)
        self.assertIn("known_context_confirmation", entries[0])
        self.assertEqual(set(entries[0]["known_context_confirmation"]), {"1", "2"})

    def test_parameter_sensitivity_and_aggregate_shapes(self):
        small = deepcopy(self.plan)
        small.update(phase_length=24, training_length=120, reserved_seeds=[3400],
                     sensitivity=dict(small["sensitivity"], context_window=[4], update_rate=[0.30]))
        training = build_training(small)
        sensitivity = parameter_sensitivity(small, training)
        self.assertEqual(sensitivity["schema"], "chuff.context-token-parameter-sensitivity.v1")
        self.assertTrue(sensitivity["entries"])
        for entry in sensitivity["entries"]:
            self.assertIn(entry["parameter"], ("context_window", "update_rate"))
            self.assertIn(entry["family"], ("observed", "unseen"))
            self.assertIsNotNone(entry["middle_nll"]["mean"])
        summaries = []
        for noise in small["noise_probabilities"]:
            for case in _case_order(small):
                rows = list(run_stream(3400, case, noise, small, training))
                summaries.append(summarize(rows, small))
        report = aggregate(summaries, small)
        self.assertEqual(report["schema"], "chuff.context-token-replication-report.v1")
        self.assertEqual(len(report["conditions"]), len(_case_order(small)) * len(small["noise_probabilities"]))
        self.assertTrue(report["paired_differences"])
        self.assertIn("known_context", report["observed_families"])
        markdown_report = markdown(report)
        self.assertIn("Reserved seeds", markdown_report)

    def test_offline_audit_replays_and_detects_rehashed_prediction_tampering(self):
        small = deepcopy(self.plan)
        small.update(reserved_seeds=[3400, 3401], phase_length=12, training_length=120,
                     noise_probabilities=[0.0, 0.02],
                     sensitivity=dict(small["sensitivity"], context_window=[4], update_rate=[0.30],
                                      confidence_thresholds=[0.8, 0.9]))
        with tempfile.TemporaryDirectory() as temporary, \
                patch("chuff_mpu.sim.context_replication_experiment.protocol", return_value=small), \
                patch("chuff_mpu.sim.audit_context_replication.protocol", return_value=small):
            folder = Path(temporary)
            plan_path = folder / "protocol.json"
            plan_path.write_text(json.dumps(small))
            output = folder / "result"
            cre.build(plan_path, output)
            audit(output)
            with self.assertRaises(FileExistsError):
                cre.build(plan_path, output)
            for name in ("manifest.json", "observations.jsonl.gz", "summary.json", "report.json",
                         "report.md", "threshold_sensitivity.json", "sensitivity.json"):
                self.assertTrue((output / name).exists(), name)
            with gzip.open(output / "observations.jsonl.gz", "rt") as stream:
                rows = [json.loads(line) for line in stream]
            rows[10]["predictions"]["frozen"]["nll"] += 0.1
            with gzip.open(output / "observations.jsonl.gz", "wt") as stream:
                stream.writelines(json.dumps(row) + "\n" for row in rows)
            manifest = json.loads((output / "manifest.json").read_text())
            manifest["output_sha256"]["observations.jsonl.gz"] = digest(
                (output / "observations.jsonl.gz").read_bytes())
            (output / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(AssertionError):
                audit(output)


if __name__ == "__main__":
    unittest.main()
