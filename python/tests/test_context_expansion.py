"""Selective temporal-model expansion: scenarios, predictors, archive and audit."""

from copy import deepcopy
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from chuff_mpu.context_expansion import (MODES, SelectiveExpansionPredictor,
                                         SwitchBankPredictor, make_predictor)
from chuff_mpu.context_replication import build_training
from chuff_mpu.sim import context_expansion_experiment as cee
from chuff_mpu.sim.audit_context_expansion import audit
from chuff_mpu.sim.context_expansion_experiment import (
    CASES, OBSERVED_CASES, UNSEEN_FAMILIES, aggregate, markdown, protocol,
    run_stream, sensitivity, summarize)


def small_plan():
    plan = deepcopy(protocol())
    plan.update(development_seeds=[3600], reserved_seeds=[3700],
                phase_length=24,
                recovery=dict(plan["recovery"], window=4),
                complexity_sensitivity=dict(
                    complexity_penalty_per_cell=[.06], sustained_steps=[12],
                    switch_margin=[1.5], note="test grid"))
    return plan


class ExpansionScenarioTests(unittest.TestCase):
    def test_cases_cover_observed_and_unseen_families(self):
        plan = protocol()
        self.assertEqual(set(plan["cases"]), set(CASES))
        self.assertEqual(plan["observed_cases"], list(OBSERVED_CASES))
        self.assertEqual(set(plan["unseen_families"]), set(UNSEEN_FAMILIES))
        self.assertTrue(set(plan["development_seeds"]).isdisjoint(plan["reserved_seeds"]))
        for pattern in UNSEEN_FAMILIES.values():
            self.assertTrue(set(pattern) <= {0, 1, 2})
        self.assertNotIn([0, 1, 2, 0, 2, 1], list(UNSEEN_FAMILIES.values()))

    def test_scenarios_have_three_phases_and_expected_middle_patterns(self):
        plan = protocol()
        length = plan["phase_length"]
        for case in CASES:
            with self.subTest(case=case):
                latent = cee.scenario(3500, case, plan)
                self.assertEqual(latent.shape, (3 * length,))
                self.assertTrue(((0 <= latent) & (latent < 4)).all())
                np.testing.assert_array_equal(latent[:length], np.resize([0, 1, 2], length))
                np.testing.assert_array_equal(latent[2 * length:], np.resize([0, 1, 2], length))
        known = cee.scenario(3500, "known_context", plan)
        np.testing.assert_array_equal(known[length:2 * length], np.resize([0, 2, 1], length))
        unsupported = cee.scenario(3500, "unsupported_rule", plan)
        np.testing.assert_array_equal(unsupported[length:2 * length], np.resize([0, 1, 2, 0, 2, 1], length))
        for name, pattern in UNSEEN_FAMILIES.items():
            latent = cee.scenario(3500, name, plan)
            np.testing.assert_array_equal(latent[length:2 * length], np.resize(pattern, length))
        one_off = cee.scenario(3500, "one_off", plan)
        self.assertEqual(np.flatnonzero(one_off == 3).tolist(), [length + length // 2])
        new_symbol = cee.scenario(3500, "new_symbol", plan)
        self.assertIn(3, set(new_symbol[length:2 * length].tolist()))

    def test_rapid_known_switch_is_deterministic_seed_dependent_and_differs_from_unsupported(self):
        plan = protocol()
        a = cee.scenario(3500, "rapid_known_switch", plan)
        b = cee.scenario(3500, "rapid_known_switch", plan)
        c = cee.scenario(3501, "rapid_known_switch", plan)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        self.assertFalse(np.array_equal(a, cee.scenario(3500, "unsupported_rule", plan)))
        middle = a[plan["phase_length"]:2 * plan["phase_length"]]
        self.assertTrue(set(middle.tolist()) <= {0, 1, 2})
        self.assertGreater(len(set(middle.tolist())), 1)
        # Rapid switching follows a known A/B transition from the previous token.
        transitions = ({0: 1, 1: 2, 2: 0}, {0: 2, 2: 1, 1: 0})
        previous = int(a[plan["phase_length"] - 1])
        for token in middle:
            self.assertTrue(any(transitions[state][previous] == int(token) for state in (0, 1)))
            previous = int(token)


class ExpansionPredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = protocol()
        cls.training = build_training(cls.plan)

    def test_switch_bank_validates_tokens_and_returns_probabilities(self):
        model = SwitchBankPredictor(self.training, self.plan["settings"])
        for bad in (True, -1, 4, 1.0, "1", None):
            with self.assertRaises(ValueError):
                model.observe(bad)
        first = model.observe(0)
        self.assertAlmostEqual(sum(first["probabilities"]), 1.0, places=10)
        self.assertEqual(first["context"], "uncertain")
        self.assertEqual(len(first["posterior"]), 3)
        second = model.observe(1)
        self.assertNotEqual(first["nll"], second["nll"])

    def test_selective_starts_known_and_validates_tokens(self):
        model = SelectiveExpansionPredictor(self.training, self.plan["settings"], self.plan["expansion"])
        for bad in (True, -1, 4, 1.0, "1", None):
            with self.assertRaises(ValueError):
                model.observe(bad)
        result = model.observe(0)
        self.assertEqual(result["active_model"], "known")
        self.assertEqual(result["expert"], "bank3")
        self.assertFalse(result["proposed"])
        self.assertAlmostEqual(sum(result["probabilities"]), 1.0, places=10)
        self.assertEqual(result["context"], "known")
        self.assertEqual(set(result["adjusted_scores"]), {"known", "null", "order1", "order2"})

    def test_selective_proposals_distinguish_controls_from_learnable_families(self):
        plan = self.plan
        expected_no_expansion = ("unchanged", "known_context", "rapid_known_switch",
                                 "stochastic", "one_off")
        expected_expansion = ("unsupported_rule", "new_symbol", "unseen_period4",
                              "unseen_balanced_order2", "unseen_order3", "unseen_period5")
        for case in expected_no_expansion + expected_expansion:
            with self.subTest(case=case):
                tokens = cee.scenario(3600, case, plan)
                model = SelectiveExpansionPredictor(self.training, plan["settings"], plan["expansion"])
                for token in tokens:
                    model.observe(int(token))
                middle = [item for item in model.proposals
                          if plan["phase_length"] <= item["step"] < 2 * plan["phase_length"]]
                if case in expected_no_expansion:
                    self.assertEqual(middle, [])
                else:
                    self.assertTrue(middle)
                    self.assertIn(middle[0]["model"], ("order1", "order2"))
                self.assertEqual(sum(model.state_counts.values()), len(tokens))

    def test_make_predictor_dispatches_replication_switching_and_selective(self):
        for mode in MODES:
            model = make_predictor(mode, self.training, self.plan["settings"], self.plan["expansion"])
            output = model.observe(0)
            self.assertAlmostEqual(sum(output["probabilities"]), 1.0, places=10)
            self.assertTrue(np.isfinite(output["nll"]))
        with self.assertRaises(ValueError):
            make_predictor("unknown", self.training, self.plan["settings"], self.plan["expansion"])


class ExpansionSummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = small_plan()
        cls.training = build_training(cls.plan)

    def test_summary_aggregate_and_markdown_shapes(self):
        summaries = []
        for partition in ("development", "reserved"):
            for case in self.plan["cases"]:
                for seed in self.plan[partition + "_seeds"]:
                    rows = list(run_stream(seed, case, self.plan, self.training))
                    self.assertEqual(len(rows), 3 * self.plan["phase_length"])
                    self.assertEqual(set(rows[0]["predictions"]), set(MODES))
                    summary = summarize(rows, self.plan)
                    summary["partition"] = partition
                    summaries.append(summary)
        report = aggregate(summaries, self.plan)
        self.assertEqual(report["schema"], "chuff.context-expansion-report.v1")
        self.assertEqual(set(report["partitions"]), {"development", "reserved"})
        for partition in report["partitions"].values():
            self.assertEqual(len(partition["conditions"]), len(CASES))
            first = partition["conditions"][0]
            self.assertIn("selective", first)
            self.assertIn("selective_minus_bank3", first["contrasts"])
            self.assertIn("expansion_mid_seed_fraction", first["selective"])
            self.assertIn("state_fraction_estimates", first["selective"])
        text = markdown(report)
        self.assertIn("Development", text)
        self.assertIn("Reserved", text)
        result = sensitivity(self.plan, self.training)
        self.assertEqual(result["schema"], "chuff.context-expansion-sensitivity.v1")
        self.assertEqual(result["primary"], self.plan["expansion"])
        self.assertTrue(result["entries"])
        for entry in result["entries"]:
            self.assertIn(entry["parameter"],
                          ("complexity_penalty_per_cell", "sustained_steps", "switch_margin"))
            self.assertIn("middle_nll", entry)
            self.assertIn("expansion_mid_seed_fraction", entry)

    def test_offline_audit_replays_and_detects_rehashed_tampering(self):
        small = self.plan
        with tempfile.TemporaryDirectory() as temporary, \
                patch("chuff_mpu.sim.context_expansion_experiment.protocol", return_value=small), \
                patch("chuff_mpu.sim.audit_context_expansion.protocol", return_value=small):
            folder = Path(temporary)
            plan_path = folder / "protocol.json"
            plan_path.write_text(json.dumps(small))
            output = folder / "result"
            cee.build(plan_path, output)
            audit(output)
            with self.assertRaises(FileExistsError):
                cee.build(plan_path, output)
            for name in ("manifest.json", "observations.jsonl.gz", "summary.json",
                         "report.json", "report.md", "sensitivity.json"):
                self.assertTrue((output / name).exists(), name)
            with gzip.open(output / "observations.jsonl.gz", "rt") as stream:
                rows = [json.loads(line) for line in stream]
            rows[0]["predictions"]["selective"]["nll"] += .1
            with gzip.open(output / "observations.jsonl.gz", "wt") as stream:
                stream.writelines(json.dumps(row) + "\n" for row in rows)
            manifest = json.loads((output / "manifest.json").read_text())
            manifest["output_sha256"]["observations.jsonl.gz"] = cee.digest(
                (output / "observations.jsonl.gz").read_bytes())
            (output / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(AssertionError):
                audit(output)


if __name__ == "__main__":
    unittest.main()
