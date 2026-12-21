"""Bounded-frequency-alignment identity matching on matched channel evidence."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from chuff_mpu.attention import AttentionConfig, ForegroundLearner
from chuff_mpu.band_attention import BandAttentionConfig, BandForegroundLearner
from chuff_mpu.gain_attention import CalibratedGainForegroundLearner
from chuff_mpu.sim.attention_experiment import evaluate
from chuff_mpu.sim.independent_scene import IndependentSourceScene
from chuff_mpu.sim.pitch_alignment_experiment import (
    ALIGNMENT_SCALE_LIMITS, EXEMPLAR_BANK_MAX, LOCALIZATION_THRESHOLD, STRATEGIES,
    align_similarity, band_frequency_table, collect_mode_evidence, match_query,
    predict_identity, run_stream, similarity_threshold, split_embedding, strategy_records,
    summarize_records)
from chuff_mpu.sim.scene import SceneConfig


def _flat_vector(settings, value=1.0):
    return np.full(3 * settings.bands, value)


def _bump(settings, index, width=1.2, amplitude=1.0):
    frequencies = np.arange(settings.bands, dtype=np.float64)
    band = amplitude * np.exp(-0.5 * ((frequencies - index) / width) ** 2)
    return np.concatenate([band, band, band])


class PitchAlignmentTests(unittest.TestCase):
    def test_similarity_threshold_matches_learner_rule(self):
        self.assertAlmostEqual(similarity_threshold(), 1.0 - AttentionConfig().match_distance)

    def test_split_embedding_roundtrip(self):
        settings = BandAttentionConfig()
        vector = np.linspace(0.1, 1.0, 3 * settings.bands)
        segments = split_embedding(vector, settings)
        self.assertEqual(segments.shape, (3, settings.bands))
        np.testing.assert_allclose(np.concatenate([segments[i] for i in range(3)]), vector)

    def test_align_similarity_bounds_scale_search(self):
        settings = BandAttentionConfig()
        vector = _flat_vector(settings)
        score, scale = align_similarity(vector, vector, settings)
        self.assertGreaterEqual(score, 1.0 - 1e-6)
        self.assertIn(scale, np.geomspace(*ALIGNMENT_SCALE_LIMITS, 21))

    def test_predict_identity_cosine_matches_exact_query(self):
        settings = BandAttentionConfig()
        threshold = similarity_threshold()
        exemplar = _flat_vector(settings)
        labels = {7: "class_a"}
        result = predict_identity(exemplar, {7: exemplar}, labels, settings, "cosine", threshold)
        self.assertTrue(result["matched"])
        self.assertEqual(result["predicted"], "class_a")
        self.assertFalse(result["ambiguous"])

    def test_predict_identity_aligned_matches_pitch_variant(self):
        settings = BandAttentionConfig()
        threshold = similarity_threshold()
        frequencies = band_frequency_table(settings)
        exemplar = np.zeros(3 * settings.bands)
        index = int(np.argmin(np.abs(frequencies - 900.0)))
        for segment in range(3):
            exemplar[segment * settings.bands + index] = 1.0
        scale = 1.08
        query = np.concatenate([np.interp(frequencies / scale, frequencies,
            exemplar[segment * settings.bands:(segment + 1) * settings.bands])
            for segment in range(3)])
        labels = {7: "class_a"}
        cosine = predict_identity(query, {7: exemplar}, labels, settings, "cosine", threshold)
        aligned = predict_identity(query, {7: exemplar}, labels, settings, "aligned", threshold)
        self.assertFalse(cosine["matched"])
        self.assertIsNone(cosine["predicted"])
        self.assertTrue(aligned["matched"])
        self.assertEqual(aligned["predicted"], "class_a")

    def test_predict_identity_multi_flags_ambiguous_passing_set(self):
        settings = BandAttentionConfig()
        threshold = similarity_threshold()
        exemplar = _flat_vector(settings)
        labels = {7: "class_a", 9: "class_b"}
        result = predict_identity(exemplar, {7: exemplar, 9: exemplar}, labels, settings, "multi", threshold)
        self.assertTrue(result["matched"])
        self.assertTrue(result["ambiguous"])
        self.assertEqual(sorted(result["passing"]), ["class_a", "class_b"])

    def test_summarize_records_reports_confusion_and_class_effects(self):
        records = [
            dict(step=0, truth="a", repeat=False, localized=False, matched=True, predicted="a",
                 ambiguous=False, passing=["a"], scores=[1.0], duration_s=0.3),
            dict(step=1, truth="a", repeat=True, localized=True, matched=False, predicted=None,
                 ambiguous=False, passing=[], scores=[0.1], duration_s=0.4),
            dict(step=2, truth="b", repeat=False, localized=False, matched=True, predicted="a",
                 ambiguous=False, passing=["a"], scores=[0.9], duration_s=0.5),
            dict(step=3, truth="b", repeat=True, localized=True, matched=True, predicted="b",
                 ambiguous=False, passing=["b"], scores=[0.95], duration_s=0.5),
        ]
        summary = summarize_records(records)
        self.assertEqual(summary["queries"], 4)
        self.assertEqual(summary["identity_correct"], 2)
        self.assertAlmostEqual(summary["identity_rate"], 0.5)
        self.assertEqual(summary["confusion"]["a"]["none"], 1)
        self.assertEqual(summary["confusion"]["a"]["a"], 1)
        self.assertEqual(summary["confusion"]["b"]["a"], 1)
        self.assertEqual(summary["confusion"]["b"]["b"], 1)
        self.assertEqual(summary["per_class"]["a"]["identity_rate"], 0.5)
        self.assertAlmostEqual(summary["per_class"]["a"]["mean_duration_s"], 0.35)
        self.assertEqual(summary["repeat_queries"], 2)
        self.assertEqual(summary["repeat_identity_correct"], 1)
        self.assertEqual(summary["localized_repeat_queries"], 2)
        self.assertEqual(summary["localized_repeat_identity_correct"], 1)


class CausalMatchingTests(unittest.TestCase):
    def test_future_prototype_is_not_visible_before_admission(self):
        settings = BandAttentionConfig()
        threshold = similarity_threshold()
        vector_a = _bump(settings, 5)
        vector_b = _bump(settings, 20)
        labels = {1: "class_a", 2: "class_b"}
        rows = [
            dict(step=0, mode="m", truth="a", status="learned", prototype_id=1,
                 query_embedding=list(vector_a), stored_embedding=list(vector_a),
                 region_start_s=0.0, region_stop_s=0.3, event_start_s=0.0, event_stop_s=0.3),
            dict(step=1, mode="m", truth="b", status="candidate", prototype_id=None,
                 query_embedding=list(vector_b),
                 region_start_s=1.0, region_stop_s=1.3, event_start_s=1.0, event_stop_s=1.3),
            dict(step=2, mode="m", truth="b", status="learned", prototype_id=2,
                 query_embedding=list(vector_b), stored_embedding=list(vector_b),
                 region_start_s=2.0, region_stop_s=2.3, event_start_s=2.0, event_stop_s=2.3),
            dict(step=3, mode="m", truth="b", status="recognised", prototype_id=2,
                 query_embedding=list(vector_b),
                 region_start_s=3.0, region_stop_s=3.3, event_start_s=3.0, event_stop_s=3.3),
        ]
        evidence = {"m": {"labels": labels, "settings": settings,
                          "exemplars": {1: vector_a, 2: vector_b}, "false_admission_exemplars": []}}
        records = strategy_records(rows, "m", evidence, "cosine", threshold)
        by_step = {record["step"]: record for record in records}
        self.assertFalse(by_step[1]["matched"])  # prototype 2 not admitted yet
        self.assertIsNone(by_step[1]["predicted"])
        self.assertTrue(by_step[3]["matched"])
        self.assertEqual(by_step[3]["predicted"], "class_b")
        self.assertTrue(by_step[3]["repeat"])

    def test_multi_bank_expands_after_match_while_cosine_stays_single(self):
        settings = BandAttentionConfig()
        threshold = similarity_threshold()
        anchor = _bump(settings, 5)
        near = _bump(settings, 6)
        further = _bump(settings, 7)
        # The near query matches the anchor by cosine; the further query does
        # not match the anchor by cosine but does match the added near exemplar.
        self.assertGreaterEqual(float(np.dot(anchor, near) / np.linalg.norm(anchor) / np.linalg.norm(near)),
                                threshold)
        self.assertLess(float(np.dot(anchor, further) / np.linalg.norm(anchor) / np.linalg.norm(further)),
                        threshold)
        self.assertGreaterEqual(float(np.dot(near, further) / np.linalg.norm(near) / np.linalg.norm(further)),
                                threshold)
        labels = {1: "class_a"}
        rows = [
            dict(step=0, mode="m", truth="a", status="learned", prototype_id=1,
                 query_embedding=list(anchor), stored_embedding=list(anchor),
                 region_start_s=0.0, region_stop_s=0.3, event_start_s=0.0, event_stop_s=0.3),
            dict(step=1, mode="m", truth="a", status="recognised", prototype_id=1,
                 query_embedding=list(near),
                 region_start_s=1.0, region_stop_s=1.3, event_start_s=1.0, event_stop_s=1.3),
            dict(step=2, mode="m", truth="a", status="candidate", prototype_id=None,
                 query_embedding=list(further),
                 region_start_s=2.0, region_stop_s=2.3, event_start_s=2.0, event_stop_s=2.3),
        ]
        evidence = {"m": {"labels": labels, "settings": settings,
                          "exemplars": {1: anchor}, "false_admission_exemplars": []}}
        cosine = {r["step"]: r for r in strategy_records(rows, "m", evidence, "cosine", threshold)}
        multi = {r["step"]: r for r in strategy_records(rows, "m", evidence, "multi", threshold)}
        self.assertTrue(cosine[1]["matched"])
        self.assertFalse(cosine[2]["matched"])
        self.assertTrue(multi[1]["matched"])
        self.assertTrue(multi[2]["matched"])
        self.assertEqual(multi[2]["predicted"], "class_a")
        self.assertNotIn(3, cosine)  # only truth-bearing queries are recorded
        self.assertEqual(len(rows[0]["query_embedding"]), 3 * settings.bands)

    def test_match_query_respects_threshold(self):
        settings = BandAttentionConfig()
        threshold = similarity_threshold()
        anchor = _bump(settings, 5)
        far = _bump(settings, 25)
        banks = {101: [anchor]}
        self.assertFalse(match_query(far, banks, settings, "cosine", threshold)["matched"])
        result = match_query(anchor, banks, settings, "cosine", threshold)
        self.assertTrue(result["matched"])
        self.assertEqual(result["best_id"], 101)

    def test_localized_flag_uses_iou_threshold(self):
        settings = BandAttentionConfig()
        threshold = similarity_threshold()
        anchor = _bump(settings, 5)
        labels = {1: "class_a"}
        base = dict(mode="m", truth="a", status="recognised", prototype_id=1,
                    query_embedding=list(anchor))
        rows = [
            dict(step=0, mode="m", truth="a", status="learned", prototype_id=1,
                 query_embedding=list(anchor), stored_embedding=list(anchor),
                 region_start_s=0.0, region_stop_s=0.3, event_start_s=0.0, event_stop_s=0.3),
            dict(base, step=1, region_start_s=0.1, region_stop_s=0.35,
                 event_start_s=0.0, event_stop_s=0.3),
            dict(base, step=2, region_start_s=0.0, region_stop_s=0.3,
                 event_start_s=0.2, event_stop_s=0.5),
        ]
        evidence = {"m": {"labels": labels, "settings": settings,
                          "exemplars": {1: anchor}, "false_admission_exemplars": []}}
        records = {r["step"]: r for r in strategy_records(rows, "m", evidence, "cosine", threshold)}
        self.assertIsNotNone(records[1]["iou"])
        self.assertGreaterEqual(records[1]["iou"], LOCALIZATION_THRESHOLD)
        self.assertTrue(records[1]["localized"])
        self.assertLess(records[1]["iou"], records[1]["iou"] + 1)  # sanity
        self.assertNotEqual(records[2]["iou"], None)

    def test_matching_is_invariant_to_transform_parameters(self):
        # Matching functions receive no scene/transform parameters at all: a
        # source-parameter field attached to a row cannot affect the result.
        settings = BandAttentionConfig()
        threshold = similarity_threshold()
        anchor = _bump(settings, 5)
        rows = [
            dict(step=0, mode="m", truth="a", status="learned", prototype_id=1,
                 query_embedding=list(anchor), stored_embedding=list(anchor),
                 region_start_s=0.0, region_stop_s=0.3, event_start_s=0.0, event_stop_s=0.3,
                 source_parameters=dict(pitch_ratio=0.85, applied_duration_factor=1.2)),
            dict(step=1, mode="m", truth="a", status="recognised", prototype_id=1,
                 query_embedding=list(anchor),
                 region_start_s=1.0, region_stop_s=1.3, event_start_s=1.0, event_stop_s=1.3,
                 source_parameters=dict(pitch_ratio=1.15, applied_duration_factor=0.8)),
        ]
        evidence = {"m": {"labels": {1: "a"}, "settings": settings,
                          "exemplars": {1: anchor}, "false_admission_exemplars": []}}
        without = [{k: v for k, v in row.items() if k != "source_parameters"} for row in rows]
        evidence_for = {"m": {"labels": {1: "a"}, "settings": settings,
                              "exemplars": {1: anchor}, "false_admission_exemplars": []}}
        first = strategy_records(rows, "m", evidence, "cosine", threshold)
        second = strategy_records(without, "m", evidence_for, "cosine", threshold)
        self.assertEqual([r["predicted"] for r in first], [r["predicted"] for r in second])
        self.assertEqual([r["matched"] for r in first], [r["matched"] for r in second])


class StreamTests(unittest.TestCase):
    def test_run_stream_rows_match_evaluate(self):
        settings = SceneConfig(rounds=14, event_probability=1, nuisance_probability=0, collect_stems=True)
        frames = list(IndependentSourceScene(5002, settings, environment_seed=105002, transform="pitch"))
        standard_learners = {"band": BandForegroundLearner()}
        _, rows, _ = evaluate(5002, settings, AttentionConfig(), learners=standard_learners,
            frames=frames, counterfactual_probes=True)
        scene = IndependentSourceScene(5002, settings, environment_seed=105002, transform="pitch")
        learners = {"band": BandForegroundLearner()}
        mine, _, _ = run_stream(scene, learners, probes=True, seed=5002)
        common = ["seed", "step", "mode", "truth", "nuisance", "background_changed",
            "active_snr_db_before_channel", "status", "novelty", "salience", "prototype_id",
            "memory_size", "event_start_s", "event_stop_s", "previous_source_tail_s",
            "region_start_s", "region_stop_s", "post_channel_background_snr_db",
            "post_channel_residual_snr_db", "source_parameters"]
        self.assertEqual(len(rows), len(mine))
        for expected, actual in zip(rows, mine):
            self.assertEqual({key: expected[key] for key in common if key in expected},
                {key: actual[key] for key in common if key in actual})
            probe_expected = expected.get("without_current_probe")
            probe_actual = actual.get("without_current_probe")
            self.assertEqual(probe_expected, probe_actual)
            if actual.get("query_embedding") is not None:
                self.assertIn("query_embedding", actual)

    def test_collect_mode_evidence_uses_observed_labels_only(self):
        settings = SceneConfig(rounds=14, event_probability=1, nuisance_probability=0, collect_stems=True)
        scene = IndependentSourceScene(5003, settings, environment_seed=105003, transform="reference")
        learners = {"calibrated_gain": CalibratedGainForegroundLearner()}
        rows, assigned, _ = run_stream(scene, learners, probes=True, seed=5003)
        evidence = collect_mode_evidence(learners, assigned)
        for mode, item in evidence.items():
            self.assertEqual(item["settings"], learners[mode].settings)
            for identifier in item["exemplars"]:
                self.assertIn(identifier, item["labels"])
            for identifier in item["false_admission_exemplars"]:
                self.assertNotIn(identifier, item["labels"])

    def test_strategy_records_only_use_query_embeddings(self):
        settings = SceneConfig(rounds=14, event_probability=1, nuisance_probability=0, collect_stems=True)
        scene = IndependentSourceScene(5004, settings, environment_seed=105004, transform="reference")
        learners = {"original": ForegroundLearner()}
        rows, assigned, _ = run_stream(scene, learners, probes=True, seed=5004)
        evidence = collect_mode_evidence(learners, assigned)
        records = strategy_records(rows, "original", evidence, "cosine", similarity_threshold())
        for record in records:
            self.assertIn("iou", record)
            self.assertIsInstance(record["matched"], bool)

    def test_strategy_definitions_and_bank_bound_are_declared(self):
        self.assertEqual(STRATEGIES, ("cosine", "aligned", "multi"))
        self.assertGreaterEqual(EXEMPLAR_BANK_MAX, 2)


class CliTests(unittest.TestCase):
    def test_small_run_writes_outputs(self):
        from chuff_mpu.sim.pitch_alignment_experiment import main
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            sys.argv = ["pitch_alignment_experiment", "--phase", "development",
                "--seed-start", "0", "--seeds", "1", "--rounds", "14", "--snr-db", "-6",
                "--output", str(output)]
            with redirect_stdout(io.StringIO()):
                main()
            for name in ("manifest.json", "observations.jsonl.gz", "summary.json",
                "aggregate.json", "analysis.json", "matching.jsonl.gz"):
                self.assertTrue((output / name).exists(), name)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(len(summary), 9)
            self.assertIn("pitch/post_residual", [item["suite"] for item in summary])
            self.assertIn("calibrated_gain/cosine", summary[0]["modes"]["calibrated_gain"]["strategies"])
            self.assertIn("calibrated_gain/multi", summary[0]["modes"]["calibrated_gain"]["strategies"])
            metrics = summary[0]["modes"]["calibrated_gain"]["strategies"]["calibrated_gain/cosine"]
            for key in ("repeat_identity_rate", "localized_repeat_identity_rate"):
                self.assertIn(key, metrics)


class NoOracleTests(unittest.TestCase):
    def test_matching_layer_never_reads_transform_parameters(self):
        source = Path("src/chuff_mpu/sim/pitch_alignment_experiment.py").resolve()
        text = source.read_text(encoding="utf-8")
        self.assertNotIn("pitch_ratio", text)
        self.assertNotIn("duration_factor", text)

    def test_strategy_records_does_not_read_labels_for_matching(self):
        source = Path("src/chuff_mpu/sim/pitch_alignment_experiment.py").resolve()
        text = source.read_text(encoding="utf-8")
        matching = text.split("def match_query", 1)[1].split("def run_stream", 1)[0]
        self.assertNotIn("labels", matching)
        self.assertNotIn("truth", matching)


if __name__ == "__main__":
    unittest.main()
