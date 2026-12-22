import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from chuff_mpu.band_attention import BandAttentionConfig, BandForegroundLearner
from chuff_mpu.sustained_attention import SustainedBandForegroundLearner, SustainedConfig
from chuff_mpu.sim import sustained_tracking_experiment as ste
from chuff_mpu.sim.scene import SceneConfig


class SustainedTrackingTests(unittest.TestCase):
    def test_config_validation_and_default_schema_unchanged(self):
        self.assertEqual(BandForegroundLearner.FEATURE_SCHEMA, "chuff.foreground.band-contrast.v1")
        self.assertEqual(SustainedBandForegroundLearner.FEATURE_SCHEMA,
                         "chuff.foreground.sustained-band.v1")
        self.assertEqual(BandAttentionConfig().match_distance, .18)
        for values in (dict(sustained_ratio=1), dict(sustained_min_fraction=0),
                       dict(sustained_closing_frames=0), dict(sustained_min_duration_s=0),
                       dict(background_fit_ratio=1), dict(background_adapt_windows=0),
                       dict(max_cross_window_duration_s=.5)):
            with self.assertRaises(ValueError):
                SustainedConfig(**values)

    def test_sustained_tone_detected_without_turning_quiet_scene_into_foreground(self):
        rng = np.random.default_rng(7)
        rate = 16000
        learner = SustainedBandForegroundLearner(SustainedConfig())
        for _ in range(6):
            learner.observe(rng.normal(0, .01, rate))
        self.assertEqual(learner.memory_size, 0)
        # A background-only window has no attention/admission.
        self.assertIn(learner.observe(rng.normal(0, .01, rate)).status,
                      ("background", "calibrating"))
        # Full-window sustained sinusoid is attended despite leaving no quiet frames.
        t = np.arange(rate) / rate
        tone = .08 * np.sin(2 * np.pi * 1100 * t)
        observation = learner.observe(tone)
        self.assertIn(observation.status, ("candidate", "learned", "recognised"))
        self.assertGreaterEqual(learner.frozen_background_windows, 1)

    def test_boundary_scene_is_deterministic_and_crosses_boundaries(self):
        settings = SceneConfig(rounds=30, snr_db=-6, structured_distractors=True)
        first = list(ste.BoundarySustainedScene(6800, settings))
        second = list(ste.BoundarySustainedScene(6800, settings))
        self.assertEqual(len(first), 30)
        self.assertTrue(all(np.array_equal(a.audio, b.audio) for a, b in zip(first, second)))
        labelled = [frame for frame in first if frame.label is not None]
        self.assertTrue(labelled)
        self.assertTrue(any(frame.source_parameters["crosses_boundary"] for frame in labelled))
        self.assertTrue(any(frame.source_parameters["is_onset"] for frame in labelled))
        self.assertTrue(any(frame.source_parameters["is_offset"] for frame in labelled))

    def test_small_build_audit_and_background_control(self):
        plan = json.loads(json.dumps(ste.protocol()))
        plan["evaluation_seeds"] = [6600]
        plan["suites"] = ["extended/-6", "boundary/-6", "boundary_background/-6",
                          "background/-6"]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "plan.json"
            path.write_text(json.dumps(plan))
            out = Path(td) / "out"
            with patch.object(ste, "protocol", return_value=plan):
                ste.build(path, out)
            ste.audit(out)
            report = json.loads((out / "report.json").read_text())
            background = next(e for e in report["entries"] if e["suite"] == "boundary_background/-6")
            for mode in ste.MODES:
                self.assertEqual(background["modes"][mode]["false_admissions"]["mean"], 0.0)
                attention = background["modes"][mode]["background_attention_rate"]["mean"]
                self.assertIsNotNone(attention)
                self.assertLessEqual(attention, .05)


if __name__ == "__main__":
    unittest.main()
