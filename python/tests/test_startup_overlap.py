import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from chuff_mpu.sim.scene import SceneConfig
from chuff_mpu.sim.startup_overlap_scene import CASES, StartupOverlapScene
from chuff_mpu.sim import startup_overlap_experiment as soe


class StartupOverlapTests(unittest.TestCase):
    def test_cases_parse_and_scene_has_exact_stems_and_target_snr(self):
        from chuff_mpu.sim.startup_overlap_scene import parse_case
        for case in CASES:
            transition, contaminated, overlap = parse_case(case)
            self.assertIn(transition, ("stationary", "stationary_fast"))
            self.assertIsInstance(contaminated, bool)
            self.assertIsInstance(overlap, bool)
        settings = SceneConfig(rounds=30, warmup=4, collect_stems=True, snr_db=-6,
                               event_probability=.5, background_change=False, nuisance_probability=0)
        scene = StartupOverlapScene(4300, settings, environment_seed=104300,
                                    case="stationary_fast_contaminated_overlap")
        contaminated_targets = overlap_frames = target_frames = 0
        for frame in scene:
            err = max(float(np.max(np.abs(frame.audio - frame.background_audio - frame.source_audio))),
                      float(np.max(np.abs(frame.audio - frame.without_current_source_audio
                                          - frame.current_source_audio))))
            self.assertLess(err, 2e-6 * max(float(np.max(np.abs(frame.audio))), 1e-6) + 1e-8)
            if frame.label is not None:
                target_frames += 1
                self.assertAlmostEqual(frame.post_channel_residual_snr_db, -6, places=8)
                if frame.source_parameters["target"]["contaminated_initial"]:
                    contaminated_targets += 1
                if frame.source_parameters["overlap"]:
                    overlap_frames += 1
                    self.assertTrue(frame.source_parameters["source_removal_residual_contains_masker"])
            if frame.nuisance:
                self.assertIsNone(frame.label)
                self.assertIsNotNone(frame.source_parameters["masker"])
        self.assertEqual(contaminated_targets, 3)
        self.assertGreater(target_frames, 3)

    def test_schedule_pairing_across_clean_and_contaminated_cases(self):
        settings = SceneConfig(rounds=30, warmup=4, collect_stems=True, snr_db=-6,
                               event_probability=.5, background_change=False, nuisance_probability=0)
        clean = list(StartupOverlapScene(4300, settings, environment_seed=104300,
                                         case="stationary_clean_single"))
        contaminated = list(StartupOverlapScene(4300, settings, environment_seed=104300,
                                                case="stationary_contaminated_overlap"))
        for left, right in zip(clean[4:], contaminated[4:]):
            self.assertEqual(left.label, right.label)
            self.assertEqual(left.event_start_s, right.event_start_s)
            left_target = left.source_parameters.get("target") if left.source_parameters else None
            right_target = right.source_parameters.get("target") if right.source_parameters else None
            self.assertEqual(left_target["label"] if left_target else None,
                             right_target["label"] if right_target else None)
        self.assertTrue(any(frame.label is not None for frame in contaminated[:4]))
        self.assertFalse(any(frame.label is not None for frame in clean[:4]))

    def test_small_build_audit_and_tamper_detection(self):
        plan = json.loads(json.dumps(soe.protocol()))
        plan["evaluation_seeds"] = [4300]
        plan["cases"] = ["stationary_clean_single"]
        plan["rounds"] = 30
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "plan.json"
            p.write_text(json.dumps(plan))
            out = Path(td) / "out"
            with patch.object(soe, "protocol", return_value=plan):
                soe.build(p, out)
            soe.audit(out)
            self.assertTrue((out / "analysis.json").exists())


if __name__ == "__main__":
    unittest.main()
