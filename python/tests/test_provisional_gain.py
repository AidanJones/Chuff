from pathlib import Path
import tempfile
import json
import unittest

import numpy as np

from chuff_mpu.attention import Observation
from chuff_mpu.guarded_gain import GuardedGainForegroundLearner
from chuff_mpu.provisional_gain import (ProvisionalGuardedGainConfig,
                                         ProvisionalGuardedGainForegroundLearner)
from chuff_mpu.sim.scene import SceneConfig
from chuff_mpu.sim.transition_scene import TransitionScene


class ProvisionalGainTests(unittest.TestCase):
    def test_config_validation(self):
        for values in (dict(abrupt_cv_threshold=.10), dict(abrupt_cv_threshold=11.),
                       dict(broadband_entropy_threshold=-.1), dict(broadband_entropy_threshold=1.1)):
            with self.assertRaises(ValueError):
                ProvisionalGuardedGainConfig(**values)

    def test_band_entropy_separates_tonal_and_broadband_embeddings(self):
        model = ProvisionalGuardedGainForegroundLearner()
        tonal = np.zeros((3, 32), np.float32)
        tonal[:, 0] = 1/np.sqrt(3)
        tonal = tonal.ravel()
        broad = np.zeros((3, 32), np.float32)
        broad[:] = 1/np.sqrt(3*32)
        broad = broad.ravel()
        self.assertLess(model._band_entropy(tonal), .1)
        self.assertGreater(model._band_entropy(broad), .95)
        zero = np.zeros(96, np.float32)
        self.assertEqual(model._band_entropy(zero), 0.0)

    def test_moderate_deferral_allows_only_broadband_candidate(self):
        model = ProvisionalGuardedGainForegroundLearner()
        model.gain_uncertain = True
        model._compensate = False
        model._tick = 5
        model._shadow_observation = Observation("background")
        broad = np.ones(96, np.float32) / np.sqrt(96)
        tonal = np.zeros(96, np.float32)
        tonal[0] = 1.0
        model._defer_moderate_gate = True
        self.assertTrue(model._admission_allowed(broad))
        self.assertFalse(model.admission_check_required)
        model._defer_moderate_gate = True
        self.assertFalse(model._admission_allowed(tonal))
        self.assertTrue(model.admission_check_required)
        self.assertEqual(model.held_admissions, 1)

    def test_salience_region_embedding_match_guarded_and_probe_isolation(self):
        scene = TransitionScene(2404, SceneConfig(rounds=34, nuisance_probability=0, background_change=False),
                                environment_seed=102404, case="stationary")
        guarded, provisional = GuardedGainForegroundLearner(), ProvisionalGuardedGainForegroundLearner()
        for frame in scene:
            a, b = guarded.observe(frame.audio), provisional.observe(frame.audio)
            self.assertEqual((a.salience, a.region_start_s, a.region_stop_s),
                             (b.salience, b.region_start_s, b.region_stop_s))
            if a.embedding is not None:
                np.testing.assert_array_equal(a.embedding, b.embedding)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "provisional.npz"
            provisional.save(path)
            loaded = ProvisionalGuardedGainForegroundLearner.load(path)
            self.assertFalse(loaded.abrupt_uncertainty_active)
            self.assertFalse(loaded.moderate_activation_deferred)

    def test_experiment_build_and_audit_small(self):
        from unittest.mock import patch
        from chuff_mpu.sim import provisional_transition_experiment as pte
        plan = json.loads(json.dumps(pte.protocol()))
        plan["evaluation_seeds"] = [4200]
        plan["cases"] = ["stationary"]
        plan["kinds"] = ["positive", "control"]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "plan.json"
            p.write_text(json.dumps(plan))
            out = Path(td) / "out"
            with patch.object(pte, "protocol", return_value=plan):
                pte.build(p, out)
            pte.audit(out)
            self.assertTrue((out / "analysis.json").exists())


if __name__ == "__main__":
    unittest.main()
