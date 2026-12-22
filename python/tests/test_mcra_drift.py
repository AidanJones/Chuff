import unittest
import numpy as np
from chuff_mpu.published_attention import MCRAConfig
from chuff_mpu.sim.mcra_drift import TracedMCRA, _close


class McraDriftTests(unittest.TestCase):
    def test_close_is_tolerant_for_float_traces_only(self):
        self.assertTrue(_close({"a": 1.0}, {"a": 1.0 + 1e-12}))
        self.assertFalse(_close({"a": 1.0}, {"a": 1.1}))
        self.assertTrue(_close([1, "x"], [1, "x"]))

    def test_traced_mcra_records_state_and_validates_shape(self):
        model = TracedMCRA(MCRAConfig())
        rng = np.random.default_rng(0)
        for _ in range(4):
            model.observe(rng.normal(0, .01, 16000))
        self.assertEqual(len(model.state_trace), 4)
        last = model.state_trace[-1]
        self.assertIn("noise", last)
        self.assertIn("presence_mean", last)
        self.assertIn("smooth_over_noise", last)
        self.assertTrue(np.isfinite(last["noise"]["mean"]))
        with self.assertRaises(ValueError):
            model.observe(np.zeros(10))


if __name__ == "__main__":
    unittest.main()
