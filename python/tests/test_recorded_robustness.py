import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from chuff_mpu.sim import recorded_robustness as rr


def synthetic_bank():
    sr = 16000
    bank = {"development": {}, "evaluation": {}, "records": {}}
    duration_map = {"speech": .30, "footsteps": .50, "sustained_alarm": .65}
    for split in ("development", "evaluation"):
        for index, name in enumerate(rr.SELECTION[split]):
            category = bank_category = name
            if name.endswith(".wav"):
                category = "speech"
            elif "freesound" in name:
                category = "footsteps"
            else:
                category = "sustained_alarm"
            seconds = duration_map[category]
            t = np.arange(int(seconds * sr)) / sr
            signal = .05 * np.sin(2 * np.pi * (500 + 250 * index) * t)
            bank[split][name] = signal
            bank["records"][name] = dict(filename=name, category=category, split=split,
                source_group=f"{category}:{split}:{index}", sha256=("a" + str(index)) * 32,
                bytes=1, duration_s=seconds, samples=len(signal))
    background = {f"bg{i}.wav": np.random.default_rng(i).normal(0, .02, 5 * sr)
                  for i in range(2)}
    clips = [dict(filename=f"bg{i}.wav", category=("rain" if i == 0 else "helicopter"),
                  sha256=("b" + str(i)) * 32) for i in range(2)]
    return bank, background, clips


class RecordedRobustnessTests(unittest.TestCase):
    def test_suite_scenes_have_expected_fault_controls_and_overlap(self):
        bank, background, _ = synthetic_bank()
        subset = rr.subset_bank(bank, "development")
        frames, info = rr.changed_positive_scene(8200, "development", subset, background)
        self.assertTrue(frames and any(f.active_episodes for f in frames))
        self.assertFalse(any(f.nuisance for f in frames))
        frames, info = rr.stationary_hum_scene(8200, "development", subset, background)
        self.assertTrue(frames and all(not f.active_episodes for f in frames))
        self.assertTrue(any(f.background_changed for f in frames))
        self.assertGreater(float(np.max(np.abs(frames[0].audio))), .01)
        frames, info = rr.nuisance_scene(8200, "development", subset, background) if hasattr(rr, "nuisance_scene") else rr._nuisance_frames(8200, "development", subset, background)
        self.assertEqual(sum(f.nuisance for f in frames), len(info["events"]))
        self.assertTrue(all(not f.active_episodes for f in frames))
        frames, info = rr.overlap_scene(8200, "development", subset, background)
        overlap_counts = [len(f.active_episodes) for f in frames]
        self.assertIn(2, overlap_counts)
        self.assertTrue(any(len(f.active_episodes) == 1 for f in frames))
        self.assertEqual(len(info["episodes"]), 12)
        self.assertTrue(all(ep["occurrence"] in (1, 2, 3) for ep in info["episodes"]))

    def test_small_build_audit_and_row_derived_metrics(self):
        bank, background, clips = synthetic_bank()
        base = rr.protocol()
        plan = dict(base, development_seeds=[8200], evaluation_seeds=[8300])
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            protocol_path = td / "protocol.json"
            protocol_path.write_text(json.dumps(plan))
            extended_path = td / "extended.json"
            extended_path.write_text("{}")
            for split, path in plan["background_catalogs"].items():
                (td / Path(path).name).write_text("{}")
            plan["background_catalogs"] = {
                split: str(td / Path(path).name)
                for split, path in plan["background_catalogs"].items()}
            protocol_path.write_text(json.dumps(plan))
            output = td / "archive"
            with patch.object(rr, "protocol", return_value=plan), \
                    patch.object(rr, "load_full_extended", return_value=bank), \
                    patch.object(rr, "load_backgrounds", return_value=(background, clips)):
                rr.build(protocol_path, extended_path, td, output)
            rr.audit(output)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(len(report["entries"]), len(rr.SUITES))
            self.assertTrue(all(mode in report["entries"][0]["modes"] for mode in rr.MODES))
            rows_path = output / "observations.jsonl.gz"
            self.assertTrue(rows_path.exists())
            (output / "report.md").write_text("tampered")
            with self.assertRaises(AssertionError):
                rr.audit(output)

    def test_evidence_features_and_summary(self):
        vector = np.zeros(96, dtype=np.float32)
        vector[0] = 1.0
        vector[32] = 1.0
        vector[64] = 1.0
        entropy, peak, cosine = rr._evidence_features(vector)
        self.assertAlmostEqual(cosine, 1.0, places=5)
        self.assertGreaterEqual(entropy, 0)
        self.assertGreater(peak, 0)
        bank, background, _ = synthetic_bank()
        subset = rr.subset_bank(bank, "evaluation")
        rows, _ = rr.run_stream(8300, "evaluation", "overlap/-6/positive", rr.protocol(), subset, background)
        summary = rr.summarize_rows(rows)
        self.assertEqual(summary["suite"], "overlap/-6/positive")
        self.assertTrue(all("episode_detection_rate" in summary["modes"][m]["rates"] for m in rr.MODES))


if __name__ == "__main__":
    unittest.main()
