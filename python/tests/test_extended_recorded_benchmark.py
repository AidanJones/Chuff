import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from chuff_mpu.sim import extended_recorded_benchmark as erb


def synthetic_inputs():
    sr = 16000
    bank = {"development": {}, "evaluation": {}, "records": {}}
    for split in ("development", "evaluation"):
        for index, (name, category, seconds) in enumerate((
                (f"{split}_speech.wav", "speech", .40),
                (f"{split}_alarm.ogg", "sustained_alarm", 1.30))):
            t = np.arange(int(seconds * sr)) / sr
            signal = .05 * np.sin(2 * np.pi * (600 + 300 * index) * t)
            bank[split][name] = signal
            bank["records"][name] = dict(filename=name, category=category, split=split,
                source_group=f"{category}:{split}:{index}", sha256="x" * 64,
                bytes=1, duration_s=seconds, samples=len(signal))
    bg = {"bg_clean.wav": np.random.default_rng(1).normal(0, .02, 5 * sr),
          "bg_other.wav": np.random.default_rng(2).normal(0, .02, 5 * sr)}
    clips = [dict(filename="bg_clean.wav", category="rain", sha256="a" * 64),
             dict(filename="bg_other.wav", category="helicopter", sha256="b" * 64)]
    return bank, bg, clips


class ExtendedRecordedBenchmarkTests(unittest.TestCase):
    def test_scene_plays_full_clips_and_control_is_background_only(self):
        bank, background, _ = synthetic_inputs()
        scene = erb.ExtendedRecordedScene(8000, "development", condition="recorded",
            snr_db=-6, control=False, bank=bank, background_audio=background)
        self.assertEqual(len(scene.episodes), 3 * 2)
        # Each of two clips appears three times at its complete resampled length.
        for episode in scene.episodes:
            self.assertAlmostEqual(episode["duration_s"],
                len(bank["development"][episode["recording_id"]]) / 16000)
        self.assertTrue(any(frame.label is not None for frame in scene))
        self.assertTrue(all(frame.label is None or frame.source_parameters["recording_id"] == frame.label
                            for frame in scene))
        control = erb.ExtendedRecordedScene(8000, "development", condition="recorded",
            snr_db=-6, control=True, bank=bank, background_audio=background)
        self.assertEqual(len(scene), len(control))
        self.assertTrue(all(frame.label is None and np.max(np.abs(frame.source_audio)) == 0
                            for frame in control))
        changed = erb.ExtendedRecordedScene(8001, "development", condition="changed",
            snr_db=-6, control=False, bank=bank, background_audio=background)
        self.assertTrue(any(frame.background_changed for frame in changed))

    def test_small_build_audit_and_tamper_detection(self):
        bank, background, bg_clips = synthetic_inputs()
        full_protocol = erb.protocol()
        plan = dict(full_protocol, development_seeds=[8000], evaluation_seeds=[8100],
                    suites=["recorded/-6/positive", "recorded/-6/control"])
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            protocol_path = td / "protocol.json"
            protocol_path.write_text(json.dumps(plan))
            extended_path = td / "extended.json"
            extended_path.write_text("{}")
            for split, path in plan["background_catalogs"].items():
                (td / Path(path).name).write_text("{}")
            # redirect the protocol's input paths to the temp files that exist
            plan["background_catalogs"] = {
                split: str(td / Path(path).name)
                for split, path in plan["background_catalogs"].items()}
            protocol_path.write_text(json.dumps(plan))
            output = td / "archive"
            with patch.object(erb, "protocol", return_value=plan), \
                    patch.object(erb, "load_full_extended", return_value=bank), \
                    patch.object(erb, "load_backgrounds", return_value=(background, bg_clips)):
                erb.build(protocol_path, extended_path, td, output)
            erb.audit(output)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(len(report["entries"]), 2)
            self.assertTrue((output / "observations.jsonl.gz").exists())
            # tamper detection
            (output / "report.md").write_text("tampered")
            with self.assertRaises(AssertionError):
                erb.audit(output)

    def test_analysis_markdown_and_audit_recompute(self):
        bank, background, bg_clips = synthetic_inputs()
        rows, info = erb.run_stream(8100, "evaluation", "recorded/-6/positive",
            erb.protocol(), bank, background)
        summary = erb.summarize_rows(rows)
        self.assertEqual(summary["seed"], 8100)
        self.assertTrue(all(mode in summary["modes"] for mode in erb.MODES))
        self.assertEqual(sum(info["episodes"][i]["occurrence"] for i in range(6)), 6 * 2)
        report = erb.analysis([summary])
        text = erb.markdown(report)
        self.assertIn("Extended recorded full-duration benchmark", text)
        self.assertIn("quiet_band", text)


if __name__ == "__main__":
    unittest.main()
