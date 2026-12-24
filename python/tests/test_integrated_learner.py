import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from chuff_mpu.aligned_foreground import AlignedAttentionConfig, AlignedBandForegroundLearner
from chuff_mpu.band_attention import BandAttentionConfig, BandForegroundLearner
from chuff_mpu.integrated_foreground import IntegratedBandForegroundLearner, IntegratedConfig
from chuff_mpu.sustained_attention import SustainedBandForegroundLearner, SustainedConfig
from chuff_mpu.sim import integrated_recorded_experiment as ire


def synthetic_bank():
    bank = {"development": {}, "evaluation": {}, "records": {}}
    durations = {"speech": .30, "footsteps": .40, "sustained_alarm": .50}
    for split in ("development", "evaluation"):
        for index, name in enumerate(ire.SELECTION[split]):
            category = ("speech" if name.endswith(".wav") else
                        "footsteps" if "freesound" in name else "sustained_alarm")
            seconds = durations[category]
            t = np.arange(int(seconds * 16000)) / 16000
            signal = .05 * np.sin(2 * np.pi * (550 + 240 * index) * t)
            bank[split][name] = signal
            bank["records"][name] = dict(filename=name, category=category, split=split,
                source_group=f"{category}:{split}:{index}", sha256=("c" + str(index)) * 32,
                bytes=1, duration_s=seconds, samples=len(signal))
    background = {f"bg{i}.wav": np.random.default_rng(i).normal(0, .02, 5 * 16000)
                  for i in range(2)}
    clips = [dict(filename=f"bg{i}.wav", category=("rain" if i == 0 else "helicopter"),
                  sha256=("d" + str(i)) * 32) for i in range(2)]
    return bank, background, clips


class IntegratedLearnerTests(unittest.TestCase):
    def test_config_defaults_and_validation(self):
        config = IntegratedConfig()
        self.assertEqual(config.strategy, "aligned_multi")
        self.assertEqual(config.evidence_sightings, 2)
        self.assertEqual(config.exemplar_bank_max, 4)
        self.assertEqual(IntegratedBandForegroundLearner.FEATURE_SCHEMA,
                         "chuff.foreground.integrated-band.v1")
        for values in (dict(strategy="bad"), dict(alignment_scale_count=2),
                       dict(exemplar_bank_max=0), dict(evidence_sightings=0),
                       dict(min_band_entropy=-.1), dict(max_peak_band_fraction=1.1),
                       dict(max_temporal_cosine=-.01)):
            with self.assertRaises(ValueError):
                IntegratedConfig(**values)
        self.assertEqual(IntegratedBandForegroundLearner.FEATURE_SCHEMA,
                         "chuff.foreground.integrated-band.v1")

    def test_defaults_and_baseline_schemas_unchanged(self):
        self.assertEqual(BandForegroundLearner.FEATURE_SCHEMA, "chuff.foreground.band-contrast.v1")
        self.assertEqual(SustainedBandForegroundLearner.FEATURE_SCHEMA,
                         "chuff.foreground.sustained-band.v1")
        self.assertEqual(AlignedBandForegroundLearner.FEATURE_SCHEMA,
                         "chuff.foreground.aligned-band.v1")
        self.assertEqual(BandAttentionConfig().match_distance, .18)
        self.assertEqual(SustainedConfig().background_adapt_windows, 3)
        self.assertEqual(IntegratedConfig().confirmations, 2)

    def test_zero_absent_and_merging_gate_controls(self):
        model = IntegratedBandForegroundLearner(IntegratedConfig())
        self.assertFalse(model._evidence_gate(np.zeros(96, dtype=np.float32)))
        self.assertFalse(model._evidence_gate(np.zeros(95, dtype=np.float32)))
        self.assertFalse(model._evidence_gate(np.full(96, np.nan, dtype=np.float32)))
        self.assertFalse(model._evidence_gate(np.ones(96, dtype=np.float32) / np.sqrt(96)))
        def spread_a():
            segments = np.stack([np.linspace(.8, 1.2, 32),
                                 np.linspace(1.2, .8, 32),
                                 np.sin(np.linspace(.2, 2.8, 32)) + 1.6])
            vector = segments.astype(np.float32).ravel()
            return vector / np.linalg.norm(vector)
        def spread_b():
            segments = np.zeros((3, 32), dtype=np.float32)
            for index, values in enumerate((np.linspace(.5, 1.5, 8), np.linspace(1.5, .5, 8),
                                            np.sin(np.linspace(.3, 2.7, 8)) + 1.5)):
                segments[index, -8:] = values
            vector = segments.ravel()
            return vector / np.linalg.norm(vector)
        a = spread_a(); b = spread_b()
        self.assertTrue(model._evidence_gate(a))
        self.assertTrue(model._evidence_gate(b))
        model._tick = 4
        first = model._remember(a, 2.0)
        self.assertEqual(first.status, "candidate")
        model._tick = 8
        second = model._remember(a, 2.0)
        self.assertEqual(second.status, "learned")
        model._tick = 12
        self.assertEqual(model._remember(b, 2.0).status, "candidate")
        self.assertEqual(model.memory_size, 1)
        self.assertEqual(model._remember(a, 2.0).status, "recognised")

    def test_persistence_roundtrip_banks_rejections_and_reload(self):
        model = IntegratedBandForegroundLearner(IntegratedConfig(strategy="aligned_multi"))
        model._recent_attention = [True, False]
        segments = np.stack([np.linspace(.8, 1.2, 32),
                             np.linspace(1.2, .8, 32),
                             np.sin(np.linspace(.2, 2.8, 32)) + 1.6])
        a = segments.astype(np.float32).ravel() / np.linalg.norm(segments)
        model._tick = 4
        model._remember(a, 2.0)
        model._tick = 8
        model._remember(a, 2.0)
        self.assertEqual(model.memory_size, 1)
        self.assertGreaterEqual(len(model._patterns[0].bank), 1)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "integrated.npz"
            model.save(path)
            loaded = IntegratedBandForegroundLearner.load(path)
            self.assertEqual(loaded.memory_size, model.memory_size)
            self.assertEqual(loaded._next_id, model._next_id)
            self.assertEqual(loaded.settings, model.settings)
            self.assertEqual([len(p.bank) for p in loaded._patterns],
                             [len(p.bank) for p in model._patterns])
            with np.load(path, allow_pickle=False) as data:
                original = {name: data[name].copy() for name in data.files}
            metadata = json.loads(original["metadata"].item())
            metadata["schema"] = "wrong"
            np.savez(path, **{**original, "metadata": np.array(json.dumps(metadata))})
            with self.assertRaises(ValueError):
                IntegratedBandForegroundLearner.load(path)
            zero = np.zeros_like(original["features"])
            np.savez(path, **{**original, "features": zero})
            with self.assertRaises(ValueError):
                IntegratedBandForegroundLearner.load(path)

    def test_small_build_audit_and_source_deletion_probe_records(self):
        bank, background, clips = synthetic_bank()
        base = ire.protocol()
        plan = dict(base, development_seeds=[8400], evaluation_seeds=[8500],
                    suites=["benchmark/recorded/-6/positive", "robustness/nuisance/-6/control"])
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
            with patch.object(ire, "protocol", return_value=plan), \
                    patch.object(ire, "load_full_extended", return_value=bank), \
                    patch.object(ire, "load_backgrounds", return_value=(background, clips)):
                ire.build(protocol_path, extended_path, td, output)
            ire.audit(output)
            summary = json.loads((output / "summary.json").read_text())
            self.assertTrue(any(row["split"] == "evaluation" for row in summary))
            self.assertTrue(any("evidence_rejections" in row["diagnostics"]["integrated"]
                                for row in summary))
            report = json.loads((output / "report.json").read_text())
            self.assertTrue(all("integrated_minus_" + name in entry["contrasts"]
                                for entry in report["entries"] for name in ire.BASELINES))


if __name__ == "__main__":
    unittest.main()
