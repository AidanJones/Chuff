import unittest
from pathlib import Path
import tempfile
import numpy as np
from chuff_mpu.aligned_foreground import AlignedAttentionConfig, AlignedBandForegroundLearner
from chuff_mpu.band_attention import BandAttentionConfig, BandForegroundLearner


class AlignedLearnerTests(unittest.TestCase):
    def test_config_validation(self):
        for values in (dict(strategy="bad"), dict(alignment_min_scale=0),
                       dict(alignment_min_scale=1.2, alignment_max_scale=1.1),
                       dict(alignment_scale_count=2), dict(exemplar_bank_max=0)):
            with self.assertRaises(ValueError):
                AlignedAttentionConfig(**values)

    def test_cosine_strategy_matches_default_learner_on_short_stream(self):
        rng = np.random.default_rng(1)
        base = BandForegroundLearner(BandAttentionConfig())
        aligned = AlignedBandForegroundLearner(AlignedAttentionConfig(strategy="cosine"))
        for _ in range(6):
            clip = rng.normal(0, .01, 16000)
            clip[3000:3400] += .2*np.sin(2*np.pi*1000*np.arange(400)/16000)
            a, b = base.observe(clip), aligned.observe(clip)
            self.assertEqual((a.status, a.prototype_id, a.salience, a.region_start_s),
                             (b.status, b.prototype_id, b.salience, b.region_start_s))

    def test_alignment_and_multi_banks_do_not_merge_distinct_prototypes(self):
        model = AlignedBandForegroundLearner(AlignedAttentionConfig(strategy="aligned_multi"))
        embedding = np.zeros((3, 32), np.float32)
        embedding[:, 0] = 1
        a = embedding.ravel() / np.linalg.norm(embedding)
        b = np.zeros((3, 32), np.float32); b[:, -1] = 1; b = b.ravel() / np.linalg.norm(b)
        model._shadow = None
        self.assertEqual(model._remember(a, 2).status, "candidate")
        model._tick = 4
        self.assertEqual(model._remember(a, 2).status, "learned")
        first_id = model._patterns[0].identifier
        model._tick = 6
        result = model._remember(b, 2)
        self.assertEqual(result.status, "candidate")
        self.assertEqual(model.memory_size, 1)
        self.assertEqual(model._remember(a, 2).prototype_id, first_id)
        self.assertEqual(model._remember(a, 2).status, "recognised")
        self.assertGreaterEqual(len(model._patterns[0].bank), 1)

    def test_recorded_speech_scene_is_deterministic_and_source_disjoint(self):
        from chuff_mpu.sim import aligned_recorded_experiment as are
        from chuff_mpu.sim.scene import SceneConfig
        bank, records = are.load_speech_bank(
            Path(__file__).resolve().parents[2] / "papers/data/extended-recorded/catalog.json",
            Path(__file__).resolve().parents[2] / "data/cache/extended")
        self.assertEqual(len(bank), len(records))
        self.assertGreaterEqual(len({record["source_group"] for record in records}), 2)
        settings = SceneConfig(rounds=30, collect_stems=True, snr_db=-6,
                               snr_reference="post_residual", nuisance_probability=0,
                               event_probability=.35)
        first = list(are.RecordedSpeechVariantScene(7800, settings, environment_seed=1007800,
            transform="pitch_duration", audio_bank=bank))
        second = list(are.RecordedSpeechVariantScene(7800, settings, environment_seed=1007800,
            transform="pitch_duration", audio_bank=bank))
        self.assertTrue(all(np.array_equal(a.audio, b.audio) for a, b in zip(first, second)))
        labelled = [frame for frame in first if frame.label is not None]
        self.assertTrue(labelled)
        self.assertTrue(all(frame.source_parameters["pitch_ratio"] > 0
                            for frame in labelled))

    def test_persistence_round_trip_preserves_banks_and_ids(self):
        model = AlignedBandForegroundLearner(AlignedAttentionConfig(strategy="aligned_multi"))
        embedding = np.zeros((3, 32), np.float32); embedding[:, 0] = 1
        a = embedding.ravel() / np.linalg.norm(embedding)
        model._tick = 1
        model._remember(a, 2)
        model._tick = 3
        model._remember(a, 2)
        model._tick = 5
        model._remember(a, 2)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "aligned.npz"
            model.save(path)
            loaded = AlignedBandForegroundLearner.load(path)
        self.assertEqual(loaded.memory_size, model.memory_size)
        self.assertEqual(loaded._next_id, model._next_id)
        self.assertEqual([p.identifier for p in loaded._patterns], [p.identifier for p in model._patterns])
        self.assertEqual([len(p.bank) for p in loaded._patterns], [len(p.bank) for p in model._patterns])
        self.assertEqual(loaded.settings, model.settings)


if __name__ == "__main__":
    unittest.main()
