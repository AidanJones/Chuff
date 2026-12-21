"""Matched context-change audio scenes, waveform frontend, archive and audit."""

from copy import deepcopy
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from chuff_mpu.context_audio import (WaveformObservation, WaveformTokenConfig,
                                     WaveformTokenFrontend, fit_templates)
from chuff_mpu.sim import context_audio_experiment as cae
from chuff_mpu.sim.audit_context_audio import audit
from chuff_mpu.sim.context_audio_scene import (
    CASES, CHANGE_STEP, PHASE_LENGTH, SOURCE_LABELS, TOKEN_BY_LABEL, WARMUP,
    ContextAudioScene, identity_profile, phase_of, token_program)
from chuff_mpu.sim.scene import SceneConfig


def small_plan():
    plan = deepcopy(cae.protocol())
    plan.update(cases=["unchanged", "known_context", "source_change"],
                evaluation=dict(plan["evaluation"], seeds=[3500, 3501]),
                training=dict(plan["training"], source_seeds=[3200],
                              identity_count=1),
                phase_length=8,
                recovery=dict(plan["recovery"], window=4))
    return plan


class ContextAudioSceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = cae.protocol()
        cls.settings = cae.scene_settings(cls.plan, "positive")

    def test_token_programs_pair_nuisance_schedules_and_keep_rules_phase_specific(self):
        seed = 3500
        base = token_program("unchanged", seed, self.plan["namespace"])
        for case in ("background_change", "channel_change", "source_change"):
            self.assertEqual(token_program(case, seed, self.plan["namespace"]), base)
        known = token_program("known_context", seed, self.plan["namespace"])
        self.assertEqual(known[:WARMUP], [None] * WARMUP)
        self.assertEqual([TOKEN_BY_LABEL[label] for label in known[WARMUP:WARMUP + PHASE_LENGTH]],
                         [[0, 1, 2][index % 3] for index in range(PHASE_LENGTH)])
        middle = known[WARMUP + PHASE_LENGTH:WARMUP + 2 * PHASE_LENGTH]
        self.assertEqual([TOKEN_BY_LABEL[label] for label in middle],
                         [[0, 2, 1][index % 3] for index in range(PHASE_LENGTH)])
        self.assertEqual(token_program("joint_change", seed, self.plan["namespace"])[:WARMUP], [None] * WARMUP)
        self.assertEqual(token_program("joint_change", seed, self.plan["namespace"])[WARMUP + 2 * PHASE_LENGTH:],
                         token_program("known_context", seed, self.plan["namespace"])[WARMUP + 2 * PHASE_LENGTH:])
        unsupported = token_program("unsupported_rule", seed, self.plan["namespace"])
        expected = [0, 1, 2, 0, 2, 1]
        self.assertEqual([TOKEN_BY_LABEL[label] for label in
                          unsupported[WARMUP + PHASE_LENGTH:WARMUP + 2 * PHASE_LENGTH]],
                         [expected[i % len(expected)] for i in range(PHASE_LENGTH)])
        stochastic = token_program("stochastic", seed, self.plan["namespace"])
        self.assertEqual(stochastic,
                         token_program("stochastic", seed, self.plan["namespace"]))
        self.assertTrue(any(stochastic[i] != token_program("known_context", seed, self.plan["namespace"])[i]
                            for i in range(WARMUP + PHASE_LENGTH, WARMUP + 2 * PHASE_LENGTH)))
        self.assertTrue(all(label is None for label in token_program("known_context", seed, 911, control=True)))
        self.assertEqual(phase_of(0), -1)
        self.assertEqual(phase_of(WARMUP), 0)
        self.assertEqual(phase_of(CHANGE_STEP), 1)
        self.assertEqual(phase_of(CHANGE_STEP + PHASE_LENGTH), 2)

    def test_training_and_evaluation_source_identities_are_disjoint(self):
        self.assertNotEqual(identity_profile("train", 0), identity_profile("evaluation", 0))
        for profile_set in ("train", "evaluation"):
            profile = identity_profile(profile_set, 3)
            self.assertEqual(profile["profile_set"], profile_set)
            self.assertGreater(profile["pitch"], 0)
        plan = self.plan
        self.assertTrue(set(plan["training"]["source_seeds"]).isdisjoint(plan["evaluation"]["seeds"]))
        self.assertEqual(plan["training"]["identity_count"] + plan["evaluation"]["identity_count"], 14)

    def test_matched_scenes_share_audio_before_change_and_divergence_after(self):
        seed, env = 3500, 203500
        scenes = {
            case: ContextAudioScene(seed, self.settings, environment_seed=env, case=case,
                                    profile_set="evaluation", identity_index=0)
            for case in ("unchanged", "background_change", "channel_change", "source_change")
        }
        frames = {case: list(scene) for case, scene in scenes.items()}
        self.assertEqual(len(frames["unchanged"]), WARMUP + 3 * PHASE_LENGTH)
        for step in range(CHANGE_STEP):
            for case in ("background_change", "channel_change", "source_change"):
                np.testing.assert_array_equal(frames[case][step].audio, frames["unchanged"][step].audio)
        for case in ("background_change", "channel_change", "source_change"):
            self.assertFalse(np.array_equal(frames[case][CHANGE_STEP].audio, frames["unchanged"][CHANGE_STEP].audio))
        for frame in frames["source_change"][CHANGE_STEP:]:
            self.assertTrue(frame.source_parameters["source_changed"])
            self.assertNotEqual(frame.source_parameters["source_shift"], 1.0)
        for frame in frames["unchanged"][CHANGE_STEP:]:
            self.assertFalse(frame.source_parameters["source_changed"])
            self.assertEqual(frame.source_parameters["source_shift"], 1.0)
        for step in range(CHANGE_STEP, len(frames["unchanged"])):
            self.assertEqual(frames["background_change"][step].background_changed, step == CHANGE_STEP)
            self.assertFalse(frames["unchanged"][step].background_changed)
        for case_frames in frames.values():
            for frame in case_frames:
                np.testing.assert_allclose(frame.audio, frame.background_audio + frame.source_audio,
                                           atol=2e-6, rtol=3e-6)
                np.testing.assert_allclose(frame.audio,
                                           frame.without_current_source_audio + frame.current_source_audio,
                                           atol=2e-6, rtol=3e-6)

    def test_control_has_no_events_and_metadata_matches_program(self):
        scene = ContextAudioScene(3500, cae.scene_settings(self.plan, "control"),
                                  environment_seed=203500, case="known_context", control=True,
                                  profile_set="evaluation", identity_index=0)
        for frame in scene:
            self.assertIsNone(frame.label)
            self.assertIsNone(frame.active_snr_db)
        positive = ContextAudioScene(3500, self.settings, environment_seed=203500,
                                     case="known_context", profile_set="evaluation", identity_index=0)
        for step, frame in enumerate(positive):
            expected = TOKEN_BY_LABEL[token_program("known_context", 3500, self.plan["namespace"])[step]] \
                if token_program("known_context", 3500, self.plan["namespace"])[step] is not None else None
            if expected is None:
                self.assertIsNone(frame.label)
            else:
                self.assertEqual(TOKEN_BY_LABEL[frame.label], expected)
                self.assertEqual(frame.source_parameters["token"], expected)
                self.assertIsNotNone(frame.event_start_s)
                self.assertLessEqual(frame.event_stop_s - frame.event_start_s, .94 + 1 / 16000)


class WaveformFrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = small_plan()

    def test_observe_validation_warmup_and_background(self):
        frontend = WaveformTokenFrontend(WaveformTokenConfig(warmup_clips=2))
        rng = np.random.default_rng(7)
        quiet = rng.normal(0, .01, 16000)
        with self.assertRaises(ValueError):
            frontend.observe(np.zeros((2, 100)))
        with self.assertRaises(ValueError):
            frontend.observe(np.full(16000, np.nan))
        with self.assertRaises(ValueError):
            frontend.observe(np.zeros(16))
        self.assertEqual(frontend.observe(quiet).status, "calibrating")
        self.assertEqual(frontend.observe(quiet).status, "calibrating")
        observation = frontend.observe(quiet)
        self.assertEqual(observation.status, "background")
        with self.assertRaises(ValueError):
            WaveformTokenFrontend(templates=np.ones((2, 5)))

    def test_event_embedding_is_normalized_and_templates_validate(self):
        settings = SceneConfig(rounds=WARMUP + 3 * PHASE_LENGTH, duration_s=1.0, warmup=WARMUP,
                               collect_stems=True, snr_db=0.0, background_change=False,
                               nuisance_probability=0.0, event_probability=1.0)
        scene = ContextAudioScene(3500, settings, environment_seed=203500, case="unchanged",
                                  profile_set="evaluation", identity_index=0)
        frontend = WaveformTokenFrontend(WaveformTokenConfig())
        embeddings = []
        for step, frame in enumerate(scene):
            observation = frontend.observe(frame.audio)
            if step >= WARMUP and observation.embedding is not None:
                self.assertEqual(observation.status, "active")
                self.assertAlmostEqual(float(np.linalg.norm(observation.embedding)), 1.0, places=10)
                self.assertEqual(observation.embedding.shape, (3 * 32,))
                embeddings.append(observation.embedding)
        self.assertGreater(len(embeddings), 0)
        templates = fit_templates({token: [embeddings[index] for index in range(token, len(embeddings), 3)]
                                   for token in range(3)})
        self.assertEqual(templates.shape, (3, 96))
        np.testing.assert_allclose(np.linalg.norm(templates, axis=1), 1.0, rtol=1e-10)
        with self.assertRaises(ValueError):
            fit_templates({0: embeddings[:1]})
        with self.assertRaises(ValueError):
            fit_templates({0: [np.zeros(96)], 1: embeddings[:1], 2: embeddings[:1]})

    def test_templates_produce_posteriors_and_abstain_below_similarity(self):
        settings = SceneConfig(rounds=WARMUP + 3 * PHASE_LENGTH, duration_s=1.0, warmup=WARMUP,
                               collect_stems=True, snr_db=0.0, background_change=False,
                               nuisance_probability=0.0, event_probability=1.0)
        scene = ContextAudioScene(3500, settings, environment_seed=203500, case="unchanged",
                                  profile_set="evaluation", identity_index=0)
        probe_frontend = WaveformTokenFrontend(WaveformTokenConfig())
        vectors = {0: [], 1: [], 2: []}
        for frame in scene:
            observation = probe_frontend.observe(frame.audio)
            if frame.label is not None and observation.embedding is not None:
                vectors[TOKEN_BY_LABEL[frame.label]].append(observation.embedding)
        templates = fit_templates(vectors)
        frontend = WaveformTokenFrontend(WaveformTokenConfig(), templates=templates)
        scene = ContextAudioScene(3500, settings, environment_seed=203500, case="unchanged",
                                  profile_set="evaluation", identity_index=0)
        emitted = []
        for frame in scene:
            observation = frontend.observe(frame.audio)
            if observation.status == "token":
                emitted.append(observation)
                self.assertEqual(observation.token, TOKEN_BY_LABEL[frame.label])
                self.assertAlmostEqual(sum(observation.posterior), 1.0, places=10)
        self.assertGreater(len(emitted), 50)
        strict = WaveformTokenFrontend(WaveformTokenConfig(min_similarity=1.0), templates=templates)
        scene = ContextAudioScene(3500, settings, environment_seed=203500, case="unchanged",
                                  profile_set="evaluation", identity_index=0)
        statuses = {strict.observe(frame.audio).status for frame in scene}
        self.assertNotIn("token", statuses)


class ContextAudioExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = small_plan()

    def test_training_templates_and_stream_summary_contract(self):
        from chuff_mpu.context_replication import build_training
        training = build_training(self.plan)
        templates, stats = cae.train_templates(self.plan)
        self.assertEqual(templates.shape, (3, 96))
        self.assertEqual(set(stats), {"counts", "training_similarity"})
        self.assertTrue(all(count > 0 for count in stats["counts"].values()))
        rows = list(cae.run_stream(self.plan, training, 3500, "known_context", "positive", templates=templates))
        self.assertEqual(len(rows), self.plan["warmup"] + 3 * self.plan["phase_length"])
        event_rows = [row for row in rows if row["truth_token"] is not None]
        self.assertEqual(len(event_rows), 3 * self.plan["phase_length"])
        first = event_rows[0]
        self.assertEqual(first["phase"], 0)
        self.assertEqual(set(first["predictions"]), {"oracle", "waveform"})
        self.assertEqual(set(first["predictions"]["oracle"]), set(self.plan["modes"]))
        self.assertEqual(set(first["predictions"]["waveform"]), set(self.plan["modes"]))
        self.assertIsNotNone(first["probe"])
        self.assertFalse(first["probe"]["false_token"])
        summary = cae.summarize(rows, self.plan)
        self.assertEqual(summary["case"], "known_context")
        self.assertEqual(set(summary["arms"]), {"oracle", "waveform"})
        for mode in self.plan["modes"]:
            for arm in ("oracle", "waveform"):
                self.assertIn("phases", summary["arms"][arm][mode])
                self.assertIn("recovery_observations", summary["arms"][arm][mode])
        for phase in ("0", "1", "2"):
            self.assertIn(phase, summary["waveform"])
            self.assertIn(phase, summary["probe"])
        control_rows = list(cae.run_stream(self.plan, training, 3500, "unchanged", "control", templates=templates))
        control_summary = cae.summarize(control_rows, self.plan)
        self.assertEqual(control_summary["arms"], {})
        self.assertGreater(control_summary["waveform"]["0"]["frames"], 0)

    def test_offline_audit_replays_small_archive_and_detects_rehashed_tampering(self):
        small = self.plan
        with tempfile.TemporaryDirectory() as temporary, \
                patch("chuff_mpu.sim.context_audio_experiment.protocol", return_value=small), \
                patch("chuff_mpu.sim.audit_context_audio.protocol", return_value=small):
            folder = Path(temporary)
            plan_path = folder / "protocol.json"
            plan_path.write_text(json.dumps(small))
            output = folder / "result"
            cae.build(plan_path, output)
            audit(output)
            with self.assertRaises(FileExistsError):
                cae.build(plan_path, output)
            for name in ("manifest.json", "observations.jsonl.gz", "summary.json",
                         "report.json", "report.md", "templates.json"):
                self.assertTrue((output / name).exists(), name)
            self.assertEqual(len(list((output / "examples").glob("*.npz"))),
                             len(small["cases"]) * len(small["kinds"]))
            with gzip.open(output / "observations.jsonl.gz", "rt") as stream:
                rows = [json.loads(line) for line in stream]
            target = next(row for row in rows if row["predictions"])
            target["predictions"]["oracle"]["frozen"]["nll"] += .1
            with gzip.open(output / "observations.jsonl.gz", "wt") as stream:
                stream.writelines(json.dumps(row) + "\n" for row in rows)
            manifest = json.loads((output / "manifest.json").read_text())
            manifest["output_sha256"]["observations.jsonl.gz"] = cae.digest(
                (output / "observations.jsonl.gz").read_bytes())
            (output / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(AssertionError):
                audit(output)


if __name__ == "__main__":
    unittest.main()
