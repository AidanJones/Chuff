"""Rare compensated-background admission diagnosis and fresh-split check."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from chuff_mpu.attention import AttentionConfig
from chuff_mpu.band_attention import BandAttentionConfig, BandForegroundLearner
from chuff_mpu.gain_attention import SpectralGainForegroundLearner
from chuff_mpu.adaptive_gain import AdaptiveGainForegroundLearner
from chuff_mpu.sim.attention_experiment import evaluate
from chuff_mpu.sim.guarded_analysis import paired
from chuff_mpu.sim.memory_diagnostics import diagnose
from chuff_mpu.sim.provisional_transition_experiment import Guarded, Provisional
from chuff_mpu.sim.scene import SceneConfig
from chuff_mpu.sim.transition_metrics import phase_metrics
from chuff_mpu.sim.transition_scene import TransitionScene


OBSERVED_SEED = 2409
OBSERVED_CASE = "spectral_fast"
CASES = ("stationary", "stationary_fast", "spectral_fast")
MODES = ("quiet_band", "spectral_gain", "adaptive_gain", "provisional_gain")
KINDS = ("positive", "control")
SOURCE_FILES = (
    "python/src/chuff_mpu/band_attention.py",
    "python/src/chuff_mpu/gain_attention.py",
    "python/src/chuff_mpu/adaptive_gain.py",
    "python/src/chuff_mpu/guarded_gain.py",
    "python/src/chuff_mpu/provisional_gain.py",
    "python/src/chuff_mpu/sim/varied_scene.py",
    "python/src/chuff_mpu/sim/modulation_scene.py",
    "python/src/chuff_mpu/sim/transition_scene.py",
    "python/src/chuff_mpu/sim/provisional_transition_experiment.py",
    "python/src/chuff_mpu/sim/transition_metrics.py",
    "python/src/chuff_mpu/sim/memory_diagnostics.py",
    "python/src/chuff_mpu/sim/guarded_analysis.py",
    "python/src/chuff_mpu/sim/compensated_spectral_diagnostic.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def protocol():
    return dict(
        schema="chuff.compensated-spectral-protocol.v1",
        task="ch-6w4.10.4.2.4",
        observed_anomaly=dict(seed=OBSERVED_SEED, case=OBSERVED_CASE, kind="control",
                              observed_step=62, archive="papers/results/masked-events/guarded-transition-evaluation"),
        evaluation_seeds=[4400, 4401, 4402, 4403, 4404],
        frozen_before_evaluation=True,
        cases=list(CASES), kinds=list(KINDS), modes=list(MODES),
        rounds=120, snr_db=-6.0, snr_reference="post_channel_residual",
        adaptive_baselines=["quiet-band shared-noise unnormalized", "fixed spectral-gain template",
                            "adaptive mode selector", "provisional guarded guard"],
        primary=["Observed seed2409 false prototype timing/evidence reproduction",
                 "Fresh spectral_fast matched positive/control admissions, source deletion, class coverage and stationary controls"],
        uncertainty="10000 paired seed-bootstrap draws RNG731; conditional on fixed procedural sources",
        limitations=["Observed anomaly is a single seed; no tuning on seed2409",
                     "Fixed spectral template mismatch under spectrum transition; not field robustness",
                     "Procedural sources and one mixer seed per stream"],
    )


class MismatchMixin:
    def observe(self, clip):
        self._last_mismatch = None
        result = super().observe(clip)
        return result

    def _prepare_power(self, power):
        prepared = super()._prepare_power(power)
        self._last_mismatch = None
        if getattr(self, "_gain_profile", None) is not None:
            bands = self._filters @ power
            current = bands.mean(axis=1)
            profile = np.maximum(self._gain_profile, 1e-12)
            self._last_mismatch = float(np.mean(np.abs(
                10 * np.log10(np.maximum(current, 1e-12) / profile))))
        return prepared


class QuietTraced(BandForegroundLearner):
    def __init__(self, settings=None):
        super().__init__(settings)
        self.telemetry = []

    def observe(self, clip):
        result = super().observe(clip)
        self.telemetry.append(dict(gain_cv=None, gain_compensation_enabled=None,
                                   mode_switches=0, held_admissions=None, admission_support=None,
                                   admission_check_required=None, gain_uncertain=None,
                                   shadow_status=None, profile_mismatch_db=None,
                                   abrupt_uncertainty=None, moderate_deferred=None))
        return result


class SpectralTraced(MismatchMixin, SpectralGainForegroundLearner):
    def __init__(self, settings=None):
        super().__init__(settings)
        self.telemetry = []
        self._last_mismatch = None

    def observe(self, clip):
        result = super().observe(clip)
        self.telemetry.append(dict(gain_cv=self._gain_cv,
            gain_compensation_enabled=True, mode_switches=0, held_admissions=None,
            admission_support=None, admission_check_required=None, gain_uncertain=None,
            shadow_status=None, profile_mismatch_db=self._last_mismatch,
            abrupt_uncertainty=None, moderate_deferred=None))
        return result


class AdaptiveTraced(MismatchMixin, AdaptiveGainForegroundLearner):
    def __init__(self, settings=None):
        super().__init__(settings)
        self.telemetry = []
        self._last_mismatch = None

    def observe(self, clip):
        result = super().observe(clip)
        self.telemetry.append(dict(gain_cv=self._gain_cv,
            gain_compensation_enabled=self.gain_compensation_enabled,
            mode_switches=self.mode_switches, held_admissions=None,
            admission_support=None, admission_check_required=None,
            gain_uncertain=None, shadow_status=None,
            profile_mismatch_db=self._last_mismatch,
            abrupt_uncertainty=None, moderate_deferred=None))
        return result


class ProvisionalTraced(MismatchMixin, Provisional):
    def __init__(self, settings=None):
        super().__init__(settings)
        self._last_mismatch = None

    def observe(self, clip):
        result = super().observe(clip)
        # Provisional.observe already appends telemetry; add mismatch to last record.
        if self.telemetry:
            self.telemetry[-1]["profile_mismatch_db"] = self._last_mismatch
        return result


def make_learners():
    return dict(quiet_band=QuietTraced(BandAttentionConfig()),
                spectral_gain=SpectralTraced(),
                adaptive_gain=AdaptiveTraced(),
                provisional_gain=ProvisionalTraced())


def _trace_scene(seed, case, kind, settings, modes=MODES, episode_limit=None):
    learners = {m: actor for m, actor in make_learners().items() if m in modes}
    scene = TransitionScene(seed, settings, environment_seed=100000 + seed, case=case)
    rows = []
    if episode_limit is not None:
        frames = []
        for step, frame in enumerate(scene):
            if step >= episode_limit:
                break
            frames.append(frame)
        iterator = iter(frames)
    else:
        iterator = scene
    summary, rows, _ = evaluate(seed, settings, AttentionConfig(), frames=iterator,
                                learners=learners, include_baseline=False, counterfactual_probes=True)
    for row in rows:
        mode = row["mode"]
        row.update(suite=case + "/" + kind, phase=scene.phase(row["step"]))
        if row["step"] < len(learners[mode].telemetry):
            row.update(learners[mode].telemetry[row["step"]])
    return scene, rows


def observed_diagnostic(archive_root, output_observed):
    rows = []
    with gzip.open(Path(archive_root) / "observations.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["suite"] == OBSERVED_CASE + "/control" and row["seed"] == OBSERVED_SEED:
                rows.append(row)
    false = [row for row in rows if row["truth"] is None and row["status"] == "learned"]
    # Reproduce timing/evidence from the archived frozen evaluation.
    result = dict(seed=OBSERVED_SEED, case=OBSERVED_CASE, false_admissions=[
        dict(mode=row["mode"], step=row["step"], prototype_id=row["prototype_id"],
             gain_cv=row.get("gain_cv"), gain_compensation_enabled=row.get("gain_compensation_enabled"),
             gain_uncertain=row.get("gain_uncertain"), shadow_status=row.get("shadow_status"),
             salience=row["salience"], memory_size=row["memory_size"])
        for row in false],
        surroundings=[dict(mode=row["mode"], step=row["step"], status=row["status"],
                            gain_cv=row.get("gain_cv"), gain_compensation_enabled=row.get("gain_compensation_enabled"),
                            gain_uncertain=row.get("gain_uncertain"), shadow_status=row.get("shadow_status"),
                            admission_check_required=row.get("admission_check_required"),
                            held_admissions=row.get("held_admissions"), salience=row["salience"])
                     for row in rows if 58 <= row["step"] <= 66])
    # Short trace on the observed seed to record fixed-template mismatch around the event.
    settings = SceneConfig(rounds=120, collect_stems=True, snr_reference="post_residual",
                           snr_db=-6, background_change=False, nuisance_probability=0, event_probability=0)
    scene = TransitionScene(OBSERVED_SEED, settings, environment_seed=100000 + OBSERVED_SEED, case=OBSERVED_CASE)
    actors = make_learners()
    trace_rows = []
    for step, frame in enumerate(scene):
        for mode, actor in actors.items():
            result_obs = actor.observe(frame.audio)
            if 54 <= step <= 68:
                record = dict(step=step, mode=mode, status=result_obs.status,
                              salience=result_obs.salience, prototype_id=result_obs.prototype_id)
                record.update(actor.telemetry[-1])
                trace_rows.append(record)
    # Verify archived guarded rows for steps58-66 match replayed guarded rows.
    archived_guarded = {row["step"]: row for row in rows if row["mode"] == "guarded_gain"}
    replayed_guarded = {row["step"]: row for row in trace_rows
                        if row["mode"] == "guarded_gain" and 58 <= row["step"] <= 66}
    for step, row in replayed_guarded.items():
        archived = archived_guarded[step]
        assert row["status"] == archived["status"]
        assert row["prototype_id"] == archived["prototype_id"]
        assert abs(row["salience"] - archived["salience"]) < 1e-6
    result["reproduced_trace"] = trace_rows
    (output_observed / "observed-seed2409-diagnostic.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    return result


def summarize_rows(rows, seed, case, kind):
    counts = Counter()
    for row in rows:
        if row["truth"] is None:
            counts["background_windows"] += 1
            counts["background_attention"] += row["status"] in ("candidate", "learned", "recognised")
            counts["background_admissions"] += row["status"] == "learned"
        else:
            counts["event_windows"] += 1
    return dict(seed=seed, case=case, kind=kind, suite=case + "/" + kind,
                phases=phase_metrics(rows), diagnostics=diagnose(rows), counts=dict(counts))


def analysis(summaries):
    by_suite = defaultdict(list)
    for summary in summaries:
        by_suite[summary["suite"]].append(summary)
    entries = []
    for suite in sorted(by_suite):
        runs = sorted(by_suite[suite], key=lambda row: row["seed"])
        item = dict(suite=suite, n_seeds=len(runs), modes={})
        for mode in MODES:
            rates = {}
            for phase in ("before", "after"):
                for metric in ("localized_repeat", "localized_detection", "false_attention",
                               "false_admissions", "deletion_attention", "deletion_repeat_identity"):
                    values = [run["phases"][mode][phase]["rates"].get(metric)
                              if metric != "false_admissions" else
                              run["phases"][mode][phase]["counts"].get("false_admissions", 0)
                              for run in runs]
                    rates[f"{phase}.{metric}"] = paired(values)
            coverage = {label: dict(admitted_streams=sum(
                            label in run["diagnostics"][mode]["first_admission_occurrence"] for run in runs),
                            total_streams=len(runs))
                        for label in ("high_rustle", "low_rustle", "long_alarm")}
            item["modes"][mode] = dict(phase_estimates=rates, class_coverage=coverage)
        entries.append(item)
    return dict(schema="chuff.compensated-spectral-analysis.v1", entries=entries,
                uncertainty="10000 powered paired seed-bootstrap draws RNG731")


def build(plan_path, output, archive_root):
    plan = json.loads(plan_path.read_text())
    if plan != protocol():
        raise ValueError("protocol differs from runner")
    output.mkdir(parents=True, exist_ok=False)
    observed = observed_diagnostic(archive_root, output)
    repo = Path(__file__).resolve().parents[4]
    manifest = dict(schema="chuff.compensated-spectral-archive.v1", source_sha256={},
                    input_sha256={}, output_sha256={}, modes=list(MODES), cases=list(CASES),
                    seed_start=plan["evaluation_seeds"][0], seeds=len(plan["evaluation_seeds"]),
                    rounds=plan["rounds"], suites=[c + "/" + k for c in CASES for k in KINDS],
                    settings={name: asdict(model.settings) for name, model in make_learners().items()})
    for name in SOURCE_FILES:
        content = (repo / name).read_bytes()
        dest = output / "source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        manifest["source_sha256"][name] = digest(content)
    dest = output / "input/protocol.json"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(plan_path.read_bytes())
    dest = output / "input/observed-archive-rows.json"
    rows = []
    with gzip.open(Path(archive_root) / "observations.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["suite"] == OBSERVED_CASE + "/control" and row["seed"] == OBSERVED_SEED:
                rows.append(row)
    dest.write_text(json.dumps(rows), encoding="utf-8")
    manifest["input_sha256"]["input/protocol.json"] = digest((output / "input/protocol.json").read_bytes())
    manifest["input_sha256"]["input/observed-archive-rows.json"] = digest(dest.read_bytes())
    summaries = []
    with gzip.open(output / "observations.jsonl.gz", "wt", encoding="utf-8") as stream:
        for case in CASES:
            for kind in KINDS:
                for seed in plan["evaluation_seeds"]:
                    settings = SceneConfig(rounds=plan["rounds"], collect_stems=True,
                        background_change=False, nuisance_probability=0, snr_db=plan["snr_db"],
                        event_probability=.35 if kind == "positive" else 0)
                    scene, rows_new = _trace_scene(seed, case, kind, settings)
                    for row in rows_new:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                    summaries.append(summarize_rows(rows_new, seed, case, kind))
                    print(f"{case}/{kind} seed={seed}", flush=True)
    (output / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    res = analysis(summaries)
    (output / "analysis.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    manifest["output_sha256"] = {name: digest((output / name).read_bytes())
        for name in ("observed-seed2409-diagnostic.json", "observations.jsonl.gz",
                     "summary.json", "analysis.json")}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def audit(folder):
    folder = Path(folder)
    load = lambda name: json.loads((folder / name).read_text())
    manifest = load("manifest.json")
    assert manifest["schema"] == "chuff.compensated-spectral-archive.v1"
    for name, expected in manifest["source_sha256"].items():
        assert digest((folder / "source" / name).read_bytes()) == expected, name
    for name, expected in manifest["output_sha256"].items():
        assert digest((folder / name).read_bytes()) == expected, name
    for name, expected in manifest["input_sha256"].items():
        assert digest((folder / name).read_bytes()) == expected, name
    with gzip.open(folder / "observations.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    modes, suites = tuple(manifest["modes"]), manifest["suites"]
    seeds = list(range(manifest["seed_start"], manifest["seed_start"] + manifest["seeds"]))
    indexed = {(r["suite"], r["seed"], r["step"], r["mode"]): r for r in rows}
    assert len(indexed) == len(rows)
    assert set(indexed) == {(suite, seed, step, mode) for suite in suites for seed in seeds
                            for step in range(manifest["rounds"]) for mode in modes}
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["suite"], row["seed"]].append(row)
    summaries = load("summary.json")
    assert len(summaries) == len(suites) * len(seeds)
    for summary in summaries:
        selected = grouped[summary["suite"], summary["seed"]]
        assert summary["phases"] == phase_metrics(selected)
        assert summary["diagnostics"] == diagnose(selected)
    assert analysis(summaries) == load("analysis.json")
    observed = load("observed-seed2409-diagnostic.json")
    assert observed["false_admissions"]
    assert any(item["step"] == 62 for item in observed["false_admissions"])
    print(f"{len(rows)} decisions: hashes, complete matrix, phase/class summaries, seed2409 timing evidence and analysis verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--archive-root", type=Path, default=Path("../papers/results/masked-events/guarded-transition-evaluation"))
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    if args.audit is not None:
        audit(args.audit)
    else:
        if args.protocol is None or args.output is None:
            parser.error("--protocol and --output required")
        build(args.protocol, args.output, args.archive_root)


if __name__ == "__main__":
    main()
