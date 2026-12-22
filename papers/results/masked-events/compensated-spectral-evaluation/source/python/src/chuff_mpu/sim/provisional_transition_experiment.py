"""Frozen evaluation of provisional first-window/broadband admission guard."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from chuff_mpu.adaptive_gain import AdaptiveGainForegroundLearner
from chuff_mpu.attention import AttentionConfig
from chuff_mpu.guarded_gain import GuardedGainForegroundLearner
from chuff_mpu.provisional_gain import (ProvisionalGuardedGainConfig,
                                         ProvisionalGuardedGainForegroundLearner)
from chuff_mpu.sim.attention_experiment import evaluate
from chuff_mpu.sim.guarded_analysis import paired
from chuff_mpu.sim.memory_diagnostics import diagnose
from chuff_mpu.sim.scene import SceneConfig
from chuff_mpu.sim.transition_adaptation import adaptation_metrics
from chuff_mpu.sim.transition_metrics import phase_metrics
from chuff_mpu.sim.transition_scene import TransitionScene


CASES = ("stationary", "stationary_fast", "stationary_slow", "shallow", "spectral_fast")
MODES = ("adaptive_gain", "guarded_gain", "provisional_gain")
KINDS = ("positive", "control")
SOURCE_FILES = (
    "python/src/chuff_mpu/gain_attention.py",
    "python/src/chuff_mpu/adaptive_gain.py",
    "python/src/chuff_mpu/guarded_gain.py",
    "python/src/chuff_mpu/provisional_gain.py",
    "python/src/chuff_mpu/sim/varied_scene.py",
    "python/src/chuff_mpu/sim/modulation_scene.py",
    "python/src/chuff_mpu/sim/transition_scene.py",
    "python/src/chuff_mpu/sim/transition_metrics.py",
    "python/src/chuff_mpu/sim/transition_adaptation.py",
    "python/src/chuff_mpu/sim/memory_diagnostics.py",
    "python/src/chuff_mpu/sim/guarded_analysis.py",
    "python/src/chuff_mpu/sim/provisional_transition_experiment.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def protocol():
    return dict(
        schema="chuff.provisional-transition-protocol.v1",
        task="ch-6w4.10.4.2.2.4",
        development_seeds_observed=[2400, 2401, 2402, 2403, 2404, 2405, 2406, 2407, 2408, 2409],
        evaluation_seeds=list(range(4200, 4210)),
        frozen_before_evaluation=True,
        cases=list(CASES),
        kinds=list(KINDS),
        modes=list(MODES),
        policy={
            "abrupt_cv_threshold": .30,
            "broadband_entropy_threshold": .75,
            "moderate_activation": "defer only on the activation window and only for broadband candidates (band entropy >=.75); otherwise require shadow support",
            "abrupt_activation": "a single raw gain_cv >=.30 immediately sets uncertainty and requires shadow support on that same window",
            "recovery": "existing guarded/adaptive three-window recovery and mode-switch pending reset unchanged",
        },
        rounds=120, snr_db=-6.0, snr_reference="post_residual",
        information_boundary="Only mixture audio reaches all actors; truth, phases, SNR targets and stems are evaluator-only",
        primary=["After-change background admissions and first-changed-window admissions",
                 "Localized repeat identity IoU>=.25 preserving occurrence history",
                 "Per-class broadband (high/low rustle) coverage and matched/censored admission delays"],
        secondary=["False attention", "Source-deletion attention/identity", "Established prototype retention",
                   "Mode/detection parity with guarded/adaptive"],
        uncertainty="10000 paired seed-bootstrap draws RNG731; descriptions conditional on fixed synthetic sources",
        limitations=["Procedural sources", "No independent overlap masker or contaminated startup (tracked ch-6w4.10.4.2.3)",
                     "One-off first-novel attention follows unchanged candidate path",
                     "Not a validated live default"],
    )


class TelemetryMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.telemetry = []

    def observe(self, clip):
        result = super().observe(clip)
        record = dict(gain_cv=self._gain_cv,
                      gain_compensation_enabled=getattr(self, "gain_compensation_enabled", True),
                      mode_switches=getattr(self, "mode_switches", 0),
                      held_admissions=getattr(self, "held_admissions", None),
                      admission_support=getattr(self, "admission_support", None),
                      admission_check_required=getattr(self, "admission_check_required", None),
                      gain_uncertain=getattr(self, "gain_uncertain", None),
                      shadow_status=self._shadow_observation.status if hasattr(self, "_shadow_observation") else None,
                      abrupt_uncertainty=getattr(self, "abrupt_uncertainty_active", None),
                      moderate_deferred=getattr(self, "moderate_activation_deferred", None))
        self.telemetry.append(record)
        return result


class Adaptive(TelemetryMixin, AdaptiveGainForegroundLearner):
    pass


class Guarded(TelemetryMixin, GuardedGainForegroundLearner):
    pass


class Provisional(TelemetryMixin, ProvisionalGuardedGainForegroundLearner):
    pass


def make_learners():
    return dict(adaptive_gain=Adaptive(), guarded_gain=Guarded(), provisional_gain=Provisional())


def _summary_extra(rows, scene, seed, case, kind, learners):
    suite = case + "/" + kind
    by_mode = {}
    for mode in MODES:
        selected = [row for row in rows if row["mode"] == mode]
        adm = [dict(step=row["step"], phase=row["phase"], truth=row["truth"],
                    prototype_id=row["prototype_id"])
               for row in selected if row["status"] == "learned"]
        pre = [item for item in adm if item["phase"] == "before"]
        final_ids = sorted(pattern.identifier for pattern in learners[mode]._patterns)
        by_mode[mode] = dict(
            admissions=adm,
            first_changed_window_admissions=sum(item["step"] == scene.change_step for item in adm),
            before_change_ids=[item["prototype_id"] for item in pre],
            retained_before_change_ids=sum(identifier in final_ids for identifier in
                                           {item["prototype_id"] for item in pre}),
            memory_never_decreased=all(b["memory_size"] >= a["memory_size"]
                                       for a, b in zip(selected, selected[1:])),
            final_memory_size=learners[mode].memory_size,
            final_pattern_ids=final_ids)
    summary = dict(suite=suite, seed=seed, case=case, kind=kind, phases=phase_metrics(rows),
                   adaptation=adaptation_metrics(rows, case, scene.change_step),
                   diagnostics=diagnose(rows), mode_extra=by_mode,
                   scene=asdict(scene.settings), environment=scene.parameters)
    return summary


def analysis(summaries):
    by_suite = defaultdict(list)
    for summary in summaries:
        by_suite[summary["suite"]].append(summary)
    entries = []
    for suite in sorted(by_suite):
        runs = sorted(by_suite[suite], key=lambda row: row["seed"])
        seeds = [run["seed"] for run in runs]
        case, kind = suite.split("/")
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
            first_changed = [run["mode_extra"][mode]["first_changed_window_admissions"] for run in runs]
            admitted = sorted({label for run in runs
                               for label in run["diagnostics"][mode]["first_admission_occurrence"]})
            coverage_labels = (set(admitted) | {"high_rustle", "low_rustle"}) if kind == "positive" else set()
            coverage = {}
            for label in sorted(coverage_labels):
                coverage[label] = dict(
                    admitted_streams=sum(label in run["diagnostics"][mode]["first_admission_occurrence"] for run in runs),
                    total_streams=len(runs))
            retention = [run["mode_extra"][mode] for run in runs]
            item["modes"][mode] = dict(
                phase_estimates=rates,
                first_changed_window_admissions=paired(first_changed),
                admissions_per_class={label: sum(run["diagnostics"][mode]["admissions_per_class"].get(label, 0)
                                                 for run in runs) for label in admitted},
                class_coverage=coverage,
                matched_first_admission_occurrences={
                    label: [run["diagnostics"][mode]["first_admission_occurrence"].get(label)
                            for run in runs] for label in sorted({"high_rustle", "low_rustle"})},
                retained_before_change_ids=sum(r["retained_before_change_ids"] for r in retention),
                before_change_ids=sum(len(r["before_change_ids"]) for r in retention),
                memory_never_decreased=all(r["memory_never_decreased"] for r in retention),
                final_memory_size_mean=float(np.mean([r["final_memory_size"] for r in retention])))
        # Paired guarded/provisional differences for key metrics.
        item["paired_differences"] = {}
        for reference in ("adaptive_gain", "guarded_gain"):
            if reference == "provisional_gain":
                continue
            diffs = {}
            for metric in ("localized_repeat", "false_attention", "false_admissions"):
                values = []
                for run in runs:
                    new, old = run["phases"]["provisional_gain"]["after"], run["phases"][reference]["after"]
                    if metric == "false_admissions":
                        values.append(new["counts"].get("false_admissions", 0) - old["counts"].get("false_admissions", 0))
                    else:
                        values.append(new["rates"][metric] - old["rates"][metric]
                                      if new["rates"][metric] is not None and old["rates"][metric] is not None else None)
                diffs[metric] = paired(values)
            item["paired_differences"]["provisional_minus_" + reference] = diffs
        # Class cohorts vs guarded v2.
        cohorts = []
        for run in runs:
            old = set(run["diagnostics"]["guarded_gain"]["first_admission_occurrence"])
            new = set(run["diagnostics"]["provisional_gain"]["first_admission_occurrence"])
            shared = sorted(old & new)
            old_d, new_d = run["diagnostics"]["guarded_gain"]["first_admission_occurrence"], run["diagnostics"]["provisional_gain"]["first_admission_occurrence"]
            cohorts.append(dict(seed=run["seed"], shared=shared, lost=sorted(old - new), gained=sorted(new - old),
                                matched_delay=float(np.mean([new_d[k] - old_d[k] for k in shared])) if shared else None))
        item["cohorts_vs_guarded"] = cohorts
        entries.append(item)
    return dict(schema="chuff.provisional-transition-analysis.v1", entries=entries,
                uncertainty="10000 seed-bootstrap draws RNG731; paired differences after-phase")


def build(plan_path, output):
    plan = json.loads(plan_path.read_text())
    if plan != protocol():
        raise ValueError("protocol differs from this runner")
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[4]
    manifest = dict(schema="chuff.provisional-transition-archive.v1",
                    source_sha256={}, input_sha256={}, output_sha256={},
                    modes=list(MODES), cases=list(CASES), seed_start=plan["evaluation_seeds"][0],
                    seeds=len(plan["evaluation_seeds"]), rounds=plan["rounds"],
                    suites=[case + "/" + kind for case in plan["cases"] for kind in plan["kinds"]],
                    settings={name: asdict(learner.settings) for name, learner in make_learners().items()})
    for name in SOURCE_FILES:
        content = (root / name).read_bytes()
        destination = output / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        manifest["source_sha256"][name] = digest(content)
    destination = output / "input/protocol.json"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(plan_path.read_bytes())
    manifest["input_sha256"]["input/protocol.json"] = digest(destination.read_bytes())
    summaries = []
    with gzip.open(output / "observations.jsonl.gz", "wt", encoding="utf-8") as stream:
        for case in plan["cases"]:
            for kind in plan["kinds"]:
                for seed in plan["evaluation_seeds"]:
                    settings = SceneConfig(rounds=plan["rounds"], collect_stems=True,
                                           snr_reference=plan["snr_reference"], snr_db=plan["snr_db"],
                                           background_change=False, nuisance_probability=0,
                                           event_probability=.35 if kind == "positive" else 0)
                    scene = TransitionScene(seed, settings, environment_seed=100000 + seed, case=case)
                    learners = make_learners()
                    checks = []

                    def frames():
                        for frame in scene:
                            error = max(
                                float(np.max(np.abs(frame.audio - frame.background_audio - frame.source_audio))),
                                float(np.max(np.abs(frame.audio - frame.without_current_source_audio
                                                    - frame.current_source_audio))))
                            if error > 2e-6 * max(float(np.max(np.abs(frame.audio))), 1e-6) + 1e-8:
                                raise ValueError("component recombination failed")
                            if frame.label is not None and abs(frame.post_channel_residual_snr_db + 6) > 1e-8:
                                raise ValueError("post-channel SNR target failed")
                            checks.append(error)
                            yield frame

                    summary, rows, _ = evaluate(seed, settings, AttentionConfig(), frames=frames(),
                                                learners=learners, include_baseline=False,
                                                counterfactual_probes=True)
                    for row in rows:
                        row.update(suite=case + "/" + kind, phase=scene.phase(row["step"]))
                        mode = row["mode"]
                        row.update(learners[mode].telemetry[row["step"]])
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                    extra = _summary_extra(rows, scene, seed, case, kind, learners)
                    summary.update(suite=case + "/" + kind, seed=seed, case=case, kind=kind,
                                   phases=extra["phases"], adaptation=extra["adaptation"],
                                   diagnostics=extra["diagnostics"], mode_extra=extra["mode_extra"],
                                   scene=extra["scene"], environment=extra["environment"],
                                   max_component_error=max(checks))
                    summaries.append(summary)
                    print(f"{case}/{kind} seed={seed}", flush=True)
    (output / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    result = analysis(summaries)
    (output / "analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    manifest["output_sha256"] = {name: digest((output / name).read_bytes())
                                 for name in ("observations.jsonl.gz", "summary.json", "analysis.json")}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def audit(folder):
    folder = Path(folder)
    load = lambda name: json.loads((folder / name).read_text())
    manifest = load("manifest.json")
    assert manifest["schema"] == "chuff.provisional-transition-archive.v1"
    for name, expected in manifest["source_sha256"].items():
        assert digest((folder / "source" / name).read_bytes()) == expected, name
    for name, expected in manifest["output_sha256"].items():
        assert digest((folder / name).read_bytes()) == expected, name
    assert digest((folder / "input/protocol.json").read_bytes()) == manifest["input_sha256"]["input/protocol.json"]
    with gzip.open(folder / "observations.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    modes = tuple(manifest["modes"])
    seeds = list(range(manifest["seed_start"], manifest["seed_start"] + manifest["seeds"]))
    suites = manifest["suites"]
    indexed = {(r["suite"], r["seed"], r["step"], r["mode"]): r for r in rows}
    assert len(indexed) == len(rows)
    assert set(indexed) == {(suite, seed, step, mode) for suite in suites for seed in seeds
                            for step in range(manifest["rounds"]) for mode in modes}
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["suite"], row["seed"]].append(row)
        change = 6 if row["suite"].startswith("silent_fast/") else manifest["rounds"] // 2
        assert row["phase"] == ("before" if row["step"] < change else "after")
        if row["truth"] is not None:
            assert row["suite"].endswith("/positive") and row["step"] >= 6
            assert abs(row["post_channel_residual_snr_db"] + 6) < 1e-8
            assert "without_current_probe" in row
        if row["mode"] == "provisional_gain":
            assert row["abrupt_uncertainty"] is not None
            assert row["moderate_deferred"] is not None
            assert row["salience"] == indexed[row["suite"], row["seed"], row["step"], "guarded_gain"]["salience"]
            if row["status"] == "learned" and row.get("admission_check_required"):
                assert row["shadow_status"] == "candidate"
    for seed in seeds:
        for step in range(manifest["rounds"]):
            reference = indexed["stationary/positive", seed, step, "guarded_gain"]
            for suite in suites:
                for mode in modes:
                    row = indexed[suite, seed, step, mode]
                    if suite.endswith("/positive"):
                        for field in ("truth", "event_start_s", "event_stop_s"):
                            assert row[field] == reference[field], field
                    else:
                        assert row["truth"] is None
    summaries = load("summary.json")
    assert len(summaries) == len(suites) * len(seeds)
    assert {(r["suite"], r["seed"]) for r in summaries} == set(grouped)
    for summary in summaries:
        selected = grouped[summary["suite"], summary["seed"]]
        assert summary["phases"] == phase_metrics(selected)
        assert summary["adaptation"] == adaptation_metrics(selected, summary["case"],
            summary["environment"]["change_step"])
        assert summary["diagnostics"] == diagnose(selected)
        assert summary["max_component_error"] < 1e-5
        for mode in modes:
            assert summary["mode_extra"][mode]["memory_never_decreased"]
    assert analysis(summaries) == load("analysis.json")
    print(f"{len(rows)} decisions: hashes, complete paired matrix, SNR, provisional guards, retention and seed estimates verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    if args.audit is not None:
        audit(args.audit)
    else:
        if args.protocol is None or args.output is None:
            parser.error("--protocol and --output required")
        build(args.protocol, args.output)


if __name__ == "__main__":
    main()
