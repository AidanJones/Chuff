"""Frozen startup-contamination and independent-masker overlap evaluation."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from chuff_mpu.attention import AttentionConfig
from chuff_mpu.sim.attention_experiment import evaluate
from chuff_mpu.sim.guarded_analysis import paired
from chuff_mpu.sim.memory_diagnostics import diagnose
from chuff_mpu.sim.provisional_transition_experiment import Adaptive, Guarded, Provisional
from chuff_mpu.sim.scene import SceneConfig
from chuff_mpu.sim.startup_overlap_scene import CASES, StartupOverlapScene
from chuff_mpu.sim.transition_metrics import phase_metrics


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
    "python/src/chuff_mpu/sim/startup_overlap_scene.py",
    "python/src/chuff_mpu/sim/transition_metrics.py",
    "python/src/chuff_mpu/sim/transition_adaptation.py",
    "python/src/chuff_mpu/sim/memory_diagnostics.py",
    "python/src/chuff_mpu/sim/guarded_analysis.py",
    "python/src/chuff_mpu/sim/provisional_transition_experiment.py",
    "python/src/chuff_mpu/sim/startup_overlap_experiment.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def protocol():
    return dict(
        schema="chuff.startup-overlap-protocol.v1",
        task="ch-6w4.10.4.2.3",
        development_observation="observed seeds 4200-4209 provisional transition study",
        evaluation_seeds=[4300, 4301, 4302, 4303, 4304],
        frozen_before_evaluation=True,
        cases=list(CASES),
        kinds=list(KINDS),
        modes=list(MODES),
        rounds=120, warmup=6, snr_db=-6.0, snr_reference="target current source versus residual after channel",
        masker_probability=.30, masker_snr_db=0.0,
        contaminated_warmup_windows=3,
        information_boundary="Only mixture audio reaches actors; truth, phases, SNR targets, stems, masker schedule and contamination flags are evaluator-only",
        primary=["Target localized repeat identity/localization", "False attention/admissions split by masker-only versus empty background",
                 "Startup contamination, background transition and overlap effects separated by factorial cases"],
        secondary=["Source-deletion attention/identity (current target removed; residual may contain masker)",
                   "Established memory retention", "Overlap residual count", "Matched no-target controls"],
        uncertainty="10000 paired seed-bootstrap draws RNG731; conditional on fixed procedural sources",
        limitations=["Masker is another procedural factory and is not a clean target; residual contains overlapping masker",
                     "Single masker SNR 0dB input", "No field/recorded-audio or semantic claim"],
    )


def learners():
    return dict(adaptive_gain=Adaptive(), guarded_gain=Guarded(), provisional_gain=Provisional())


def row_groups(rows):
    modes = sorted({row["mode"] for row in rows})
    result = {}
    for mode in modes:
        selected = [row for row in rows if row["mode"] == mode]
        counts = Counter()
        for row in selected:
            if row["truth"] is None:
                if row["nuisance"]:
                    counts["masker_only_windows"] += 1
                    counts["masker_only_attention"] += row["status"] in ("candidate", "learned", "recognised")
                    counts["masker_only_admissions"] += row["status"] == "learned"
                else:
                    counts["empty_windows"] += 1
                    counts["empty_attention"] += row["status"] in ("candidate", "learned", "recognised")
                    counts["empty_admissions"] += row["status"] == "learned"
            else:
                counts["target_windows"] += 1
                counts["overlap_target_windows"] += bool(row["source_parameters"] and
                    row["source_parameters"].get("overlap"))
                counts["residual_contains_masker"] += bool(row["source_parameters"] and
                    row["source_parameters"].get("source_removal_residual_contains_masker"))
        result[mode] = dict(counts=dict(counts),
                            masker_attention_rate=(counts["masker_only_attention"] / counts["masker_only_windows"]
                                                   if counts["masker_only_windows"] else None),
                            empty_attention_rate=(counts["empty_attention"] / counts["empty_windows"]
                                                  if counts["empty_windows"] else None))
    return result


def analysis(summaries):
    by_suite = defaultdict(list)
    for summary in summaries:
        by_suite[summary["suite"]].append(summary)
    result = []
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
            nuisance = {}
            for key in ("masker_attention_rate", "empty_attention_rate",
                        "masker_only_admissions", "empty_admissions", "overlap_target_windows",
                        "residual_contains_masker"):
                values = []
                for run in runs:
                    row = run["nuisance_metrics"][mode]
                    values.append(row["counts"].get(key) if key in row["counts"] else row.get(key))
                nuisance[key] = paired(values)
            item["modes"][mode] = dict(phase_estimates=rates, nuisance=nuisance,
                final_memory=paired([run["diagnostics"][mode]["admitted_classes"] for run in runs]))
        item["paired_differences"] = {}
        for reference in ("adaptive_gain", "guarded_gain"):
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
        result.append(item)
    return dict(schema="chuff.startup-overlap-analysis.v1", entries=result,
                uncertainty="10000 paired seed-bootstrap draws RNG731; after-phase and nuisance-key rates")


def build(plan_path, output):
    plan = json.loads(plan_path.read_text())
    if plan != protocol():
        raise ValueError("protocol differs from runner")
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[4]
    manifest = dict(schema="chuff.startup-overlap-archive.v1", source_sha256={},
                    input_sha256={}, output_sha256={}, modes=list(MODES), cases=list(CASES),
                    seed_start=plan["evaluation_seeds"][0], seeds=len(plan["evaluation_seeds"]),
                    rounds=plan["rounds"], suites=[c + "/" + k for c in plan["cases"] for k in plan["kinds"]],
                    settings={name: asdict(model.settings) for name, model in learners().items()})
    for name in SOURCE_FILES:
        content = (root / name).read_bytes()
        dest = output / "source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        manifest["source_sha256"][name] = digest(content)
    dest = output / "input/protocol.json"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(plan_path.read_bytes())
    manifest["input_sha256"]["input/protocol.json"] = digest(dest.read_bytes())
    summaries = []
    with gzip.open(output / "observations.jsonl.gz", "wt", encoding="utf-8") as stream:
        for case in plan["cases"]:
            for kind in plan["kinds"]:
                for seed in plan["evaluation_seeds"]:
                    settings = SceneConfig(rounds=plan["rounds"], collect_stems=True,
                        background_change=False, nuisance_probability=0, snr_db=plan["snr_db"],
                        event_probability=.35, warmup=plan["warmup"])
                    scene = StartupOverlapScene(seed, settings, environment_seed=100000 + seed,
                        case=case, control=kind == "control", masker_probability=plan["masker_probability"],
                        masker_snr_db=plan["masker_snr_db"])
                    actors = learners()
                    checks = []

                    def frames():
                        for frame in scene:
                            err = max(
                                float(np.max(np.abs(frame.audio - frame.background_audio - frame.source_audio))),
                                float(np.max(np.abs(frame.audio - frame.without_current_source_audio
                                                    - frame.current_source_audio))))
                            if err > 2e-6 * max(float(np.max(np.abs(frame.audio))), 1e-6) + 1e-8:
                                raise ValueError("component recombination failed")
                            if frame.label is not None and abs(frame.post_channel_residual_snr_db + 6) > 1e-7:
                                raise ValueError("target post-channel residual SNR failed")
                            checks.append(err)
                            yield frame

                    summary, rows, _ = evaluate(seed, settings, AttentionConfig(), frames=frames(),
                        learners=actors, include_baseline=False, counterfactual_probes=True)
                    for row in rows:
                        row.update(suite=case + "/" + kind, phase=scene.phase(row["step"]))
                        name = row["mode"]
                        row.update(actors[name].telemetry[row["step"]])
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                    extra = row_groups(rows)
                    summary.update(seed=seed, case=case, kind=kind, suite=case + "/" + kind,
                        phases=phase_metrics(rows), diagnostics=diagnose(rows),
                        nuisance_metrics=extra, scene=asdict(settings),
                        environment=scene.parameters, max_component_error=max(checks))
                    summaries.append(summary)
                    print(f"{case}/{kind} seed={seed}", flush=True)
    (output / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    res = analysis(summaries)
    (output / "analysis.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    manifest["output_sha256"] = {name: digest((output / name).read_bytes())
                                 for name in ("observations.jsonl.gz", "summary.json", "analysis.json")}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def audit(folder):
    folder = Path(folder)
    load = lambda name: json.loads((folder / name).read_text())
    manifest = load("manifest.json")
    assert manifest["schema"] == "chuff.startup-overlap-archive.v1"
    for name, expected in manifest["source_sha256"].items():
        assert digest((folder / "source" / name).read_bytes()) == expected, name
    for name, expected in manifest["output_sha256"].items():
        assert digest((folder / name).read_bytes()) == expected, name
    assert digest((folder / "input/protocol.json").read_bytes()) == manifest["input_sha256"]["input/protocol.json"]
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
        if row["mode"] == "provisional_gain":
            assert row["abrupt_uncertainty"] is not None
            if row["status"] == "learned" and row.get("admission_check_required"):
                assert row["shadow_status"] == "candidate"
        if row["truth"] is not None:
            assert abs(row["post_channel_residual_snr_db"] + 6) < 1e-7
            assert "without_current_probe" in row
    positive_suite = next(suite for suite in suites if suite.endswith("/positive"))
    for seed in seeds:
        for step in range(manifest["rounds"]):
            reference = indexed[positive_suite, seed, step, "guarded_gain"]
            for suite in suites:
                for mode in modes:
                    row = indexed[suite, seed, step, mode]
                    if suite.endswith("/control"):
                        assert row["truth"] is None
                    elif step >= 6:
                        assert row["truth"] == reference["truth"]
                        assert row["event_start_s"] == reference["event_start_s"]
                        assert row["event_stop_s"] == reference["event_stop_s"]
    summaries = load("summary.json")
    assert len(summaries) == len(suites) * len(seeds)
    assert {(s["suite"], s["seed"]) for s in summaries} == set(grouped)
    for summary in summaries:
        selected = grouped[summary["suite"], summary["seed"]]
        assert summary["phases"] == phase_metrics(selected)
        assert summary["diagnostics"] == diagnose(selected)
        assert summary["nuisance_metrics"] == row_groups(selected)
    assert analysis(summaries) == load("analysis.json")
    print(f"{len(rows)} decisions: hashes, complete paired matrix, overlap/startup stems, SNR, summaries and estimates verified")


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
