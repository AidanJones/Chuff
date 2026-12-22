"""Fresh procedural evaluation of integrated bounded aligned/multi exemplar matching."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from chuff_mpu.aligned_foreground import AlignedAttentionConfig, AlignedBandForegroundLearner
from chuff_mpu.sim.guarded_analysis import paired
from chuff_mpu.sim.independent_scene import TRANSFORMS, IndependentSourceScene
from chuff_mpu.sim.localization import DETECTED, overlap_iou
from chuff_mpu.sim.pitch_alignment_experiment import CONFIRMED_STATUS, run_stream
from chuff_mpu.sim.scene import SceneConfig


STRATEGIES = ("cosine", "aligned", "multi", "aligned_multi")
KINDS = ("reference", "pitch", "duration", "pitch_duration", "background")
SOURCE_FILES = (
    "python/src/chuff_mpu/aligned_foreground.py",
    "python/src/chuff_mpu/attention.py",
    "python/src/chuff_mpu/band_attention.py",
    "python/src/chuff_mpu/sim/independent_scene.py",
    "python/src/chuff_mpu/sim/channel_metrics.py",
    "python/src/chuff_mpu/sim/pitch_alignment_experiment.py",
    "python/src/chuff_mpu/sim/aligned_learner_experiment.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def protocol():
    conditions = [f"{transform}/{reference}" for transform in TRANSFORMS
                  for reference in ("input", "post_residual")] + ["background/input"]
    return dict(schema="chuff.aligned-learner-protocol.v1",
        task="ch-6w4.10.10",
        development_seeds=[5900, 5901],
        evaluation_seeds=[6000, 6001, 6002, 6003, 6004],
        frozen_before_evaluation=True,
        suites=conditions,
        strategies=list(STRATEGIES),
        aligned_settings=asdict(AlignedAttentionConfig(strategy="cosine")),
        strategy_definitions={
            "cosine": "fixed cosine matching (existing learner rule)",
            "aligned": "bounded mel-band frequency alignment scale 0.9-1.1, 21 log steps, single stored vector",
            "multi": "bounded causal exemplar bank up to4 vectors, cosine matching",
            "aligned_multi": "bounded alignment plus multi-exemplar bank up to4 vectors",
        },
        memory_schema="chuff.foreground.aligned-band.v1; npz snapshot persists primary embedding, identifiers, hits, bank counts and bank vectors (up to4 per prototype); stored-vector bank size reported",
        rounds=120, snr_db=-6.0, event_probability=.35,
        localization_threshold=.25,
        metrics=["Detection/confirmation", "Repeat and localized repeat identity IoU>=.25",
                 "Wrong identity/merging", "Background attention/admissions", "Source-deletion probes",
                 "Stored-vector bank size/memory footprint"],
        controls="Pure-background suite and source-deletion probes; zero-misclassification unit controls",
        scope="Procedural source transforms on fresh seeds; recorded speech source-variant follow-up archived separately (aligned-learner-recorded-evaluation) using extended-catalog evaluation speech clips",
        limitations=["Procedural sources and pitch/time artifacts",
                     "Multi-exemplar strategies use larger per-prototype memory than cosine/aligned",
                     "No field or semantic-relevance claim",
                     "Recorded follow-up covers extended-catalog speech only; footsteps/alarms exceed one-second event margin"])


def make_learners():
    return {strategy: AlignedBandForegroundLearner(AlignedAttentionConfig(strategy=strategy))
            for strategy in STRATEGIES}


def row_iou(row):
    if row.get("region_start_s") is None or row.get("event_start_s") is None:
        return None
    return overlap_iou((row["region_start_s"], row["region_stop_s"]),
                       (row["event_start_s"], row["event_stop_s"]))


def summarize(rows, scene, seed, suite):
    assigned = {mode: {} for mode in STRATEGIES}
    for row in rows:
        if row["status"] == "learned" and row["prototype_id"] is not None:
            assigned[row["mode"]][row["prototype_id"]] = row["truth"]
    result = dict(seed=seed, suite=suite, strategies={})
    for mode in STRATEGIES:
        selected = [row for row in rows if row["mode"] == mode]
        occurrences = Counter()
        counts = Counter()
        for row in selected:
            truth = row["truth"]
            if truth is not None:
                occurrences[truth] += 1
                repeat = occurrences[truth] >= 2
                counts["event_windows"] += 1
                counts["detected"] += row["status"] in DETECTED
                if repeat:
                    counts["repeat_windows"] += 1
                    counts["confirmed_repeats"] += row["status"] in CONFIRMED_STATUS
                correct = (row["status"] == "recognised"
                           and assigned[mode].get(row["prototype_id"]) == truth)
                counts["repeat_correct"] += bool(repeat and correct)
                iou = row_iou(row)
                localized = iou is not None and iou >= .25
                counts["localized_repeat_windows"] += bool(repeat and localized)
                counts["localized_repeat_correct"] += bool(repeat and localized and correct)
                if row["status"] == "recognised" and not correct:
                    counts["wrong_recognitions"] += 1
                probe = row.get("without_current_probe")
                if probe is not None:
                    counts["deletion_attention"] += probe["status"] in DETECTED
                    counts["deletion_repeat_correct"] += bool(repeat and probe.get("current_class_recognised"))
                    counts["deletion_repeat_windows"] += repeat
            else:
                counts["background_windows"] += 1
                counts["background_attention"] += row["status"] in DETECTED
                counts["background_admissions"] += row["status"] == "learned"
        result["strategies"][mode] = dict(
            counts=dict(counts),
            detection_rate=counts["detected"] / counts["event_windows"] if counts["event_windows"] else None,
            confirmation_rate=counts["confirmed_repeats"] / counts["repeat_windows"] if counts["repeat_windows"] else None,
            repeat_identity_rate=counts["repeat_correct"] / counts["repeat_windows"] if counts["repeat_windows"] else None,
            localized_repeat_identity_rate=(counts["localized_repeat_correct"] / counts["localized_repeat_windows"]
                                            if counts["localized_repeat_windows"] else None),
            wrong_identity_rate=counts["wrong_recognitions"] / counts["event_windows"] if counts["event_windows"] else None,
            background_attention_rate=counts["background_attention"] / counts["background_windows"] if counts["background_windows"] else None,
            deletion_repeat_identity_rate=(counts["deletion_repeat_correct"] / counts["deletion_repeat_windows"]
                                           if counts["deletion_repeat_windows"] else None),
            false_admissions=counts["background_admissions"])
    return result


def analysis(summaries):
    by_suite = defaultdict(list)
    for summary in summaries:
        by_suite[summary["suite"]].append(summary)
    entries = []
    for suite in sorted(by_suite):
        runs = sorted(by_suite[suite], key=lambda row: row["seed"])
        item = dict(suite=suite, n_seeds=len(runs), strategies={})
        metrics = ("detection_rate", "confirmation_rate", "repeat_identity_rate",
                   "localized_repeat_identity_rate", "wrong_identity_rate",
                   "background_attention_rate", "deletion_repeat_identity_rate", "false_admissions")
        for strategy in STRATEGIES:
            values = {}
            for metric in metrics:
                vals = [run["strategies"][strategy][metric] for run in runs]
                values[metric] = paired(vals)
            item["strategies"][strategy] = values
        diffs = {}
        for baseline in ("aligned", "multi", "aligned_multi"):
            differences = {}
            for metric in ("repeat_identity_rate", "localized_repeat_identity_rate",
                           "wrong_identity_rate", "false_admissions"):
                values = []
                for run in runs:
                    left = run["strategies"][baseline][metric]
                    right = run["strategies"]["cosine"][metric]
                    values.append(None if left is None or right is None else left - right)
                differences[metric] = paired(values)
            diffs[baseline + "_minus_cosine"] = differences
        item["contrasts"] = diffs
        entries.append(item)
    return dict(schema="chuff.aligned-learner-report.v1", entries=entries,
                uncertainty="Paired seed bootstrap over5 fresh evaluation seeds; conditional on procedural source transforms")


def markdown(report):
    lines = ["# Integrated bounded aligned/multi-exemplar learner matching", "",
             "Fresh procedural split; defaults unchanged.", "",
             "| Suite | Strategy | Repeat identity | Localized repeat identity | Wrong identity | Background admissions | Deletion repeat identity |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for entry in report["entries"]:
        if entry["suite"] not in ("reference/post_residual", "pitch/post_residual",
                                  "pitch_duration/post_residual", "background/input"):
            continue
        for strategy in STRATEGIES:
            m = entry["strategies"][strategy]
            fmt = lambda key: "—" if m[key] is None else f"{m[key]['mean']:.3f}"
            lines.append(f"| {entry['suite']} | {strategy} | {fmt('repeat_identity_rate')} | "
                         f"{fmt('localized_repeat_identity_rate')} | {fmt('wrong_identity_rate')} | "
                         f"{fmt('false_admissions')} | {fmt('deletion_repeat_identity_rate')} |")
    lines.extend(["", report["uncertainty"], ""])
    return "\n".join(lines)


def build(plan_path, output):
    plan = json.loads(Path(plan_path).read_text())
    if plan != protocol():
        raise ValueError("protocol differs from runner")
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[4]
    manifest = dict(schema="chuff.aligned-learner-archive.v1", source_sha256={},
                    input_sha256={}, output_sha256={}, seeds=plan["evaluation_seeds"],
                    suites=plan["suites"], strategies=list(STRATEGIES))
    for name in SOURCE_FILES:
        content = (root / name).read_bytes()
        dest = output / "source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        manifest["source_sha256"][name] = digest(content)
    dest = output / "input/protocol.json"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(Path(plan_path).read_bytes())
    manifest["input_sha256"]["input/protocol.json"] = digest(dest.read_bytes())
    summaries = []
    with gzip.open(output / "observations.jsonl.gz", "wt", encoding="utf-8") as stream:
        for transform, reference in [(x.split("/")[0], x.split("/")[1]) for x in plan["suites"]]:
            suite = transform + "/" + reference
            for seed in plan["evaluation_seeds"]:
                settings = SceneConfig(rounds=plan["rounds"], collect_stems=True,
                    snr_db=plan["snr_db"], snr_reference=reference, nuisance_probability=0,
                    event_probability=0 if transform == "background" else plan["event_probability"])
                scene = IndependentSourceScene(seed, settings, environment_seed=100000 + seed,
                    transform="reference" if transform == "background" else transform)
                learners = make_learners()
                rows, assigned, max_error = run_stream(scene, learners, probes=True, seed=seed)
                summary = summarize(rows, scene, seed, suite)
                # Add actual final memory footprint/bank sizes.
                for mode, learner in learners.items():
                    patterns = getattr(learner, "_patterns", [])
                    banks = [len(getattr(p, "bank", [p.embedding])) for p in patterns]
                    summary["strategies"][mode]["memory"] = dict(
                        prototypes=len(patterns), stored_vectors=sum(banks),
                        max_bank=max(banks) if banks else 0,
                        match_calls=learner.match_calls, bank_appends=learner.bank_appends)
                summary.update(scene=asdict(scene.settings), environment=scene.parameters,
                               max_component_error=max_error)
                summaries.append(summary)
                for row in rows:
                    saved = {key: value for key, value in row.items()
                             if key not in ("query_embedding", "stored_embedding")}
                    stream.write(json.dumps(saved, allow_nan=False) + "\n")
                print(f"{suite} seed={seed}", flush=True)
    (output / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    report = analysis(summaries)
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "report.md").write_text(markdown(report), encoding="utf-8")
    manifest["output_sha256"] = {name: digest((output / name).read_bytes())
        for name in ("observations.jsonl.gz", "summary.json", "report.json", "report.md")}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def audit(folder):
    folder = Path(folder)
    load = lambda name: json.loads((folder / name).read_text())
    manifest = load("manifest.json")
    assert manifest["schema"] == "chuff.aligned-learner-archive.v1"
    for name, expected in manifest["source_sha256"].items():
        assert digest((folder / "source" / name).read_bytes()) == expected, name
    for group in ("input_sha256", "output_sha256"):
        for name, expected in manifest[group].items():
            assert digest((folder / name).read_bytes()) == expected, name
    summaries = load("summary.json")
    assert len(summaries) == len(manifest["suites"]) * len(manifest["seeds"])
    report = analysis(summaries)
    assert report == load("report.json")
    assert markdown(report) == (folder / "report.md").read_text()
    with gzip.open(folder / "observations.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    assert rows and all(row["mode"] in STRATEGIES for row in rows)
    print(f"{len(rows)} decisions: hashes, summaries, paired report and fresh-split matrix verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "audit"))
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        build(args.protocol, args.output)
    else:
        audit(args.folder)


if __name__ == "__main__":
    main()
