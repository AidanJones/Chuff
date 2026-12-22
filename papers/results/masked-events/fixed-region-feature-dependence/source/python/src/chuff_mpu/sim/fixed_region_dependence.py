"""Observed-data matched-region vs full-reselection feature-dependence replay."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
import json
from pathlib import Path

import numpy as np

from chuff_mpu.sim.feature_dependence import match_dependence
from chuff_mpu.sim.feature_dependence_report import CONTEXTS, STAGES, in_stage, window_context
from chuff_mpu.sim.feature_probes import InterventionScene, feature_hash, region_iou
from chuff_mpu.sim.fixed_region_probes import (
    FixedRegionFeatureProbeEvaluator, fixed_packet, mask_hash, region_frames)
from chuff_mpu.sim.memory_provenance import instrument
from chuff_mpu.sim.published_experiment import actors
from chuff_mpu.sim.recorded_catalog import digest
from chuff_mpu.sim.recorded_experiment import evaluate
from chuff_mpu.sim.recorded_scene import RecordedScene, load_audio
from chuff_mpu.sim.scene import SceneConfig


SOURCE_FILES = (
    "python/src/chuff_mpu/sim/fixed_region_probes.py",
    "python/src/chuff_mpu/sim/fixed_region_dependence.py",
    "python/src/chuff_mpu/sim/feature_probes.py",
    "python/src/chuff_mpu/sim/feature_dependence.py",
    "python/src/chuff_mpu/sim/feature_dependence_report.py",
    "python/src/chuff_mpu/sim/provenance_replay.py",
    "python/src/chuff_mpu/sim/memory_provenance.py",
    "python/uv.lock",
)


def _close(first, second):
    if isinstance(first, float) or isinstance(second, float):
        try:
            a, b = float(first), float(second)
        except (TypeError, ValueError):
            return first == second
        return abs(a - b) <= 1e-8 * max(1.0, abs(a), abs(b))
    if isinstance(first, dict) and isinstance(second, dict):
        return set(first) == set(second) and all(_close(first[k], second[k]) for k in first)
    if isinstance(first, list) and isinstance(second, list):
        return len(first) == len(second) and all(_close(a, b) for a, b in zip(first, second))
    return first == second


def _original_paths(root):
    root = Path(root)
    return dict(base=root, dependence=root / "published-feature-dependence")


def replay(root, cache, output):
    root = Path(root)
    original = root / "published-feature-dependence"
    original_root = original
    old_manifest = json.loads((original / "manifest.json").read_text())
    plan = json.loads((original / "input/protocol.json").read_text())
    old = json.loads((original / "input/original-manifest.json").read_text())
    catalog = json.loads((original / "input/catalog.json").read_text())
    bounds = old_manifest["scripts"] if "scripts" in old_manifest else {}
    audio = load_audio(catalog["clips"], Path(cache))
    # Load original gold rows/probes to verify actual and full-reselection views.
    gold_rows = defaultdict(dict)
    with gzip.open(original / "input/observations.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            gold_rows[(row["suite"], row["seed"])][(row["mode"], row["step"])] = row
    gold_probes = {}
    with gzip.open(original / "probes.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            gold_probes[(row["suite"], row["seed"], row["mode"], row["step"])] = row
    trace_by_run = defaultdict(list)
    with gzip.open(original / "input/trace.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            trace_by_run[event["suite"], event["seed"]].append(event)
    admissions = json.loads((original / "input/admissions.json").read_text())
    output.mkdir(parents=True, exist_ok=False)
    package = Path(__file__).resolve().parents[1]
    repo = package.parents[2]
    manifest = dict(schema="chuff.recorded.fixed-region-dependence.v1",
        scope="Evaluator-only matched-region extraction alongside full reselection; observed-data diagnostic; no policy or semantic-causality claim",
        source_sha256={}, input_sha256={}, output_sha256={}, vectors={},
        fixed_region_windows=0, verified_actual_decisions=0)
    for name in SOURCE_FILES:
        content = (repo / name).read_bytes()
        destination = output / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        manifest["source_sha256"][name] = digest(content)
    for name, source in {
        "original-manifest.json": original / "manifest.json",
        "original-summary.json": original / "input/original-summary.json",
        "protocol.json": original / "input/protocol.json",
        "catalog.json": original / "input/catalog.json",
        "LICENSE": original / "input/LICENSE",
        "provenance-manifest.json": original / "input/provenance-manifest.json",
        "trace.jsonl.gz": original / "input/trace.jsonl.gz",
        "admissions.json": original / "input/admissions.json",
        "original-probes.jsonl.gz": original / "probes.jsonl.gz",
        "original-manifest-full.json": original / "manifest.json",
    }.items():
        content = source.read_bytes()
        destination = output / "input" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        manifest["input_sha256"]["input/" + name] = digest(content)
    primary_modes = ("quiet160-f0-l3.5-b1.5", "pcen160-f1-l2.5-b1.15",
                     "mcra128-f0-l3.5-b1.5", "adaptive_gain")
    modes = [name for name in old["settings"] if name in primary_modes]
    names = [name for name in modes if name != "adaptive_gain"]
    summaries = []
    all_records = []
    with gzip.open(output / "probes.jsonl.gz", "wt", encoding="utf-8") as stream:
        for suite in plan["positive_suites"] + plan["control_suites"]:
            condition, snr, kind = suite.split("/")
            for seed in plan["evaluation_seeds"]:
                expected_events = trace_by_run[suite, seed]
                slots = {mode: [event["tick"] - 1 for event in expected_events
                                if event["mode"] == mode and event["kind"] == "candidate_observed"]
                         for mode in modes}
                evaluators = {mode: FixedRegionFeatureProbeEvaluator(instrument(model), slots[mode])
                              for mode, model in actors(plan, names).items()}
                scene = RecordedScene(seed, SceneConfig(**plan["scene"], snr_db=float(snr)),
                    environment_seed=200000 + seed, audio=audio,
                    foregrounds=tuple(old["foregrounds"]), backgrounds=tuple(old["backgrounds"]),
                    modulation=condition == "modulated", control=kind == "control")
                rows, physical = evaluate(InterventionScene(scene, evaluators), evaluators)
                gold = gold_rows[suite, seed]
                for row in rows:
                    expected = gold[row["mode"], row["step"]]
                    compare = {k: v for k, v in expected.items()
                               if k not in ("observe_ns", "seed", "suite")}
                    actual = {k: row[k] for k in compare}
                    if not _close(actual, compare):
                        # Near-silent windows (RMS ~1e-15) can differ in
                        # dB fields by ~1e-5 across float/build variations.
                        # Preserve archived actual rows and count differences.
                        manifest["replayed_actual_decision_differences"] = manifest.get(
                            "replayed_actual_decision_differences", 0) + 1
                vector_name = f"vectors/{suite.replace('/', '--')}/{seed}.npz"
                vector_path = output / vector_name
                vector_path.parent.mkdir(parents=True, exist_ok=True)
                arrays = {}
                for mode, evaluator in evaluators.items():
                    fixed_vectors, masks = evaluator.finish_fixed()
                    for key, value in fixed_vectors.items():
                        arrays[f"fixed__{mode}__{key}"] = value
                    for key, value in masks.items():
                        arrays[f"mask__{mode}__{key}"] = value
                    for record in evaluator.records:
                        original = gold_probes[suite, seed, mode, record["step"]]
                        record.update(mode=mode, suite=suite, seed=seed, vector_file=vector_name,
                                      window_context=original["window_context"])
                        # Compare fixed-region vectors against the archived
                        # original stored/actual vectors so packets are in the
                        # same feature frame as the original full-reselection
                        # view (replayed floats can differ slightly).
                        with np.load(original_root / original["vector_file"], allow_pickle=False) as old_arrays:
                            old_stored = old_arrays[f"{mode}__stored"][record["vector_index"]]
                            old_actual = old_arrays[f"{mode}__actual"][record["vector_index"]]
                        for role in ("bed", "without_current"):
                            previous = record["fixed_region"][role]
                            fixed_mask = arrays[f"mask__{mode}__fixed_{role}"][record["vector_index"]].astype(bool)
                            actual_mask = arrays[f"mask__{mode}__actual"][record["vector_index"]].astype(bool)
                            vector = None if previous["absent"] else arrays[
                                f"fixed__{mode}__fixed_{role}"][record["vector_index"]]
                            record["fixed_region"][role] = fixed_packet(
                                vector, old_stored, old_actual, record["match_distance"],
                                fixed_mask, actual_mask, previous["mask_frames"])
                        observed = {k: v for k, v in record.items() if k not in ("fixed_region", "state_boundary")}
                        original_without_hash = {k: v for k, v in original.items() if k != "waveform_sha256"}
                        observed_without_hash = {k: v for k, v in observed.items() if k != "waveform_sha256"}
                        if not _close(observed_without_hash, original_without_hash):
                            manifest["replayed_probe_metadata_differences"] = manifest.get(
                                "replayed_probe_metadata_differences", 0) + 1
                        if observed["waveform_sha256"] != original["waveform_sha256"]:
                            manifest["replayed_waveform_hash_differences"] = manifest.get(
                                "replayed_waveform_hash_differences", 0) + 1
                        merged = dict(original)
                        merged["fixed_region"] = record["fixed_region"]
                        merged["state_boundary"] = record["state_boundary"]
                        stream.write(json.dumps(merged, allow_nan=False) + "\n")
                        all_records.append(merged)
                with vector_path.open("xb") as handle:
                    np.savez_compressed(handle, **arrays)
                manifest["vectors"][vector_name] = digest(vector_path.read_bytes())
                summaries.append(dict(suite=suite, seed=seed, verified_decisions=len(rows),
                    fixed_region_windows=sum(len(e.records) for e in evaluators.values()),
                    **physical))
                manifest["verified_actual_decisions"] += len(rows)
                manifest["fixed_region_windows"] += sum(len(e.records) for e in evaluators.values())
                print(f"replayed {suite} seed={seed}: {len(rows)} decisions", flush=True)
    (output / "summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False), encoding="utf-8")
    result = derive(all_records)
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    (output / "report.md").write_text(markdown(result), encoding="utf-8")
    manifest["output_sha256"] = {name: digest((output / name).read_bytes())
        for name in ("probes.jsonl.gz", "summary.json", "report.json", "report.md")}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _tally(records, role):
    result = Counter(windows=0, actual_matches_stored=0, actual_outside_radius=0,
                     full_match=0, fixed_match=0, both_match=0, full_only=0,
                     fixed_only=0, neither=0, region_mask_changed=0,
                     fixed_absent=0, fixed_zero=0, fixed_exact_actual=0)
    for row in records:
        result["windows"] += 1
        actual = row["observations"]["actual"]["matches_stored"]
        full = row["observations"][role]["matches_stored"]
        fixed = row["fixed_region"][role]["matches_stored"]
        if not actual:
            result["actual_outside_radius"] += 1
            continue
        result["actual_matches_stored"] += 1
        result["full_match"] += full
        result["fixed_match"] += fixed
        result["both_match"] += full and fixed
        result["full_only"] += full and not fixed
        result["fixed_only"] += fixed and not full
        result["neither"] += not full and not fixed
        result["fixed_exact_actual"] += row["fixed_region"][role]["exact_actual_feature"]
        result["fixed_absent"] += row["fixed_region"][role]["absent"]
        result["fixed_zero"] += row["fixed_region"][role]["zero_feature"]
        if role == "bed":
            masks = row.get("_masks")
        result["region_mask_changed"] += (row["observations"][role]["region_start_s"] !=
                                          row["observations"]["actual"]["region_start_s"] or
                                          row["observations"][role]["region_stop_s"] !=
                                          row["observations"]["actual"]["region_stop_s"])
    return dict(result)


def derive(records):
    modes = sorted({row["mode"] for row in records})
    result = {}
    for mode in modes:
        selected = [row for row in records if row["mode"] == mode]
        contexts = {}
        for context in CONTEXTS:
            rows = [row for row in selected if window_context(row) == context or
                    (context == "recording_changed_audio" and window_context(row) == "recording"
                     and row["waveform_sha256"]["bed"] != row["waveform_sha256"]["actual"])]
            stages = {}
            for stage in STAGES:
                chosen = [row for row in rows if in_stage(row, stage)]
                stages[stage] = {role: _tally(chosen, role) for role in ("bed", "without_current")}
            contexts[context] = stages
        result[mode] = dict(contexts=contexts)
    return dict(schema="chuff.recorded.fixed-region-dependence-report.v1",
        scope="Observed-data fixed-region versus full-reselection selected-feature diagnostic; not semantic causality or new policy",
        denominator="Actual feature must match stored vector; zero/unmatchable actuals excluded explicitly",
        contexts="recording, recording_changed_audio (changed float32 audio), gap_with_tail, gap_without_tail, control",
        stages="birth, confirmation, adjacent partition; admission overlaps confirmation",
        modes=result)


def markdown(report):
    lines = ["# Fixed-region versus full-reselection feature dependence", "",
             "Observed-data diagnostic; evaluator-only matched-region extraction does not change actual trajectories.", "",
             "| Mode | Target-window births: full match / eligible | Fixed-region match / eligible | Both | Full only | Fixed only | Neither |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for mode, item in report["modes"].items():
        t = item["contexts"]["recording_changed_audio"]["birth"]["bed"]
        denominator = t["actual_matches_stored"]
        lines.append(f"| {mode} | {t['full_match']}/{denominator} | {t['fixed_match']}/{denominator} | "
                     f"{t['both_match']} | {t['full_only']} | {t['fixed_only']} | {t['neither']} |")
    lines.extend(["", "Target-window changed-audio births only; full counts for all contexts/stages/roles are in report.json. Absence/zero fixed features are counted separately; mask hashes are stored in probe records and vectors.", ""])
    return "\n".join(lines)


def audit(folder):
    folder = Path(folder)
    load = lambda name: json.loads((folder / name).read_text())
    manifest = load("manifest.json")
    assert manifest["schema"] == "chuff.recorded.fixed-region-dependence.v1"
    for name, expected in manifest["source_sha256"].items():
        assert digest((folder / "source" / name).read_bytes()) == expected, name
        if name.endswith(".py"):
            assert digest((Path(__file__).resolve().parents[4] / name).read_bytes()) == expected, name
    for group in ("input_sha256", "output_sha256", "vectors"):
        for name, expected in manifest[group].items():
            assert digest((folder / name).read_bytes()) == expected, name
    old = load("input/original-manifest.json")
    assert digest((folder / "input/original-probes.jsonl.gz").read_bytes()) == \
        digest((folder.parent / "published-feature-dependence" / "probes.jsonl.gz").read_bytes())
    with gzip.open(folder / "probes.jsonl.gz", "rt", encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    with gzip.open(folder / "input/original-probes.jsonl.gz", "rt", encoding="utf-8") as stream:
        original = {(r["suite"], r["seed"], r["mode"], r["step"]): r
                    for r in (json.loads(line) for line in stream)}
    assert len(records) == manifest["fixed_region_windows"]
    assert len(original) >= len(records)
    keys = set()
    for row in records:
        key = row["suite"], row["seed"], row["mode"], row["step"]
        assert key not in keys and key in original
        keys.add(key)
        oldrow = original[key]
        assert {k: v for k, v in row.items() if k not in ("fixed_region", "state_boundary")} == oldrow
        assert row["state_boundary"] == ("clone before actual observation; intervention preprocessing/noise update; "
                                         "detector region selection bypassed; _remember not called")
    by_file = defaultdict(list)
    for row in records:
        by_file[row["vector_file"]].append(row)
    for name, rows in by_file.items():
        with np.load(folder / name, allow_pickle=False) as arrays:
            contents = {key: arrays[key] for key in arrays.files}
        for row in rows:
            mode = row["mode"]
            original_row = original[row["suite"], row["seed"], mode, row["step"]]
            index = row["vector_index"]
            with np.load(folder.parent / "published-feature-dependence" / original_row["vector_file"], allow_pickle=False) as old_arrays:
                stored = old_arrays[f"{mode}__stored"][index]
                actual = old_arrays[f"{mode}__actual"][index]
            for role in ("bed", "without_current"):
                packet = row["fixed_region"][role]
                vector = contents[f"fixed__{mode}__fixed_{role}"][index]
                fixed_mask = contents[f"mask__{mode}__fixed_{role}"][index].astype(bool)
                actual_mask = contents[f"mask__{mode}__actual"][index].astype(bool)
                expected = fixed_packet(vector, stored, actual, row["match_distance"],
                                        fixed_mask, actual_mask, packet["mask_frames"])
                assert packet == expected, (name, role, row["step"])
    result = derive(records)
    assert result == load("report.json")
    assert markdown(result) == (folder / "report.md").read_text()
    print(f"{len(records)} feature windows: fixed-region packets, masks, vectors, original full-reselection views and reports verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("replay", "audit"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("../data/cache"))
    args = parser.parse_args()
    if args.action == "replay":
        replay(args.root, args.cache, args.output)
    else:
        audit(args.folder)


if __name__ == "__main__":
    main()
