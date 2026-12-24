"""Fresh-seed evaluation of the integrated foreground learner.

Compares the opt-in `IntegratedBandForegroundLearner` (sustained tracking +
bounded aligned/multi matching + mixture-only evidence gate) with archived
baseline implementations on the full-duration extended benchmark (full
recorded sources) and the robustness suites (selected sources). Fresh seeds
and source-disjoint split; all defaults and old archives are unchanged.
"""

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

from chuff_mpu.aligned_foreground import AlignedAttentionConfig, AlignedBandForegroundLearner
from chuff_mpu.band_attention import BandAttentionConfig, BandForegroundLearner
from chuff_mpu.integrated_foreground import IntegratedBandForegroundLearner, IntegratedConfig
from chuff_mpu.published_attention import MCRAConfig, MCRAForegroundLearner, PCENConfig, PCENForegroundLearner
from chuff_mpu.sim.extended_recorded_benchmark import (
    ExtendedRecordedScene, load_backgrounds, load_full_extended)
from chuff_mpu.sim.localization import DETECTED, overlap_iou
from chuff_mpu.sim.recorded_robustness import (
    SELECTION, _wrap_base_frame, make_scene, subset_bank)
from chuff_mpu.sustained_attention import SustainedBandForegroundLearner, SustainedConfig


SCHEMA = "chuff.integrated-recorded-protocol.v1"
MODES = ("quiet_band", "sustained", "pcen", "mcra", "aligned_multi", "integrated")
BASELINES = ("quiet_band", "sustained", "pcen", "mcra", "aligned_multi")
SUITES = ("benchmark/recorded/-6/positive", "robustness/changed/-6/positive",
          "robustness/stationary_hum/-6/control", "robustness/nuisance/-6/control",
          "robustness/overlap/-6/positive")
DEVELOPMENT_SEEDS = [8400, 8401]
EVALUATION_SEEDS = [8500, 8501, 8502, 8503, 8504]
SNR_DB = -6.0
LOCALIZATION_IOU = .25
SOURCE_FILES = (
    "python/src/chuff_mpu/integrated_foreground.py",
    "python/src/chuff_mpu/sustained_attention.py",
    "python/src/chuff_mpu/aligned_foreground.py",
    "python/src/chuff_mpu/band_attention.py",
    "python/src/chuff_mpu/attention.py",
    "python/src/chuff_mpu/published_attention.py",
    "python/src/chuff_mpu/sim/integrated_recorded_experiment.py",
    "python/src/chuff_mpu/sim/recorded_robustness.py",
    "python/src/chuff_mpu/sim/extended_recorded_benchmark.py",
    "python/src/chuff_mpu/sim/extended_catalog.py",
    "python/src/chuff_mpu/sim/recorded_scene.py",
    "python/src/chuff_mpu/sim/scene.py",
    "python/src/chuff_mpu/sim/localization.py",
    "python/src/chuff_mpu/continuous_frame_windows.py",
    "python/src/chuff_mpu/streaming_stft.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def protocol():
    return dict(schema=SCHEMA, task="ch-6w4.11.2",
        development_seeds=list(DEVELOPMENT_SEEDS),
        evaluation_seeds=list(EVALUATION_SEEDS),
        frozen_before_evaluation=True, suites=list(SUITES), modes=list(MODES),
        baselines=list(BASELINES), baseline_implementations={
            "quiet_band": "archived BandForegroundLearner(BandAttentionConfig())",
            "sustained": "archived SustainedBandForegroundLearner(SustainedConfig())",
            "pcen": "archived PCENForegroundLearner(PCENConfig())",
            "mcra": "archived MCRAForegroundLearner(MCRAConfig())",
            "aligned_multi": "archived AlignedBandForegroundLearner(AlignedAttentionConfig('aligned_multi'))",
        },
        integrated_settings=asdict(IntegratedConfig()),
        integrated_definition="Sustained foreground tracking + bounded aligned/multi-exemplar matching + mixture-only admission evidence gate (finite nonnegative unit embedding, band entropy >=.15, peak-band fraction <=.985, temporal cosine <=.9995); equal explicit memory budgets and no oracle parameters",
        budget="capacity32 prototypes,32 candidates,candidate_ttl40 ticks,max4 exemplar vectors/prototype; sustain floor/carry budgets as IntegratedConfig; no labels/stems/probes in learner state",
        background_catalogs={"development": "papers/data/esc10-active-support-evaluation/catalog.json",
                             "evaluation": "papers/data/esc10-published-evaluation/catalog.json"},
        benchmark="full extended-catalog evaluation/development foreground recordings (all 10 per split) in recorded background",
        robustness="selected shortest speech/footstep/alarm subset in changed, stationary_hum, nuisance and overlap suites from recorded_robustness",
        uncertainty="Paired seed bootstrap over evaluation seeds, 10,000 draws; baselines rerun on identical fresh streams; integrated minus each baseline",
        scope="Fresh seeds 8400-8401/8500-8504; source groups disjoint across development/evaluation; sources were previously observed as baseline benchmark/robustness inputs, so this is a fresh online-seed evaluation of a new opt-in learner, not an unseen natural-room test",
        limitations=["Source recordings were observed in prior benchmark/robustness studies",
                     "Integrated gate is a conservative evidence check, not a learned classifier or semantic relevance rule",
                     "Procedural room/microphone/background rendering",
                     "Baseline implementations are archived methods rerun on fresh seeds for paired comparison"])


def benchmark_frames(seed, split, bank, background_audio):
    base = ExtendedRecordedScene(seed, split, condition="recorded", snr_db=SNR_DB,
        control=False, bank=bank, background_audio=background_audio)
    return [_wrap_base_frame(frame) for frame in base], dict(
        suite="benchmark/recorded/-6/positive", episodes=base.episodes,
        parameters=base.parameters)


def make_frames(seed, split, suite, full_bank, subset, background_audio):
    if suite == "benchmark/recorded/-6/positive":
        return benchmark_frames(seed, split, full_bank, background_audio)
    robustness_suite = suite.removeprefix("robustness/")
    return make_scene(seed, split, robustness_suite, subset, background_audio)


def make_learners():
    return {
        "quiet_band": BandForegroundLearner(BandAttentionConfig()),
        "sustained": SustainedBandForegroundLearner(SustainedConfig()),
        "pcen": PCENForegroundLearner(PCENConfig()),
        "mcra": MCRAForegroundLearner(MCRAConfig()),
        "aligned_multi": AlignedBandForegroundLearner(AlignedAttentionConfig(strategy="aligned_multi")),
        "integrated": IntegratedBandForegroundLearner(IntegratedConfig()),
    }


def _evidence_features(embedding):
    vector = np.asarray(embedding, dtype=np.float64)
    if vector.ndim != 1 or vector.size != 96 or not np.isfinite(vector).all() or np.all(vector == 0):
        return None
    view = vector.reshape(3, 32)
    entropies, peaks = [], []
    for segment in view:
        energy = segment ** 2
        total = float(energy.sum())
        if total <= 1e-15:
            return None
        energy /= total
        entropies.append(max(0.0, float(-np.sum(energy * np.log(energy + 1e-12)) / np.log(32))))
        peaks.append(float(np.sort(energy)[-4:].sum()))
    a, b = view[0], view[2]
    cosine = float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12))
    return float(np.mean(entropies)), float(np.mean(peaks)), cosine


def run_stream(seed, split, suite, plan, full_bank, subset, background_audio):
    frames, scene_info = make_frames(seed, split, suite, full_bank, subset, background_audio)
    learners = make_learners()
    rows = []
    assigned = {mode: {} for mode in MODES}
    admitted = {mode: {} for mode in MODES}
    for step, frame in enumerate(frames):
        truth = [episode["recording_id"] for episode in frame.active_episodes]
        truth_set = frozenset(truth)
        episode_ids = frozenset(episode["episode_id"] for episode in frame.active_episodes)
        for mode, learner in learners.items():
            probe = (deepcopy(learner).observe(frame.without_current_source_audio)
                     if truth else None)
            probe_current = False
            if probe is not None and probe.status == "recognised" and probe.prototype_id is not None:
                prior = (probe.prototype_id in admitted[mode]
                         and admitted[mode][probe.prototype_id] != episode_ids)
                labels = assigned[mode].get(probe.prototype_id)
                probe_current = bool(prior and labels and labels & truth_set)
            observation = learner.observe(frame.audio)
            features = None if observation.embedding is None else _evidence_features(observation.embedding)
            row = dict(seed=seed, split=split, suite=suite, step=step, mode=mode,
                truth=list(truth), nuisance=bool(frame.nuisance),
                background_changed=bool(frame.background_changed),
                episodes=[dict(episode_id=e["episode_id"], recording_id=e["recording_id"],
                               category=e["category"], occurrence=e["occurrence"],
                               event_start_s=e["event_start_s"], event_stop_s=e["event_stop_s"])
                          for e in frame.active_episodes],
                episode_ids=sorted(episode_ids),
                status=observation.status, prototype_id=observation.prototype_id,
                novelty=observation.novelty, salience=observation.salience,
                region_start_s=observation.region_start_s,
                region_stop_s=observation.region_stop_s,
                probe_status=None if probe is None else probe.status,
                probe_prototype_id=None if probe is None else probe.prototype_id,
                probe_current_class=bool(probe_current),
                band_entropy=None if features is None else features[0],
                peak_band_fraction=None if features is None else features[1],
                temporal_cosine=None if features is None else features[2])
            rows.append(row)
            if observation.status == "learned":
                assigned[mode][observation.prototype_id] = truth_set
                admitted[mode][observation.prototype_id] = episode_ids
    diagnostics = {}
    for mode, learner in learners.items():
        diagnostics[mode] = dict(
            prototypes=getattr(learner, "_patterns", []).__len__(),
            candidates=getattr(learner, "_candidates", []).__len__(),
            match_calls=getattr(learner, "match_calls", 0),
            bank_appends=getattr(learner, "bank_appends", 0),
            evidence_checks=getattr(learner, "evidence_checks", 0),
            evidence_rejections=getattr(learner, "evidence_rejections", 0),
            frozen_background_windows=getattr(learner, "frozen_background_windows", 0),
            background_resets=getattr(learner, "background_resets", 0),
            cross_window_merges=getattr(learner, "cross_window_merges", 0),
            sustained_regions=getattr(learner, "sustained_regions", 0))
    return rows, scene_info, diagnostics


def summarize_rows(rows):
    first = rows[0]
    seed, split, suite = first["seed"], first["split"], first["suite"]
    modes = {}
    for mode in MODES:
        selected = [row for row in rows if row["mode"] == mode]
        assigned, admitted = {}, {}
        learned_labels = set()
        counts = Counter()
        episodes = {}
        evidence = defaultdict(list)
        for row in selected:
            truth = tuple(row["truth"])
            truth_set = frozenset(truth)
            episode_ids = frozenset(row["episode_ids"])
            status = row["status"]
            if not truth:
                counts["background_windows"] += 1
                if row["nuisance"]:
                    counts["nuisance_windows"] += 1
                    counts["nuisance_attention"] += status in DETECTED
                    counts["nuisance_admissions"] += status == "learned"
                    group = "nuisance"
                else:
                    counts["pure_background_windows"] += 1
                    counts["background_attention"] += status in DETECTED
                    counts["background_admissions"] += status == "learned"
                    group = "background"
                if row["band_entropy"] is not None:
                    for key in ("band_entropy", "peak_band_fraction", "temporal_cosine"):
                        evidence[group + "_" + key].append(row[key])
                if status == "learned":
                    label_set = frozenset(["background"])
                    if label_set in learned_labels:
                        counts["duplicate_admissions"] += 1
                    learned_labels.add(label_set)
                    assigned[row["prototype_id"]] = label_set
                    admitted[row["prototype_id"]] = episode_ids
                continue
            counts["event_windows"] += 1
            detected = status in DETECTED
            intervals = [(e["event_start_s"], e["event_stop_s"]) for e in row["episodes"]]
            ious = []
            if row["region_start_s"] is not None:
                for interval in intervals:
                    try:
                        ious.append(overlap_iou((row["region_start_s"], row["region_stop_s"]), interval))
                    except ValueError:
                        pass
            localized = bool(ious) and max(ious) >= LOCALIZATION_IOU
            counts["detected_windows"] += detected
            counts["localized_detected_windows"] += detected and localized
            prior = (row["prototype_id"] is not None and row["prototype_id"] in admitted
                     and admitted[row["prototype_id"]] != episode_ids)
            labels = assigned.get(row["prototype_id"], frozenset())
            correct = bool(status == "recognised" and prior and labels & truth_set)
            wrong = bool(status == "recognised" and prior and labels and not labels & truth_set)
            counts["correct_windows"] += correct
            counts["localized_correct_windows"] += correct and localized
            counts["wrong_windows"] += wrong
            if any(episode["occurrence"] >= 3 for episode in row["episodes"]):
                counts["repeat_correct_windows"] += correct
                counts["localized_repeat_correct_windows"] += correct and localized
            if status == "learned":
                counts["event_admissions"] += 1
                if truth_set in learned_labels:
                    counts["duplicate_admissions"] += 1
                learned_labels.add(truth_set)
                assigned[row["prototype_id"]] = truth_set
                admitted[row["prototype_id"]] = episode_ids
            if row["band_entropy"] is not None:
                group = "true_event" if correct else "event_observation"
                for key in ("band_entropy", "peak_band_fraction", "temporal_cosine"):
                    evidence[group + "_" + key].append(row[key])
            for episode in row["episodes"]:
                key = (episode["episode_id"], episode["recording_id"])
                item = episodes.setdefault(key, dict(recording_id=episode["recording_id"],
                    occurrence=episode["occurrence"], detected=False, localized=False,
                    correct=False, localized_correct=False, deletion=False))
                item["detected"] |= detected
                item["localized"] |= detected and localized
                is_correct = bool(correct and episode["recording_id"] in labels)
                item["correct"] |= is_correct
                item["localized_correct"] |= is_correct and localized
                item["deletion"] |= bool(row["probe_current_class"] and is_correct)
        def rate(numerator, denominator):
            return counts[numerator] / counts[denominator] if counts[denominator] else None
        rates = dict(
            window_detection_rate=rate("detected_windows", "event_windows"),
            localized_window_detection_rate=rate("localized_detected_windows", "event_windows"),
            wrong_identity_rate=rate("wrong_windows", "event_windows"),
            background_attention_rate=rate("background_attention", "pure_background_windows"),
            background_admissions=counts["background_admissions"],
            nuisance_attention_rate=rate("nuisance_attention", "nuisance_windows"),
            nuisance_admissions=counts["nuisance_admissions"],
            duplicate_admissions=counts["duplicate_admissions"])
        if episodes:
            total = len(episodes)
            repeat_items = [item for item in episodes.values() if item["occurrence"] >= 3]
            counts.update(episodes=total,
                detected_episodes=sum(item["detected"] for item in episodes.values()),
                localized_episodes=sum(item["localized"] for item in episodes.values()),
                repeat_episodes=len(repeat_items),
                correct_repeat_episodes=sum(item["correct"] for item in repeat_items),
                localized_correct_repeat_episodes=sum(item["localized_correct"] for item in repeat_items),
                deletion_repeat_episodes=sum(item["deletion"] for item in repeat_items),
                source_dependent_repeat_episodes=sum(
                    item["correct"] and not item["deletion"] for item in repeat_items))
            rates.update(
                episode_detection_rate=rate("detected_episodes", "episodes"),
                localized_episode_detection_rate=rate("localized_episodes", "episodes"),
                episode_repeat_identity_rate=rate("correct_repeat_episodes", "repeat_episodes"),
                localized_episode_repeat_identity_rate=rate("localized_correct_repeat_episodes", "repeat_episodes"),
                deletion_repeat_identity_rate=rate("deletion_repeat_episodes", "repeat_episodes"),
                source_dependent_repeat_rate=rate("source_dependent_repeat_episodes", "repeat_episodes"))
        else:
            for key in ("episode_detection_rate", "localized_episode_detection_rate",
                        "episode_repeat_identity_rate", "localized_episode_repeat_identity_rate",
                        "deletion_repeat_identity_rate", "source_dependent_repeat_rate"):
                rates[key] = None
        modes[mode] = dict(counts=dict(counts), rates=rates,
            evidence={key: (None if not values else float(np.mean(values)))
                      for key, values in evidence.items()})
    return dict(seed=seed, split=split, suite=suite, modes=modes)


METRICS = ("episode_detection_rate", "localized_episode_detection_rate",
           "episode_repeat_identity_rate", "localized_episode_repeat_identity_rate",
           "wrong_identity_rate", "background_attention_rate", "background_admissions",
           "nuisance_attention_rate", "nuisance_admissions", "duplicate_admissions",
           "deletion_repeat_identity_rate", "source_dependent_repeat_rate")


def _estimate(values):
    values = np.array([value for value in values if value is not None], dtype=float)
    if not len(values):
        return None
    draws = np.random.default_rng(731).integers(0, len(values), (10000, len(values)))
    return dict(mean=float(values.mean()), paired_seeds=len(values),
                bootstrap_95=np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist())


def analysis(summaries):
    entries = []
    for suite in sorted({row["suite"] for row in summaries}):
        runs = sorted([row for row in summaries if row["suite"] == suite], key=lambda row: row["seed"])
        item = dict(suite=suite, seeds=[row["seed"] for row in runs], modes={}, contrasts={})
        for mode in MODES:
            item["modes"][mode] = {metric: _estimate(
                [run["modes"][mode]["rates"][metric] for run in runs]) for metric in METRICS}
        for baseline in BASELINES:
            contrast = {}
            for metric in ("episode_detection_rate", "localized_episode_repeat_identity_rate",
                           "wrong_identity_rate", "background_attention_rate",
                           "background_admissions", "nuisance_attention_rate",
                           "nuisance_admissions", "duplicate_admissions",
                           "deletion_repeat_identity_rate"):
                values = []
                for run in runs:
                    left = run["modes"]["integrated"]["rates"][metric]
                    right = run["modes"][baseline]["rates"][metric]
                    values.append(None if left is None or right is None else left - right)
                contrast[metric] = _estimate(values)
            item["contrasts"]["integrated_minus_" + baseline] = contrast
        entries.append(item)
    return dict(schema="chuff.integrated-recorded-report.v1", entries=entries,
        uncertainty="Paired seed bootstrap over fresh evaluation seeds, 10,000 draws; conditional on selected fixed recordings")


def markdown(report):
    lines = ["# Integrated foreground learner on recorded benchmark and robustness suites", "",
             "Fresh seeds; defaults and prior archives unchanged.", "",
             "| Suite | Mode | Episode detection | Localized repeat identity | Wrong identity | Background attention | Background admissions | Nuisance attention | Nuisance admissions | Duplicate admissions |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(m, key):
        item = m.get(key)
        return "—" if item is None else f"{item['mean']:.3f}"
    for entry in report["entries"]:
        for mode in MODES:
            m = entry["modes"][mode]
            lines.append(f"| {entry['suite']} | {mode} | {fmt(m,'episode_detection_rate')} | "
                f"{fmt(m,'localized_episode_repeat_identity_rate')} | {fmt(m,'wrong_identity_rate')} | "
                f"{fmt(m,'background_attention_rate')} | {fmt(m,'background_admissions')} | "
                f"{fmt(m,'nuisance_attention_rate')} | {fmt(m,'nuisance_admissions')} | "
                f"{fmt(m,'duplicate_admissions')} |")
    lines.extend(["", report["uncertainty"], ""])
    return "\n".join(lines)


def build(protocol_path, extended_catalog, cache, output, extended_cache=Path("../data/cache/extended")):
    root = Path(__file__).resolve().parents[4]
    protocol_path = Path(protocol_path).resolve()
    extended_catalog = Path(extended_catalog).resolve()
    cache = Path(cache).resolve()
    extended_cache = Path(extended_cache).resolve()
    output = Path(output).resolve()
    def resolve(path):
        path = Path(path)
        return path if path.is_absolute() else root / path
    plan = json.loads(protocol_path.read_text())
    if plan != protocol():
        raise ValueError("protocol differs from runner")
    full_bank = load_full_extended(extended_catalog, extended_cache)
    backgrounds, subsets = {}, {}
    for split in ("development", "evaluation"):
        audio, clips = load_backgrounds(split, resolve(plan.get("background_catalogs", {
            "development": "papers/data/esc10-active-support-evaluation/catalog.json",
            "evaluation": "papers/data/esc10-published-evaluation/catalog.json"})[split]), cache)
        backgrounds[split] = audio
        subsets[split] = subset_bank(full_bank, split)
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema="chuff.integrated-recorded-archive.v1", source_sha256={},
        input_sha256={}, output_sha256={}, development_seeds=plan["development_seeds"],
        evaluation_seeds=plan["evaluation_seeds"], suites=plan["suites"], modes=plan["modes"],
        baselines=plan["baselines"], selected_sources=SELECTION,
        clips=[dict(full_bank["records"][name]) for name in
               sorted({name for split in ("development", "evaluation") for name in full_bank[split]})])
    for name in SOURCE_FILES:
        content = (root / name).read_bytes()
        dest = output / "source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        manifest["source_sha256"][name] = digest(content)
    inputs = [("protocol.json", protocol_path), ("extended-catalog.json", extended_catalog)]
    for split in ("development", "evaluation"):
        catalog_path = resolve(plan.get("background_catalogs", {
            "development": "papers/data/esc10-active-support-evaluation/catalog.json",
            "evaluation": "papers/data/esc10-published-evaluation/catalog.json"})[split])
        inputs.append((f"esc10-{split}.json", catalog_path))
    for name, path in inputs:
        content = path.read_bytes()
        dest = output / "input" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        manifest["input_sha256"]["input/" + name] = digest(content)
    summaries = []
    with gzip.open(output / "observations.jsonl.gz", "wt", encoding="utf-8") as stream:
        for split, seeds in (("development", plan["development_seeds"]),
                             ("evaluation", plan["evaluation_seeds"])):
            for suite in plan["suites"]:
                for seed in seeds:
                    rows, scene_info, diagnostics = run_stream(
                        seed, split, suite, plan, full_bank, subsets[split], backgrounds[split])
                    summary = summarize_rows(rows)
                    summary["scene"] = scene_info
                    summary["diagnostics"] = diagnostics
                    summaries.append(summary)
                    for row in rows:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                    print(f"{split}: {suite} seed={seed} windows={len(rows)//len(MODES)}", flush=True)
    eval_summaries = [row for row in summaries if row["split"] == "evaluation"]
    (output / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    report = analysis(eval_summaries)
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "report.md").write_text(markdown(report), encoding="utf-8")
    manifest["output_sha256"] = {name: digest((output / name).read_bytes())
        for name in ("observations.jsonl.gz", "summary.json", "report.json", "report.md")}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def audit(folder):
    folder = Path(folder)
    load = lambda name: json.loads((folder / name).read_text())
    manifest = load("manifest.json")
    assert manifest["schema"] == "chuff.integrated-recorded-archive.v1"
    for name, expected in manifest["source_sha256"].items():
        assert digest((folder / "source" / name).read_bytes()) == expected, name
    for group in ("input_sha256", "output_sha256"):
        for name, expected in manifest[group].items():
            assert digest((folder / name).read_bytes()) == expected, name
    summaries = load("summary.json")
    eval_summaries = [row for row in summaries if row["split"] == "evaluation"]
    report = analysis(eval_summaries)
    assert report == load("report.json")
    assert markdown(report) == (folder / "report.md").read_text()
    groups = defaultdict(list)
    with gzip.open(folder / "observations.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    for row in rows:
        groups[(row["seed"], row["suite"])].append(row)
        if row["truth"]:
            assert row["probe_status"] is not None
    for summary in summaries:
        recomputed = summarize_rows(groups[(summary["seed"], summary["suite"])])
        assert recomputed["modes"] == summary["modes"]
    print(f"{len(rows)} decisions over {len(summaries)} streams: hashes, row-derived summaries and paired report verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "audit"))
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--extended-catalog", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("../data/cache"))
    parser.add_argument("--extended-cache", type=Path, default=Path("../data/cache/extended"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        build(args.protocol, args.extended_catalog, args.cache, args.output, args.extended_cache)
    else:
        audit(args.folder)


if __name__ == "__main__":
    main()
