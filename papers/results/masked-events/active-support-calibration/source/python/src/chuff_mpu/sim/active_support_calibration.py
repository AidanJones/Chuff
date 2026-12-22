"""Active-support SNR calibration without cropping full 5-second recordings."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict, replace
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from chuff_mpu.band_attention import BandAttentionConfig, BandForegroundLearner
from chuff_mpu.adaptive_gain import AdaptiveGainForegroundLearner
from chuff_mpu.sim.guarded_analysis import paired
from chuff_mpu.sim.recorded_catalog import digest
from chuff_mpu.sim.recorded_metrics import episode_metrics
from chuff_mpu.sim.recorded_scene import BACKGROUNDS, FOREGROUNDS, RecordedScene, load_audio
from chuff_mpu.sim.scene import SceneConfig


MODES = ("quiet_band", "adaptive_gain")
CALIBRATIONS = ("whole", "active")
KINDS = ("positive", "control")
SEEDS = [4500, 4501, 4502]
MASK_FRAME_MS = 10
MASK_THRESHOLD_DB = -20.0
SOURCE_FILES = (
    "python/src/chuff_mpu/sim/active_support_calibration.py",
    "python/src/chuff_mpu/sim/recorded_scene.py",
    "python/src/chuff_mpu/sim/recorded_metrics.py",
    "python/src/chuff_mpu/sim/varied_scene.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def protocol():
    return dict(
        schema="chuff.active-support-calibration-protocol.v1",
        task="ch-6w4.1.4",
        catalog="papers/data/esc10-active-support-evaluation/catalog.json",
        seeds=list(SEEDS), calibrations=list(CALIBRATIONS), kinds=list(KINDS), modes=list(MODES),
        snr_db=-6.0, full_episode_seconds=5.0,
        mask=dict(frame_ms=MASK_FRAME_MS, threshold_db=MASK_THRESHOLD_DB,
                  provenance="Frame RMS of full clean source recording; active if frame RMS >= peak frame RMS * 10^(threshold_db/20); sample mask repeats 10ms frame mask; evaluator-only, not field event purity"),
        scoring="Episode-aware replay identity with pre-episode admitted prototype and source-deletion probe",
        scope="Calibration comparison on fresh source-disjoint fold3 recordings; no model tuning",
        limitations=["Active support is energy-based on isolated source assets, not annotated event purity",
                     "Public environmental recordings can contain other sounds in active support",
                     "Three mixer seeds descriptive; MATLAB-like channel/room model is procedural"],
    )


def active_mask(signal, sample_rate=16000, frame_ms=MASK_FRAME_MS, threshold_db=MASK_THRESHOLD_DB):
    signal = np.asarray(signal, dtype=np.float64)
    frame = int(sample_rate * frame_ms / 1000)
    count = len(signal) // frame
    if count == 0:
        return np.zeros(len(signal), dtype=bool)
    rms = np.sqrt(np.mean(signal[:count * frame].reshape(count, frame) ** 2, axis=1))
    peak = float(rms.max())
    if peak <= 1e-12:
        return np.zeros(len(signal), dtype=bool)
    selected = rms >= peak * 10 ** (threshold_db / 20)
    mask = np.zeros(len(signal), dtype=bool)
    mask[:count * frame] = np.repeat(selected, frame)
    return mask


def rms(signal):
    return float(np.sqrt(np.mean(np.asarray(signal, dtype=np.float64) ** 2)))


def db_ratio(numerator, denominator):
    if numerator <= 1e-15 or denominator <= 1e-15:
        return None
    return float(20 * np.log10(numerator / denominator))


class ActiveSupportScene:
    """Scale full 5s episodes to active-support or whole-episode post-channel SNR."""

    def __init__(self, base, masks, calibration):
        if calibration not in CALIBRATIONS:
            raise ValueError("unknown calibration")
        self.base = base
        self.masks = masks
        self.calibration = calibration
        self.settings = base.settings
        self.measurements = []

    def __iter__(self):
        previous_label = None
        previous_factor = 1.0
        for step, frame in enumerate(self.base):
            if self.calibration == "whole":
                if frame.label is not None:
                    mask = self.masks[frame.label]
                    whole = db_ratio(rms(frame.current_source_audio),
                                     rms(frame.without_current_source_audio))
                    active = db_ratio(rms(frame.current_source_audio[mask]),
                                      rms(frame.without_current_source_audio[mask]))
                    self.measurements.append(dict(step=step, label=frame.label,
                        whole_episode_snr_db=whole, active_support_snr_db=active,
                        active_fraction=float(mask.mean())))
                previous_label = frame.label
                yield frame
                continue
            if frame.label is not None:
                mask = self.masks[frame.label]
                current = frame.current_source_audio.astype(np.float64)
                without = frame.without_current_source_audio.astype(np.float64)
                source_rms = rms(current[mask])
                residual_rms = rms(without[mask])
                if source_rms <= 1e-15 or residual_rms <= 1e-15:
                    raise ValueError("active-support calibration requires nonzero masked energy")
                target = 10 ** (self.settings.snr_db / 20)
                factor = target * residual_rms / source_rms
                current_scaled = (current * factor).astype(np.float32)
                source_scaled = (frame.source_audio + (factor - 1) * current).astype(np.float32)
                mixture = (frame.background_audio + source_scaled).astype(np.float32)
                whole = db_ratio(rms(current_scaled), rms(without))
                active = db_ratio(rms(current_scaled[mask]), rms(without[mask]))
                self.measurements.append(dict(step=step, label=frame.label,
                    whole_episode_snr_db=whole, active_support_snr_db=active,
                    active_fraction=float(mask.mean())))
                result = replace(frame, audio=mixture, source_audio=source_scaled,
                                 current_source_audio=current_scaled,
                                 post_channel_residual_snr_db=active)
                previous_label = frame.label
                previous_factor = factor
                yield result
            else:
                if previous_label is not None and np.any(frame.source_audio):
                    source_scaled = (frame.source_audio * previous_factor).astype(np.float32)
                    mixture = (frame.background_audio + source_scaled).astype(np.float32)
                    result = replace(frame, audio=mixture, source_audio=source_scaled,
                                     without_current_source_audio=mixture,
                                     current_source_audio=np.zeros_like(frame.current_source_audio),
                                     post_channel_residual_snr_db=None)
                else:
                    result = frame
                previous_label = frame.label
                yield result


def evaluate(scene, actors):
    rows, episodes = [], []
    occurrences = Counter()
    sr = scene.settings.sample_rate
    max_error = 0.0
    for chunk, frame in enumerate(scene):
        error = max(float(np.max(np.abs(frame.audio - frame.background_audio - frame.source_audio))),
                    float(np.max(np.abs(frame.audio - frame.without_current_source_audio - frame.current_source_audio))))
        if error > 1e-5 * max(float(np.max(np.abs(frame.audio))), 1e-6) + 1e-7:
            raise ValueError("component recombination failed")
        max_error = max(max_error, error)
        episode = chunk if frame.label is not None else None
        if episode is not None:
            occurrences[frame.label] += 1
            episodes.append(dict(episode_id=episode, recording_id=frame.label,
                occurrence=occurrences[frame.label], start_step=5 * chunk, stop_step=5 * chunk + 5,
                source_rms=rms(frame.current_source_audio),
                residual_rms=rms(frame.without_current_source_audio)))
        for offset in range(5):
            section = slice(offset * sr, (offset + 1) * sr)
            audio = frame.audio[section]
            removed = frame.without_current_source_audio[section]
            numerator, denominator = rms(frame.current_source_audio[section]), rms(removed)
            window_snr = db_ratio(numerator, denominator)
            for mode, actor in actors.items():
                branch = deepcopy(actor).observe(removed) if episode is not None else None
                observation = actor.observe(audio)
                row = dict(step=chunk * 5 + offset, chunk=chunk, mode=mode, episode_id=episode,
                    recording_id=frame.label,
                    occurrence=occurrences[frame.label] if episode is not None else None,
                    episode_offset=offset if episode is not None else None,
                    episode_post_snr_db=frame.post_channel_residual_snr_db,
                    window_post_snr_db=window_snr if episode is not None else None,
                    current_episode_window_rms=numerator, residual_window_rms=denominator,
                    previous_source_tail_s=max(0., frame.previous_source_tail_s - offset),
                    status=observation.status, prototype_id=observation.prototype_id,
                    novelty=observation.novelty, salience=observation.salience,
                    memory_size=actor.memory_size, region_start_s=observation.region_start_s,
                    region_stop_s=observation.region_stop_s)
                if branch is not None:
                    row["without_episode_probe"] = dict(status=branch.status,
                                                        prototype_id=branch.prototype_id)
                rows.append(row)
    return rows, episodes, max_error


def summarize(rows, scene, seed, calibration, kind):
    rates = episode_metrics(rows, details=True, exclusion=True)
    ratio_values = [row["window_post_snr_db"] for row in rows
                    if row["episode_id"] is not None and row["window_post_snr_db"] is not None]
    undefined = sum(row["episode_id"] is not None and row["window_post_snr_db"] is None for row in rows)
    return dict(seed=seed, calibration=calibration, kind=kind,
                suite=calibration + "/" + kind, episodes=rates,
                measured=scene.measurements,
                window_ratio=dict(defined=len(ratio_values), undefined=undefined,
                    mean=float(np.mean(ratio_values)) if ratio_values else None,
                    std=float(np.std(ratio_values)) if ratio_values else None,
                    min=float(np.min(ratio_values)) if ratio_values else None,
                    max=float(np.max(ratio_values)) if ratio_values else None,
                    p10=float(np.quantile(ratio_values, .1)) if ratio_values else None,
                    p90=float(np.quantile(ratio_values, .9)) if ratio_values else None))


def analysis(summaries):
    entries = []
    for suite in sorted({row["suite"] for row in summaries}):
        runs = sorted((row for row in summaries if row["suite"] == suite), key=lambda r: r["seed"])
        calibration, kind = suite.split("/")
        measurements = [m for run in runs for m in run["measured"]]
        whole = [m["whole_episode_snr_db"] for m in measurements if m["whole_episode_snr_db"] is not None]
        active = [m["active_support_snr_db"] for m in measurements if m["active_support_snr_db"] is not None]
        fractions = [m["active_fraction"] for m in measurements]
        item = dict(suite=suite, seeds=len(runs), episodes=len(measurements),
            whole_episode_snr=dict(mean=float(np.mean(whole)) if whole else None,
                                   std=float(np.std(whole)) if whole else None,
                                   min=float(np.min(whole)) if whole else None,
                                   max=float(np.max(whole)) if whole else None),
            active_support_snr=dict(mean=float(np.mean(active)) if active else None,
                                    std=float(np.std(active)) if active else None,
                                    min=float(np.min(active)) if active else None,
                                    max=float(np.max(active)) if active else None),
            active_fraction=dict(mean=float(np.mean(fractions)) if fractions else None,
                                 min=float(np.min(fractions)) if fractions else None,
                                 max=float(np.max(fractions)) if fractions else None),
            window_ratios={}, modes={})
        ratio_fields = ("mean", "std", "min", "max", "p10", "p90")
        for field in ratio_fields:
            values = [run["window_ratio"][field] for run in runs if run["window_ratio"][field] is not None]
            item["window_ratios"][field] = paired(values)
        item["window_ratios"]["undefined_fraction"] = paired(
            [run["window_ratio"]["undefined"] /
             max(1, run["window_ratio"]["defined"] + run["window_ratio"]["undefined"])
             for run in runs])
        for mode in MODES:
            rates = {}
            for metric in ("episode_detection", "first_episode_novel_attention", "repeat_identity",
                           "source_dependent_repeat", "strict_episode_exclusion",
                           "deletion_repeat_identity", "background_attention",
                           "background_admissions"):
                values = []
                for run in runs:
                    entry = run["episodes"][mode]
                    if metric == "background_admissions":
                        values.append(entry["counts"]["background_admissions"])
                    else:
                        values.append(entry["rates"].get(metric))
                rates[metric] = paired(values)
            item["modes"][mode] = rates
        entries.append(item)
    return dict(schema="chuff.active-support-analysis.v1", entries=entries,
                uncertainty="Equal-seed paired bootstrap within calibration/kind; descriptive conditional on five fixed fold3 foregrounds")


def build(plan_path, catalog_path, cache, output):
    plan = json.loads(plan_path.read_text())
    if plan != protocol():
        raise ValueError("protocol differs from runner")
    catalog = json.loads((Path(catalog_path) / "catalog.json").read_text())
    audio = load_audio(catalog["clips"], Path(cache))
    by_category = {clip["category"]: clip["filename"] for clip in catalog["clips"]}
    foregrounds = tuple(by_category[name] for name in FOREGROUNDS)
    backgrounds = tuple(by_category[name] for name in BACKGROUNDS)
    masks = {name: active_mask(audio[name]) for name in foregrounds}
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema="chuff.active-support-archive.v1", source_sha256={},
                    input_sha256={}, output_sha256={}, seeds=list(plan["seeds"]),
                    calibrations=list(plan["calibrations"]), kinds=list(plan["kinds"]), modes=list(MODES),
                    foregrounds=list(foregrounds), backgrounds=list(backgrounds),
                    mask=plan["mask"], settings={name: asdict(model.settings)
                                                for name, model in learners().items()})
    repo = Path(__file__).resolve().parents[4]
    for name in SOURCE_FILES:
        content = (repo / name).read_bytes()
        dest = output / "source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        manifest["source_sha256"][name] = digest(content)
    for name, source in {"protocol.json": Path(plan_path),
                         "catalog.json": Path(catalog_path) / "catalog.json",
                         "LICENSE": Path(catalog_path) / "upstream/LICENSE"}.items():
        content = source.read_bytes()
        dest = output / "input" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        manifest["input_sha256"]["input/" + name] = digest(content)
    manifest["active_mask_sha256"] = {name: digest(masks[name].astype(np.uint8).tobytes())
                                      for name in foregrounds}
    summaries, rows_out = [], []
    with gzip.open(output / "observations.jsonl.gz", "wt", encoding="utf-8") as stream:
        for calibration in plan["calibrations"]:
            for kind in plan["kinds"]:
                for seed in plan["seeds"]:
                    scene_settings = SceneConfig(duration_s=5, rounds=42, warmup=2,
                        nuisance_probability=0, background_change=False, collect_stems=True,
                        snr_reference="post_residual", snr_db=plan["snr_db"])
                    base = RecordedScene(seed, scene_settings, environment_seed=200000 + seed,
                        audio=audio, foregrounds=foregrounds, backgrounds=backgrounds,
                        modulation=False, control=kind == "control")
                    scene = ActiveSupportScene(base, masks, calibration)
                    actors = learners()
                    rows, episodes, max_error = evaluate(scene, actors)
                    for row in rows:
                        row.update(seed=seed, calibration=calibration, kind=kind,
                                   suite=calibration + "/" + kind)
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                        rows_out.append(row)
                    summary = summarize(rows, scene, seed, calibration, kind)
                    summary.update(scene=asdict(scene_settings), environment=base.parameters,
                                   physical_episodes=episodes, max_component_error=max_error)
                    summaries.append(summary)
                    print(f"{calibration}/{kind} seed={seed}", flush=True)
    (output / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    result = analysis(summaries)
    (output / "analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    manifest["output_sha256"] = {name: digest((output / name).read_bytes())
        for name in ("observations.jsonl.gz", "summary.json", "analysis.json")}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def learners():
    return dict(quiet_band=BandForegroundLearner(BandAttentionConfig()),
                adaptive_gain=AdaptiveGainForegroundLearner())


def audit(folder):
    folder = Path(folder)
    load = lambda name: json.loads((folder / name).read_text())
    manifest = load("manifest.json")
    assert manifest["schema"] == "chuff.active-support-archive.v1"
    for name, expected in manifest["source_sha256"].items():
        assert digest((folder / "source" / name).read_bytes()) == expected, name
    for group in ("input_sha256", "output_sha256"):
        for name, expected in manifest[group].items():
            assert digest((folder / name).read_bytes()) == expected, name
    with gzip.open(folder / "observations.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    summaries = load("summary.json")
    modes, calibrations, kinds = tuple(manifest["modes"]), tuple(manifest["calibrations"]), tuple(manifest["kinds"])
    seeds = manifest["seeds"]
    indexed = {(r["suite"], r["seed"], r["step"], r["mode"]): r for r in rows}
    assert len(indexed) == len(rows)
    assert set(indexed) == {(cal + "/" + kind, seed, step, mode)
                            for cal in calibrations for kind in kinds for seed in seeds
                            for step in range(210) for mode in modes}
    for summary in summaries:
        selected = [r for r in rows if r["suite"] == summary["suite"] and r["seed"] == summary["seed"]]
        assert summary["episodes"] == episode_metrics(selected, details=True, exclusion=True)
        measured = summary["measured"]
        if measured:
            for item in measured:
                assert abs(item["active_support_snr_db"] + 6) < 1e-5 if summary["calibration"] == "active" else True
        assert summary["max_component_error"] < 1e-5
    assert analysis(summaries) == load("analysis.json")
    print(f"{len(rows)} decisions: hashes, source-disjoint fold3 matrix, active-support SNR targets, episode scores and analysis verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "audit"))
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("../data/cache"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        build(args.protocol, args.catalog, args.cache, args.output)
    else:
        audit(args.folder)


if __name__ == "__main__":
    main()
