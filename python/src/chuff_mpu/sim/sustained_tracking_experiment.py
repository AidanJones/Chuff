"""Paired sustained-event tracking evaluation against archived quiet-band.

Tests the opt-in `SustainedBandForegroundLearner` on fresh procedural seeds
for (a) the extended inventory containing long alarms, (b) continuous
sustained alarms that cross one-second window boundaries, and (c) stationary
background controls containing hum/fan drift and a halfway spectral/level
change. Defaults and archived quiet-band outputs are unchanged.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter

from chuff_mpu.attention import AttentionConfig
from chuff_mpu.band_attention import BandAttentionConfig, BandForegroundLearner
from chuff_mpu.sim.attention_experiment import evaluate
from chuff_mpu.sim.challenge_scene import ChallengeScene
from chuff_mpu.sim.scene import SceneConfig, SceneFrame
from chuff_mpu.sustained_attention import SustainedBandForegroundLearner, SustainedConfig


DETECTED = ("candidate", "learned", "recognised")
MODES = ("quiet_band", "sustained")
SOURCES = (
    "python/src/chuff_mpu/attention.py",
    "python/src/chuff_mpu/band_attention.py",
    "python/src/chuff_mpu/sustained_attention.py",
    "python/src/chuff_mpu/sim/scene.py",
    "python/src/chuff_mpu/sim/challenge_scene.py",
    "python/src/chuff_mpu/sim/attention_experiment.py",
    "python/src/chuff_mpu/sim/sustained_tracking_experiment.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def protocol():
    return dict(schema="chuff.sustained-tracking-protocol.v1", task="ch-6w4.6",
        development_seeds=[6600, 6601] + list(range(6900, 7210)),
        evaluation_seeds=list(range(7300, 7310)),
        frozen_before_evaluation=True,
        development_note="Seeds 6600-6601 were initial development; seeds 6900-7209 exposed background-change candidate leakage, floor-persistence, contested-floor promotion and high-SNR region edge cases during method iteration and are now observed development evidence, not sealed evaluation.",
        suites=["extended/-6", "extended/0", "boundary/-6", "boundary/0",
                "background/-6", "background/0", "boundary_background/-6"],
        modes=list(MODES), rounds=120, event_probability=.35, nuisance_probability=.12,
        background_change=True,
        quiet_band_settings=asdict(BandAttentionConfig()),
        sustained_settings=asdict(SustainedConfig()),
        sustained_definitions=dict(
            sustained_detector="dominant mel-band trace >3.0 for >=55% of closed region and argmax dominant >=55%; min duration .3s; stronger baseline detector preferred",
            background_update="freeze updates on sustained regions or floor energy ratio >1.5; defer permanent promotions for sustained-only regions while floor is elevated (strong regions still promote); after 3 consecutive elevated windows absorb floor as background, roll back provisional prototypes and clear candidates",
            cross_window="carry/merge features when a region reaches window end and the next begins at frame 0, capped at 2.2s"),
        metrics=["Extended event detection and repeat identity",
                 "Long-alarm detection and repeat identity",
                 "Boundary-crossing sustained episode detection and later-episode identity",
                 "Prototype instability: duplicate class admissions and wrong identities",
                 "Stationary background attention/admissions and nuisance admissions",
                 "Paired seed bootstrap differences sustained minus quiet_band"],
        controls="Pure stationary hum/fan background with halfway level/tone change; no foreground or nuisance",
        scope="Procedural scenes only; no field, semantic-relevance or recorded-audio claim")


class BoundarySustainedScene:
    """Continuous sustained alarms crossing one-second window boundaries."""

    CLASSES = (("sustained_siren_low", 760.0), ("sustained_siren_high", 1420.0))

    def __init__(self, seed, settings, *, episodes=True):
        if settings.sample_rate != 16000 or settings.duration_s != 1.0:
            raise ValueError("boundary scene requires 16 kHz one-second windows")
        self.settings = settings
        n = int(settings.duration_s * settings.sample_rate)
        self._rounds = settings.rounds
        total = settings.rounds * n
        schedule_rng, source_rng, background_rng, channel_rng = [
            np.random.default_rng(child) for child in
            np.random.SeedSequence([seed, 641]).spawn(4)]
        time = np.arange(total) / settings.sample_rate
        white = background_rng.normal(size=total)
        coloured = lfilter([0.12], [1, -0.88], white)[0]
        noise = .65 * coloured / .253 + .35 * white
        phase = float(channel_rng.uniform(0, 2 * np.pi))
        hum = .32 * np.sin(2 * np.pi * 100 * time + phase)
        hum += .12 * np.sin(2 * np.pi * 200 * time + phase)
        drift = 1 + .2 * np.sin(2 * np.pi * .035 * time + phase)
        background = (noise + hum) * drift
        if settings.background_change:
            changed = time >= (settings.rounds // 2) * settings.duration_s
            background[changed] += .7 * np.sin(2 * np.pi * 340 * time[changed] + phase)
            background[changed] *= 1.35
        background *= settings.background_rms
        source = np.zeros(total)
        self.episodes = []
        if episodes:
            order = ["sustained_siren_low", "sustained_siren_high"] * 4
            schedule_rng.shuffle(order)
            frequencies = dict(self.CLASSES)
            episode_index = 0
            for label in order:
                base = 8 + 12 * episode_index
                if base + 2 > settings.rounds:
                    break
                index = episode_index
                episode_index += 1
                start_s = base + float(schedule_rng.uniform(.55, .85))
                duration = float(schedule_rng.uniform(1.35, 1.95))
                stop_s = start_s + duration
                frequency = frequencies[label] * float(schedule_rng.uniform(.98, 1.02))
                start, stop = int(start_s * settings.sample_rate), int(stop_s * settings.sample_rate)
                local = np.arange(stop - start) / settings.sample_rate
                tone = (np.sin(2 * np.pi * frequency * local)
                        + .3 * np.sin(4 * np.pi * frequency * local))
                tone *= .55 + .45 * np.sin(2 * np.pi * 7 * local) ** 2
                ramp = int(.012 * settings.sample_rate)
                tone[:ramp] *= np.linspace(0, 1, ramp)
                tone[-ramp:] *= np.linspace(1, 0, ramp)
                target = settings.background_rms * 10 ** (settings.snr_db / 20)
                tone *= target / max(float(np.sqrt(np.mean(tone ** 2))), 1e-12)
                source[start:stop] += tone
                self.episodes.append(dict(episode_id=index, label=label, start_s=start_s,
                    stop_s=stop_s, duration_s=duration, frequency=frequency,
                    start_window=int(start_s), stop_window=int(stop_s)))
        # Continuous room/microphone channel for the whole stream.
        decay = max(1, int(settings.room_decay_s * settings.sample_rate))
        impulse = np.zeros(decay)
        impulse[0] = 1.0
        for delay, amplitude in [(.018, .3), (.043, -.18), (.079, .1)]:
            point = int(delay * settings.sample_rate)
            if point < decay:
                impulse[point] += amplitude * channel_rng.uniform(.8, 1.2)
        for point in range(int(.025 * settings.sample_rate), decay, max(1, settings.sample_rate // 300)):
            impulse[point] += channel_rng.normal() * .06 * np.exp(-6.9 * point / decay)
        convolved = fftconvolve(background + source, impulse)[:total]
        mic_b, mic_a = butter(2, [100, .40 * settings.sample_rate],
                              btype="bandpass", fs=settings.sample_rate)
        mixture = lfilter(mic_b, mic_a, convolved)
        self._frames = []
        for step in range(settings.rounds):
            start_s, stop_s = step * settings.duration_s, (step + 1) * settings.duration_s
            active = [episode for episode in self.episodes
                      if episode["start_s"] < stop_s and episode["stop_s"] > start_s]
            if len(active) > 1:
                raise ValueError("boundary episodes overlap")
            label = active[0]["label"] if active else None
            event_start = event_stop = parameters = None
            if active:
                episode = active[0]
                event_start = max(episode["start_s"], start_s) - start_s
                event_stop = min(episode["stop_s"], stop_s) - start_s
                parameters = dict(kind="boundary_sustained", episode_id=episode["episode_id"],
                    label=label, start_s=episode["start_s"], stop_s=episode["stop_s"],
                    duration_s=episode["duration_s"], frequency=episode["frequency"],
                    window_overlap_s=event_stop - event_start,
                    crosses_boundary=(int(episode["start_s"]) != int(episode["stop_s"] - 1e-9)),
                    is_onset=episode["start_s"] >= start_s,
                    is_offset=episode["stop_s"] <= stop_s)
            audio = mixture[step * n:(step + 1) * n].astype(np.float32)
            self._frames.append(SceneFrame(audio=audio, label=label, nuisance=False,
                background_changed=bool(settings.background_change and step == settings.rounds // 2),
                active_snr_db=float(settings.snr_db) if label else None,
                event_start_s=event_start, event_stop_s=event_stop,
                previous_source_tail_s=0.0, source_parameters=parameters))

    def __iter__(self):
        return iter(self._frames)


def make_scene(seed, suite):
    kind, snr = suite.split("/")
    snr = float(snr)
    if kind == "boundary":
        settings = SceneConfig(rounds=120, snr_db=snr, event_probability=.35,
            nuisance_probability=.12, structured_distractors=True, collect_stems=False)
        return settings, BoundarySustainedScene(seed, settings, episodes=True)
    if kind == "boundary_background":
        settings = SceneConfig(rounds=120, snr_db=snr, event_probability=0,
            nuisance_probability=0, structured_distractors=True, collect_stems=False)
        return settings, BoundarySustainedScene(seed, settings, episodes=False)
    if kind == "extended":
        settings = SceneConfig(rounds=120, snr_db=snr, event_probability=.35,
            nuisance_probability=.12, structured_distractors=True, collect_stems=False)
        return settings, ChallengeScene(seed, settings)
    if kind == "background":
        settings = SceneConfig(rounds=120, snr_db=snr, event_probability=0,
            nuisance_probability=0, structured_distractors=True, collect_stems=False)
        return settings, ChallengeScene(seed, settings)
    raise ValueError(f"unknown suite {suite}")


def make_learners():
    return {"quiet_band": BandForegroundLearner(BandAttentionConfig()),
            "sustained": SustainedBandForegroundLearner(SustainedConfig())}


def mode_metrics(rows, mode):
    selected = [row for row in rows if row["mode"] == mode]
    assigned = {}
    occurrences = Counter()
    counts = Counter()
    prototypes_by_truth = defaultdict(set)
    admitted_classes = set()
    duplicate_admissions = 0
    for row in selected:
        label = row["truth"]
        if label is not None:
            occurrences[label] += 1
            repeat = occurrences[label] >= 2
            counts["event_windows"] += 1
            counts["detected_windows"] += row["status"] in DETECTED
            if repeat:
                counts["repeat_windows"] += 1
                correct = (row["status"] == "recognised"
                           and assigned.get(row["prototype_id"]) == label)
                counts["correct_repeats"] += correct
            if row["status"] == "recognised":
                counts["recognised_windows"] += 1
                counts["wrong_identity_windows"] += assigned.get(row["prototype_id"]) != label
            if row["status"] == "learned":
                counts["event_admissions"] += 1
                assigned[row["prototype_id"]] = label
                prototypes_by_truth[label].add(row["prototype_id"])
                if label in admitted_classes:
                    duplicate_admissions += 1
                admitted_classes.add(label)
        else:
            counts["background_windows"] += 1
            counts["background_attention"] += row["status"] in DETECTED
            if row["status"] == "learned":
                counts["background_admissions"] += 1
            if row["nuisance"]:
                counts["nuisance_windows"] += 1
                counts["nuisance_attention"] += row["status"] in DETECTED
                counts["nuisance_admissions"] += row["status"] == "learned"
            else:
                counts["pure_background_windows"] += 1
                counts["pure_background_attention"] += row["status"] in DETECTED
                counts["pure_background_admissions"] += row["status"] == "learned"
    # Label-level long alarm and boundary episode structure.
    by_episode = defaultdict(list)
    episode_label = {}
    for row in selected:
        params = row.get("source_parameters") or {}
        if params.get("kind") == "boundary_sustained":
            by_episode[params["episode_id"]].append(row)
            episode_label[params["episode_id"]] = row["truth"]
    later_windows = later_correct = episode_detected = wrong_episode = 0
    classes_seen = set()
    for episode_id in sorted(by_episode, key=lambda key: min(r["step"] for r in by_episode[key])):
        windows = by_episode[episode_id]
        label = episode_label[episode_id]
        if any(row["status"] in DETECTED for row in windows):
            episode_detected += 1
        is_later = label in classes_seen
        classes_seen.add(label)
        for row in windows:
            if is_later:
                later_windows += 1
                later_correct += (row["status"] == "recognised"
                                  and assigned.get(row["prototype_id"]) == label)
            if row["status"] == "recognised" and assigned.get(row["prototype_id"]) != label:
                wrong_episode += 1
    long_rows = [row for row in selected if row["truth"] == "long_alarm"]
    def rate(numerator, denominator):
        return counts[numerator] / counts[denominator] if counts[denominator] else None
    return dict(
        counts=dict(counts),
        event_detection_rate=rate("detected_windows", "event_windows"),
        repeat_recognition_rate=rate("correct_repeats", "repeat_windows"),
        wrong_identity_rate=rate("wrong_identity_windows", "event_windows"),
        background_attention_rate=rate("background_attention", "background_windows"),
        pure_background_attention_rate=rate("pure_background_attention", "pure_background_windows"),
        false_admissions=counts["background_admissions"],
        nuisance_admissions=counts["nuisance_admissions"],
        pure_background_admissions=counts["pure_background_admissions"],
        duplicate_class_admissions=duplicate_admissions,
        prototypes_per_class=float(np.mean([len(v) for v in prototypes_by_truth.values()]))
            if prototypes_by_truth else None,
        long_alarm=dict(windows=len(long_rows),
            detected=sum(row["status"] in DETECTED for row in long_rows),
            recognised=sum(row["status"] == "recognised" for row in long_rows)),
        boundary=dict(episodes=len(by_episode), episodes_detected=episode_detected,
            episode_detection_rate=(episode_detected / len(by_episode)) if by_episode else None,
            later_episode_windows=later_windows,
            later_episode_identity_rate=(later_correct / later_windows) if later_windows else None,
            wrong_identity_windows=wrong_episode))


def summarize(rows, learners, seed, suite):
    return dict(seed=seed, suite=suite,
        modes={mode: mode_metrics(rows, mode) for mode in MODES},
        diagnostics={mode: dict(
            prototypes=len(learners[mode]._patterns), candidates=len(learners[mode]._candidates),
            frozen_background_windows=getattr(learners[mode], "frozen_background_windows", 0),
            background_resets=getattr(learners[mode], "background_resets", 0),
            cross_window_merges=getattr(learners[mode], "cross_window_merges", 0),
            sustained_regions=getattr(learners[mode], "sustained_regions", 0))
            for mode in MODES})


def run_stream(seed, suite):
    settings, scene = make_scene(seed, suite)
    learners = make_learners()
    summary, rows, _ = evaluate(seed, settings, AttentionConfig(),
                                learners=learners, frames=scene, include_baseline=False)
    result = summarize(rows, learners, seed, suite)
    return result, rows


def metric_value(item, metric):
    if metric == "long_alarm_detection":
        value = item["long_alarm"]["detected"]
        return value / item["long_alarm"]["windows"] if item["long_alarm"]["windows"] else None
    if metric == "long_alarm_recognised":
        value = item["long_alarm"]["recognised"]
        return value / item["long_alarm"]["windows"] if item["long_alarm"]["windows"] else None
    if metric == "boundary_episode_detection":
        return item["boundary"]["episode_detection_rate"]
    if metric == "boundary_later_identity":
        return item["boundary"]["later_episode_identity_rate"]
    if metric == "false_admissions":
        return item["false_admissions"]
    if metric == "nuisance_admissions":
        return item["nuisance_admissions"]
    if metric == "pure_background_admissions":
        return item["pure_background_admissions"]
    return item.get(metric)


def paired(values):
    values = np.array([v for v in values if v is not None], dtype=float)
    if not len(values):
        return None
    draws = np.random.default_rng(731).integers(0, len(values), (10000, len(values)))
    return dict(mean=float(values.mean()), paired_seeds=len(values),
        bootstrap_95=np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist())


METRICS = ("event_detection_rate", "repeat_recognition_rate", "long_alarm_detection",
           "long_alarm_recognised", "boundary_episode_detection", "boundary_later_identity",
           "background_attention_rate", "false_admissions", "nuisance_admissions",
           "pure_background_attention_rate", "pure_background_admissions",
           "duplicate_class_admissions")


def analysis(summaries):
    entries = []
    for suite in sorted({row["suite"] for row in summaries}):
        runs = sorted([row for row in summaries if row["suite"] == suite], key=lambda row: row["seed"])
        item = dict(suite=suite, n_seeds=len(runs), modes={}, paired_differences={})
        for mode in MODES:
            values = {}
            for metric in METRICS:
                values[metric] = paired([metric_value(run["modes"][mode], metric) for run in runs])
            item["modes"][mode] = values
        for metric in METRICS:
            differences = []
            for run in runs:
                left = metric_value(run["modes"]["sustained"], metric)
                right = metric_value(run["modes"]["quiet_band"], metric)
                differences.append(None if left is None or right is None else left - right)
            item["paired_differences"][metric] = paired(differences)
        entries.append(item)
    return dict(schema="chuff.sustained-tracking-report.v1", entries=entries,
        uncertainty="Equally weighted paired seeds; 10,000 bootstrap draws; exploratory intervals without multiplicity adjustment")


def markdown(report):
    lines = ["# Sustained foreground tracking evaluation", "",
             "Fresh procedural seeds; archived quiet-band defaults unchanged.", "",
             "| Suite | Mode | Detection | Repeat identity | Long-alarm detected | Boundary episode detected | Later-episode identity | Background attention | False admissions |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(item, key):
        value = item.get(key)
        return "—" if value is None else f"{value['mean']:.3f}"
    for entry in report["entries"]:
        for mode in MODES:
            m = entry["modes"][mode]
            lines.append(f"| {entry['suite']} | {mode} | {fmt(m, 'event_detection_rate')} | "
                f"{fmt(m, 'repeat_recognition_rate')} | {fmt(m, 'long_alarm_detection')} | "
                f"{fmt(m, 'boundary_episode_detection')} | {fmt(m, 'boundary_later_identity')} | "
                f"{fmt(m, 'background_attention_rate')} | {fmt(m, 'false_admissions')} |")
    lines.extend(["", report["uncertainty"], ""])
    return "\n".join(lines)


def build(plan_path, output):
    plan = json.loads(Path(plan_path).read_text())
    if plan != protocol():
        raise ValueError("protocol differs from runner")
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[4]
    manifest = dict(schema="chuff.sustained-tracking-archive.v1", source_sha256={},
        input_sha256={}, output_sha256={}, seeds=plan["evaluation_seeds"],
        suites=plan["suites"], modes=list(MODES))
    for name in SOURCES:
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
        for suite in plan["suites"]:
            for seed in plan["evaluation_seeds"]:
                summary, rows = run_stream(seed, suite)
                summaries.append(summary)
                for row in rows:
                    saved = {key: value for key, value in row.items()
                             if key not in ("query_embedding", "stored_embedding")}
                    saved["suite"] = suite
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
    assert manifest["schema"] == "chuff.sustained-tracking-archive.v1"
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
    groups = defaultdict(list)
    with gzip.open(folder / "observations.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    for row in rows:
        groups[(row["suite"], row["seed"], row["mode"])].append(row)
    for summary in summaries:
        for mode in MODES:
            recomputed = mode_metrics(groups[(summary["suite"], summary["seed"], mode)], mode)
            assert recomputed == summary["modes"][mode], (summary["suite"], summary["seed"], mode)
    print(f"{len(rows)} decisions: hashes, summaries, row-derived metrics, paired report verified")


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
