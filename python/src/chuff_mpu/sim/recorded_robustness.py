"""Recorded-audio robustness evaluation for background changes and nuisances.

Fresh-seed stress study for ch-6w4.11.3 using a source-disjoint subset of
extended-catalog clips. Suites cover changed/modulated recorded backgrounds
with foreground recall, stationary fan/hum no-target controls, one-off
nuisance-only controls, and overlapping foreground pairs. All comparisons use
waveform-only learners; labels, nuisance flags and source-removal probes are
evaluator-only and never enter learner inputs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter

from chuff_mpu.aligned_foreground import AlignedAttentionConfig, AlignedBandForegroundLearner
from chuff_mpu.band_attention import BandAttentionConfig, BandForegroundLearner
from chuff_mpu.published_attention import MCRAConfig, MCRAForegroundLearner, PCENConfig, PCENForegroundLearner
from chuff_mpu.sim.extended_recorded_benchmark import (
    ExtendedRecordedScene, load_backgrounds, load_full_extended)
from chuff_mpu.sim.localization import DETECTED, overlap_iou
from chuff_mpu.sustained_attention import SustainedBandForegroundLearner, SustainedConfig


SCHEMA = "chuff.recorded-robustness-protocol.v1"
MODES = ("quiet_band", "sustained", "pcen", "mcra", "aligned_multi")
SUITES = ("changed/-6/positive", "stationary_hum/-6/control",
          "nuisance/-6/control", "overlap/-6/positive")
DEVELOPMENT_SEEDS = [8200, 8201]
EVALUATION_SEEDS = [8300, 8301, 8302, 8303, 8304]
SNR_DB = -6.0
REPEATS = 3
GAP_S = 2.0
WARMUP_S = 3.0
LOCALIZATION_IOU = .25
SELECTION = {
    "development": ["0_theo_0.wav", "7_theo_5.wav", "freesound_813622.ogg", "Whelen.ogg"],
    "evaluation": ["7_nicolas_5.wav", "0_yweweler_0.wav", "freesound_521590.ogg", "WWS_Siren.ogg"],
}
SOURCE_FILES = (
    "python/src/chuff_mpu/sim/recorded_robustness.py",
    "python/src/chuff_mpu/sim/extended_recorded_benchmark.py",
    "python/src/chuff_mpu/sim/extended_catalog.py",
    "python/src/chuff_mpu/sim/recorded_scene.py",
    "python/src/chuff_mpu/sim/scene.py",
    "python/src/chuff_mpu/sim/localization.py",
    "python/src/chuff_mpu/attention.py",
    "python/src/chuff_mpu/band_attention.py",
    "python/src/chuff_mpu/published_attention.py",
    "python/src/chuff_mpu/aligned_foreground.py",
    "python/src/chuff_mpu/sustained_attention.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def protocol():
    return dict(schema=SCHEMA, task="ch-6w4.11.3",
        development_seeds=list(DEVELOPMENT_SEEDS),
        evaluation_seeds=list(EVALUATION_SEEDS),
        frozen_before_evaluation=True,
        suites=list(SUITES), modes=list(MODES), snr_db=SNR_DB,
        repeats=REPEATS, gap_s=GAP_S, warmup_s=WARMUP_S,
        localization_iou=LOCALIZATION_IOU,
        extended_catalog="papers/data/extended-recorded/catalog.json",
        background_catalogs={"development": "papers/data/esc10-active-support-evaluation/catalog.json",
                             "evaluation": "papers/data/esc10-published-evaluation/catalog.json"},
        selected_sources=SELECTION,
        suites_definition={
            "changed/-6/positive": "recorded background grains with 1.3 Hz modulation and halfway level/340 Hz step; selected full-duration extended clips repeated three times",
            "stationary_hum/-6/control": "changed recorded background plus stationary 100/200/520 Hz fan/hum with halfway level/340 Hz step; no foreground or nuisance",
            "nuisance/-6/control": "recorded background plus eight one-off tonal/impact nuisance distractors; nuisance flags evaluate-only",
            "overlap/-6/positive": "recorded background with overlapping full-clip pairs (two speech clips simultaneously, and footstep starting one second into a sustained alarm), repeated three times",
        },
        nuisance="Eight one-off tonal/impact distractors per control stream at deterministic times; each event fits inside a one-second window; nuisance status is evaluator-only",
        selection_scope="One shortest sustained alarm, shortest footstep and two shortest speech recordings per split; source-group-disjoint development/evaluation; not all catalog clips",
        modes_definition={
            "quiet_band": "default BandForegroundLearner",
            "sustained": "opt-in SustainedBandForegroundLearner",
            "pcen": "opt-in PCENForegroundLearner",
            "mcra": "opt-in MCRAForegroundLearner",
            "aligned_multi": "opt-in AlignedBandForegroundLearner aligned_multi",
        },
        admission_evidence="Mixture-only salience/novelty and embedding band-entropy/peak-band-fraction/temporal-cosine features recorded as diagnostics for candidate/background observations; no admission threshold frozen or tuned",
        uncertainty="Paired seed bootstrap over five fresh evaluation seeds, 10,000 draws; conditional on fixed selected recordings",
        scope="Procedural room/microphone/background stress on recorded extended sources; source-deletion and overlap identities; no field or semantic-relevance claim",
        limitations=["Selected four clips per split rather than all extended recordings",
                     "Nuisance events are synthesized one-off distractors, not annotated semantic irrelevance",
                     "Stationary fan/hum is synthetic post-channel addition",
                     "Overlap pairs are simultaneous full clips; not arbitrary multi-source mixtures",
                     "Same recorded source splits as benchmark ch-6w4.11.1 but fresh seeds/rooms/conditions; not unseen natural rooms"])


@dataclass
class RobustFrame:
    audio: np.ndarray
    nuisance: bool
    background_changed: bool
    active_episodes: list
    without_current_source_audio: np.ndarray
    background_audio: np.ndarray
    source_audio: np.ndarray
    current_source_audio: np.ndarray


def subset_bank(full_bank, split):
    names = SELECTION[split]
    result = {"development": {}, "evaluation": {}, "records": {}}
    for name in names:
        signal = full_bank[split][name]
        result[split][name] = signal
        result["records"][name] = full_bank["records"][name]
    return result


def _wrap_base_frame(frame):
    params = frame.source_parameters
    active = []
    if frame.label is not None and params is not None:
        active.append(dict(episode_id=params["episode_id"], recording_id=frame.label,
            category=params["category"], occurrence=params["occurrence"],
            event_start_s=frame.event_start_s, event_stop_s=frame.event_stop_s,
            duration_s=params["duration_s"]))
    return RobustFrame(audio=frame.audio, nuisance=False,
        background_changed=bool(frame.background_changed), active_episodes=active,
        without_current_source_audio=frame.without_current_source_audio,
        background_audio=frame.background_audio, source_audio=frame.source_audio,
        current_source_audio=frame.current_source_audio)


def changed_positive_scene(seed, split, bank, background_audio):
    base = ExtendedRecordedScene(seed, split, condition="changed", snr_db=SNR_DB,
        control=False, bank=bank, background_audio=background_audio)
    return [_wrap_base_frame(frame) for frame in base], dict(
        suite="changed/-6/positive", episodes=base.episodes, parameters=base.parameters)


def _fan_hum_signal(seed, total_samples, sr=16000):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2901]))
    time = np.arange(total_samples) / sr
    phase = float(rng.uniform(0, 2 * np.pi))
    fan = .018 * (.55 * np.sin(2 * np.pi * 100 * time + phase)
                  + .30 * np.sin(2 * np.pi * 200 * time + phase)
                  + .20 * np.sin(2 * np.pi * 520 * time + phase))
    fan *= 1 + .18 * np.sin(2 * np.pi * .05 * time + phase)
    halfway = total_samples // 2
    fan[halfway:] *= 1.35
    fan[halfway:] += .010 * np.sin(2 * np.pi * 340 * time[halfway:] + phase)
    return fan.astype(np.float32)


def stationary_hum_scene(seed, split, bank, background_audio):
    base = ExtendedRecordedScene(seed, split, condition="changed", snr_db=SNR_DB,
        control=True, bank=bank, background_audio=background_audio)
    total = len(base) * 16000
    fan = _fan_hum_signal(seed, total)
    frames = []
    for index, frame in enumerate(base):
        section = fan[index * 16000:(index + 1) * 16000]
        audio = (frame.audio + section).astype(np.float32)
        frames.append(RobustFrame(audio=audio, nuisance=False,
            background_changed=bool(frame.background_changed), active_episodes=[],
            without_current_source_audio=audio, background_audio=audio,
            source_audio=np.zeros(16000, dtype=np.float32),
            current_source_audio=np.zeros(16000, dtype=np.float32)))
    return frames, dict(suite="stationary_hum/-6/control", episodes=[], parameters=base.parameters)


def _nuisance_frames(seed, split, bank, background_audio):
    base = ExtendedRecordedScene(seed, split, condition="recorded", snr_db=SNR_DB,
        control=True, bank=bank, background_audio=background_audio)
    total_frames = len(base)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2902]))
    starts = sorted(set(int(value) for value in np.linspace(8, total_frames - 4, 8)
                        + rng.integers(-2, 3, 8)))
    audio_windows = [frame.audio.astype(np.float64).copy() for frame in base]
    nuisance = [False] * total_frames
    events = []
    for index, step in enumerate(starts[:8]):
        duration = float(rng.uniform(.18, .42))
        start = int(rng.uniform(.05, .95 - duration) * 16000)
        n = int(duration * 16000)
        t = np.arange(n) / 16000
        if rng.random() < .5:
            freq = float(rng.uniform(450, 3600))
            signal = np.sin(2 * np.pi * freq * t) * np.hanning(n)
        else:
            signal = rng.normal(size=n) * np.exp(-np.linspace(0, 5, n))
            signal *= np.hanning(n)
        local = np.sqrt(np.mean(audio_windows[step][start:start + n] ** 2))
        scale = local * 10 ** (float(rng.uniform(-4, 4)) / 20) / max(
            float(np.sqrt(np.mean(signal ** 2))), 1e-12)
        audio_windows[step][start:start + n] += signal * scale
        nuisance[step] = True
        events.append(dict(event_id=index, step=step, start_sample=start,
                           stop_sample=start + n, duration_s=duration,
                           relative_snr_db=float(20 * np.log10(scale))))
    frames = []
    for step, frame in enumerate(base):
        audio = audio_windows[step].astype(np.float32)
        frames.append(RobustFrame(audio=audio, nuisance=nuisance[step],
            background_changed=bool(frame.background_changed), active_episodes=[],
            without_current_source_audio=audio, background_audio=audio,
            source_audio=np.zeros(16000, dtype=np.float32),
            current_source_audio=np.zeros(16000, dtype=np.float32)))
    return frames, dict(suite="nuisance/-6/control", episodes=[], events=events,
                        parameters=base.parameters)


def overlap_scene(seed, split, bank, background_audio):
    names = SELECTION[split]
    speech = [name for name in names if bank["records"][name]["category"] == "speech"]
    footstep = next(name for name in names if bank["records"][name]["category"] == "footsteps")
    alarm = next(name for name in names if bank["records"][name]["category"] == "sustained_alarm")
    sr = 16000
    # Establish a recorded-background control stream long enough for the schedule.
    base = ExtendedRecordedScene(seed, split, condition="recorded", snr_db=SNR_DB,
        control=True, bank=bank, background_audio=background_audio)
    base_frames = list(base)
    # Pair schedule repeated three times.
    pair_plan = [("simultaneous", speech[0], speech[1], 0.0), ("alarm_footstep", alarm, footstep, 1.0)]
    episodes, occurrence, cursor, episode_id = [], Counter(), WARMUP_S, 0
    for cycle in range(REPEATS):
        for kind, first, second, offset in pair_plan:
            durations = {name: len(bank[split][name]) / sr for name in (first, second)}
            starts = {first: cursor, second: cursor + offset}
            stops = {name: starts[name] + durations[name] for name in (first, second)}
            for name in (first, second):
                occurrence[name] += 1
                record = bank["records"][name]
                episodes.append(dict(episode_id=episode_id, pair_id=f"pair-{cycle}-{kind}",
                    pairing=kind, recording_id=name, category=record["category"],
                    occurrence=occurrence[name], start_s=starts[name], stop_s=stops[name],
                    duration_s=durations[name], start_sample=int(round(starts[name] * sr)),
                    stop_sample=int(round(stops[name] * sr))))
                episode_id += 1
            cursor = max(stops.values()) + GAP_S
    total_frames = int(np.ceil((cursor + GAP_S)))
    if total_frames > len(base_frames):
        raise ValueError("background control stream too short for overlap schedule")
    total_samples = total_frames * sr
    background_ch = np.concatenate([frame.background_audio.astype(np.float64)
                                    for frame in base_frames[:total_frames]])[:total_samples]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2801]))
    room_len = max(8, int(rng.uniform(.03, .20) * sr))
    impulse = np.zeros(room_len); impulse[0] = 1.0
    for _ in range(20):
        delay = min(room_len - 1, int(rng.uniform(.004, .20) * sr))
        impulse[delay] += rng.uniform(-.4, .4) * np.exp(-4 * delay / room_len)
    low, high = float(rng.uniform(70, 400)), float(rng.uniform(3000, .43 * sr))
    mic_b, mic_a = butter(2, [low, high], btype="bandpass", fs=sr)
    mic_gain = float(10 ** (rng.uniform(-4, 4) / 20))
    def channel(signal):
        values = fftconvolve(signal, impulse)
        return lfilter(mic_b, mic_a, values) * mic_gain
    source_track = np.zeros(total_samples, dtype=np.float64)
    episode_tracks = {}
    for episode in episodes:
        signal = np.array(bank[split][episode["recording_id"]], dtype=np.float64, copy=True)
        ramp = min(int(.01 * sr), len(signal) // 2)
        signal[:ramp] *= np.linspace(0, 1, ramp)
        signal[-ramp:] *= np.linspace(1, 0, ramp)
        filtered = channel(signal)
        start = episode["start_sample"]
        interval = slice(start, min(total_samples, start + len(signal)))
        residual_rms = float(np.sqrt(np.mean(background_ch[interval] ** 2)))
        scale = residual_rms * 10 ** (SNR_DB / 20) / max(
            float(np.sqrt(np.mean(filtered[:len(signal)] ** 2))), 1e-12)
        filtered *= scale
        stop = min(total_samples, start + len(filtered))
        track = np.zeros(total_samples, dtype=np.float64)
        track[start:stop] = filtered[:stop - start]
        source_track[start:stop] += filtered[:stop - start]
        episode_tracks[episode["episode_id"]] = track
        episode["measured_snr_db"] = float(SNR_DB)
    mixture = background_ch + source_track
    frames = []
    for step in range(total_frames):
        lo, hi = step * sr, (step + 1) * sr
        active = [episode for episode in episodes
                  if episode["start_sample"] < hi and episode["stop_sample"] > lo]
        current = np.zeros(sr, dtype=np.float64)
        entries = []
        for episode in active:
            track = episode_tracks[episode["episode_id"]][lo:hi]
            current += track
            overlap_lo, overlap_hi = max(lo, episode["start_sample"]), min(hi, episode["stop_sample"])
            entries.append(dict(episode_id=episode["episode_id"], recording_id=episode["recording_id"],
                category=episode["category"], occurrence=episode["occurrence"],
                event_start_s=(overlap_lo - lo) / sr, event_stop_s=(overlap_hi - lo) / sr,
                duration_s=episode["duration_s"], pairing=episode["pairing"]))
        audio = mixture[lo:hi]
        without = audio - current if entries else audio.copy()
        frame_base = base_frames[step]
        frames.append(RobustFrame(audio=audio.astype(np.float32), nuisance=False,
            background_changed=bool(frame_base.background_changed), active_episodes=entries,
            without_current_source_audio=without.astype(np.float32),
            background_audio=background_ch[lo:hi].astype(np.float32),
            source_audio=source_track[lo:hi].astype(np.float32),
            current_source_audio=current.astype(np.float32)))
    return frames, dict(suite="overlap/-6/positive", episodes=episodes,
                        parameters=dict(total_frames=total_frames, room_length_s=room_len / sr,
                                        microphone_low_hz=low, microphone_high_hz=high,
                                        microphone_gain_db=float(20 * np.log10(mic_gain))))


def make_scene(seed, split, suite, bank, background_audio):
    if suite == "changed/-6/positive":
        return changed_positive_scene(seed, split, bank, background_audio)
    if suite == "stationary_hum/-6/control":
        return stationary_hum_scene(seed, split, bank, background_audio)
    if suite == "nuisance/-6/control":
        return _nuisance_frames(seed, split, bank, background_audio)
    if suite == "overlap/-6/positive":
        return overlap_scene(seed, split, bank, background_audio)
    raise ValueError("unknown robustness suite")


def make_learners():
    return {
        "quiet_band": BandForegroundLearner(BandAttentionConfig()),
        "sustained": SustainedBandForegroundLearner(SustainedConfig()),
        "pcen": PCENForegroundLearner(PCENConfig()),
        "mcra": MCRAForegroundLearner(MCRAConfig()),
        "aligned_multi": AlignedBandForegroundLearner(AlignedAttentionConfig(strategy="aligned_multi")),
    }


def _evidence_features(embedding):
    vector = np.asarray(embedding, dtype=np.float64).reshape(3, 32)
    entropies, top4 = [], []
    for segment in vector:
        energy = segment ** 2
        energy = energy / max(float(energy.sum()), 1e-12)
        entropies.append(max(0.0, float(-np.sum(energy * np.log(energy + 1e-12)) / np.log(32))))
        top4.append(float(np.sort(energy)[-4:].sum()))
    a, b = vector[0], vector[2]
    cosine = float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12))
    return float(np.mean(entropies)), float(np.mean(top4)), cosine


def run_stream(seed, split, suite, plan, bank, background_audio):
    frames, scene_info = make_scene(seed, split, suite, bank, background_audio)
    learners = make_learners()
    rows, assigned = [], {mode: {} for mode in MODES}
    admitted_presentations = {mode: {} for mode in MODES}
    for step, frame in enumerate(frames):
        truth = [episode["recording_id"] for episode in frame.active_episodes]
        truth_set = frozenset(truth)
        active_episode_ids = frozenset(episode["episode_id"] for episode in frame.active_episodes)
        for mode, learner in learners.items():
            probe = (deepcopy(learner).observe(frame.without_current_source_audio)
                     if truth else None)
            probe_current = False
            if probe is not None and probe.status == "recognised" and probe.prototype_id is not None:
                prior = (probe.prototype_id in admitted_presentations[mode]
                         and admitted_presentations[mode][probe.prototype_id] != active_episode_ids)
                labels = assigned[mode].get(probe.prototype_id)
                probe_current = bool(prior and labels and labels & truth_set)
            observation = learner.observe(frame.audio)
            features = (None if observation.embedding is None else _evidence_features(observation.embedding))
            row = dict(seed=seed, split=split, suite=suite, step=step, mode=mode,
                truth=list(truth), nuisance=bool(frame.nuisance),
                background_changed=bool(frame.background_changed),
                episodes=[dict(episode_id=e["episode_id"], recording_id=e["recording_id"],
                               category=e["category"], occurrence=e["occurrence"],
                               event_start_s=e["event_start_s"], event_stop_s=e["event_stop_s"])
                          for e in frame.active_episodes],
                episode_ids=sorted(active_episode_ids),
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
                admitted_presentations[mode][observation.prototype_id] = active_episode_ids
    return rows, scene_info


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
            active_ids = frozenset(row["episode_ids"])
            status = row["status"]
            if not truth:
                counts["background_windows"] += 1
                if row["nuisance"]:
                    counts["nuisance_windows"] += 1
                    counts["nuisance_attention"] += status in DETECTED
                    counts["nuisance_admissions"] += status == "learned"
                else:
                    counts["pure_background_windows"] += 1
                    counts["background_attention"] += status in DETECTED
                    counts["background_admissions"] += status == "learned"
                if row["band_entropy"] is not None:
                    group = "nuisance" if row["nuisance"] else "background"
                    for key in ("band_entropy", "peak_band_fraction", "temporal_cosine"):
                        evidence[group + "_" + key].append(row[key])
                if status == "learned":
                    label_set = frozenset(["background"])
                    if label_set in learned_labels:
                        counts["duplicate_admissions"] += 1
                    learned_labels.add(label_set)
                    assigned[row["prototype_id"]] = label_set
                    admitted[row["prototype_id"]] = active_ids
                continue
            counts["event_windows"] += 1
            detected = status in DETECTED
            intervals = [(e["event_start_s"], e["event_stop_s"]) for e in row["episodes"]]
            iou_values = []
            if row["region_start_s"] is not None:
                for interval in intervals:
                    try:
                        iou_values.append(overlap_iou((row["region_start_s"], row["region_stop_s"]), interval))
                    except ValueError:
                        pass
            localized = bool(iou_values) and max(iou_values) >= LOCALIZATION_IOU
            counts["detected_windows"] += detected
            counts["localized_detected_windows"] += detected and localized
            prior = (row["prototype_id"] is not None and row["prototype_id"] in admitted
                     and admitted[row["prototype_id"]] != active_ids)
            labels = assigned.get(row["prototype_id"], frozenset())
            correct = bool(status == "recognised" and prior and labels & truth_set)
            wrong = bool(status == "recognised" and prior and labels and not labels & truth_set)
            counts["correct_windows"] += correct
            counts["localized_correct_windows"] += correct and localized
            counts["wrong_windows"] += wrong
            if any(episode["occurrence"] >= 3 for episode in row["episodes"]):
                counts["eligible_repeat_windows"] += 1
                counts["repeat_correct_windows"] += correct
                counts["localized_repeat_correct_windows"] += correct and localized
            if row["status"] == "learned":
                counts["event_admissions"] += 1
                if truth_set in learned_labels:
                    counts["duplicate_admissions"] += 1
                learned_labels.add(truth_set)
                assigned[row["prototype_id"]] = truth_set
                admitted[row["prototype_id"]] = active_ids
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
                is_correct_episode = bool(correct and episode["recording_id"] in labels)
                item["correct"] |= is_correct_episode
                item["localized_correct"] |= is_correct_episode and localized
                item["deletion"] |= bool(row["probe_current_class"] and is_correct_episode)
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
            duplicate_admissions=counts["duplicate_admissions"],
        )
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
                source_dependent_repeat_episodes=sum(item["correct"] and not item["deletion"]
                                                     for item in repeat_items))
            rates.update(
                episode_detection_rate=rate("detected_episodes", "episodes"),
                localized_episode_detection_rate=rate("localized_episodes", "episodes"),
                episode_repeat_identity_rate=rate("correct_repeat_episodes", "repeat_episodes"),
                localized_episode_repeat_identity_rate=rate("localized_correct_repeat_episodes", "repeat_episodes"),
                deletion_repeat_identity_rate=rate("deletion_repeat_episodes", "repeat_episodes"),
                source_dependent_repeat_rate=rate("source_dependent_repeat_episodes", "repeat_episodes"),
            )
        else:
            for key in ("episode_detection_rate", "localized_episode_detection_rate",
                        "episode_repeat_identity_rate", "localized_episode_repeat_identity_rate",
                        "deletion_repeat_identity_rate", "source_dependent_repeat_rate"):
                rates[key] = None
        evidence_summary = {key: (None if not values else float(np.mean(values)))
                            for key, values in evidence.items()}
        modes[mode] = dict(counts=dict(counts), rates=rates, evidence=evidence_summary)
    return dict(seed=seed, split=split, suite=suite, modes=modes)


METRICS = ("window_detection_rate", "localized_window_detection_rate",
           "episode_detection_rate", "localized_episode_detection_rate",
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
        contrast = {}
        for metric in ("episode_detection_rate", "localized_episode_repeat_identity_rate",
                       "wrong_identity_rate", "background_attention_rate",
                       "background_admissions", "nuisance_attention_rate",
                       "nuisance_admissions", "duplicate_admissions",
                       "deletion_repeat_identity_rate"):
            values = []
            for run in runs:
                left = run["modes"]["aligned_multi"]["rates"][metric]
                right = run["modes"]["quiet_band"]["rates"][metric]
                values.append(None if left is None or right is None else left - right)
            contrast[metric] = _estimate(values)
        item["contrasts"]["aligned_multi_minus_quiet_band"] = contrast
        entries.append(item)
    return dict(schema="chuff.recorded-robustness-report.v1", entries=entries,
        uncertainty="Paired seed bootstrap over evaluation seeds, 10,000 draws; conditional on fixed selected recordings")


def markdown(report):
    lines = ["# Recorded-audio robustness evaluation", "",
             "Fresh seeds; selected full-duration sources; defaults unchanged.", "",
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
    backgrounds, background_clips, banks = {}, {}, {}
    for split in ("development", "evaluation"):
        audio, clips = load_backgrounds(split, resolve(plan["background_catalogs"][split]), cache)
        backgrounds[split] = audio
        background_clips[split] = clips
        banks[split] = subset_bank(full_bank, split)
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema="chuff.recorded-robustness-archive.v1", source_sha256={},
        input_sha256={}, output_sha256={}, development_seeds=plan["development_seeds"],
        evaluation_seeds=plan["evaluation_seeds"], suites=plan["suites"], modes=plan["modes"],
        selected_sources=plan["selected_sources"],
        clips=[dict(banks["evaluation"]["records"][name])
               for name in plan["selected_sources"]["evaluation"]],
        background_clips={split: [dict(filename=clip["filename"], category=clip["category"],
                                       sha256=clip["sha256"]) for clip in clips]
                          for split, clips in background_clips.items()})
    for name in SOURCE_FILES:
        content = (root / name).read_bytes()
        dest = output / "source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        manifest["source_sha256"][name] = digest(content)
    inputs = [("protocol.json", protocol_path),
              ("extended-catalog.json", extended_catalog)]
    for split in ("development", "evaluation"):
        inputs.append((f"esc10-{split}.json", resolve(plan["background_catalogs"][split])))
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
                    rows, scene_info = run_stream(seed, split, suite, plan,
                                                  banks[split], backgrounds[split])
                    summary = summarize_rows(rows)
                    summary["scene"] = scene_info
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
    assert manifest["schema"] == "chuff.recorded-robustness-archive.v1"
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
