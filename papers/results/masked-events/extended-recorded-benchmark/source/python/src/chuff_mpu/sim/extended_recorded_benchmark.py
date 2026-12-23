"""Full-duration recorded-source benchmark for extended catalog categories.

Speech, footsteps and sustained alarms have variable full durations
(0.3-76 s). Unlike the 5 s ESC-10 replay protocol, episodes are complete
recordings scheduled sequentially over a continuous overlap-added recorded
background, with the full clip played (no cropping). A common room/microphone
channel varies by seed; background change/modulation is a declared suite.
Source-removal probes are evaluator-only copies of the prior learner state.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import wave

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter, resample_poly, get_window
import soundfile as sf

from chuff_mpu.aligned_foreground import AlignedAttentionConfig, AlignedBandForegroundLearner
from chuff_mpu.band_attention import BandAttentionConfig, BandForegroundLearner
from chuff_mpu.continuous_frame_windows import ContinuousFrameWindowAdapter, FrameWindowSettings
from chuff_mpu.published_attention import MCRAConfig, MCRAForegroundLearner, PCENConfig, PCENForegroundLearner
from chuff_mpu.sim.localization import DETECTED, overlap_iou
from chuff_mpu.sim.recorded_scene import BACKGROUNDS, load_audio
from chuff_mpu.sim.scene import SceneConfig, SceneFrame


SCHEMA = "chuff.extended-recorded-benchmark-protocol.v1"
CATEGORIES = ("speech", "footsteps", "sustained_alarm")
MODES = ("quiet_band", "continuous_quiet", "pcen", "mcra",
         "cosine", "aligned", "multi", "aligned_multi")
SUITES = ("recorded/-6/positive", "changed/-6/positive", "recorded/-6/control")
DEVELOPMENT_SEEDS = [8000, 8001]
EVALUATION_SEEDS = [8100, 8101, 8102, 8103, 8104]
REPEATS = 3
GAP_S = 2.0
WARMUP_S = 3.0
SNR_DB = -6.0
LOCALIZATION_IOU = .25
SOURCE_FILES = (
    "python/src/chuff_mpu/sim/extended_recorded_benchmark.py",
    "python/src/chuff_mpu/sim/extended_catalog.py",
    "python/src/chuff_mpu/sim/recorded_scene.py",
    "python/src/chuff_mpu/sim/scene.py",
    "python/src/chuff_mpu/sim/localization.py",
    "python/src/chuff_mpu/attention.py",
    "python/src/chuff_mpu/band_attention.py",
    "python/src/chuff_mpu/published_attention.py",
    "python/src/chuff_mpu/aligned_foreground.py",
    "python/src/chuff_mpu/continuous_frame_windows.py",
    "python/src/chuff_mpu/streaming_stft.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def protocol():
    return dict(schema=SCHEMA, task="ch-6w4.11.1",
        development_seeds=list(DEVELOPMENT_SEEDS),
        evaluation_seeds=list(EVALUATION_SEEDS),
        frozen_before_evaluation=True,
        suites=list(SUITES), categories=list(CATEGORIES),
        modes=list(MODES), repeats=REPEATS, gap_s=GAP_S, warmup_s=WARMUP_S,
        snr_db=SNR_DB, localization_iou=LOCALIZATION_IOU,
        extended_catalog="papers/data/extended-recorded/catalog.json",
        background_catalogs={"development": "papers/data/esc10-active-support-evaluation/catalog.json",
                             "evaluation": "papers/data/esc10-published-evaluation/catalog.json"},
        conditions=dict(recorded="continuous overlap-added ESC-10 5 s background grains; no modulation or step change",
                        changed="same background with 1.3 Hz .45 depth amplitude modulation and halfway 1.35 level plus 340 Hz tone change"),
        scene="variable-duration full clips scheduled in repeated presentations over continuous recorded background; one-second windows; full room/microphone channel and post-channel whole-clip SNR calibration",
        metrics=["Episode/window detection and localized detection",
                 "Episode/window repeat identity and localized repeat identity",
                 "Wrong identity", "Background/control attention and admissions",
                 "Duplicate prototype admissions", "Source-deletion identity and source-dependent repeat episodes"],
        uncertainty="Paired seed bootstrap over evaluation seeds, 10,000 draws; source groups disjoint across development/evaluation",
        scope="Full-duration recorded speech/footstep/sustained-alarm source identities with procedural room/microphone/background mixing; not semantic category recognition or field robustness",
        limitations=["Backgrounds are ESC-10 5 s grains overlap-added synthetically",
                     "Extended clips contain their own ambience and no onset annotations",
                     "Single foreground episode at a time; overlapping sources are a separate robustness task",
                     "Settings frozen before evaluation; no per-mode tuning"])


def load_full_extended(catalog_path, cache):
    catalog = json.loads(Path(catalog_path).read_text())
    if catalog.get("schema") != "chuff.recorded.extended-catalog.v1":
        raise ValueError("unsupported extended catalog schema")
    result = {"development": {}, "evaluation": {}, "records": {}}
    for split in ("development", "evaluation"):
        for clip in catalog["clips"]:
            if clip["split"] != split or clip["category"] not in CATEGORIES:
                continue
            path = Path(cache) / clip["category"] / clip["filename"]
            content = path.read_bytes()
            if digest(content) != clip["sha256"] or len(content) != clip["bytes"]:
                raise ValueError(f"extended clip checksum/size mismatch: {clip['filename']}")
            if clip["audio"]["format"] == "WAV":
                with wave.open(io.BytesIO(content), "rb") as handle:
                    if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
                        raise ValueError("expected mono PCM16 speech WAV")
                    rate = handle.getframerate()
                    signal = np.frombuffer(handle.readframes(handle.getnframes()),
                                           dtype="<i2").astype(np.float64) / 32768.0
            else:
                data, rate = sf.read(io.BytesIO(content), dtype="float64", always_2d=True)
                signal = data.mean(axis=1)
            if rate != 16000:
                divisor = int(np.gcd(16000, rate))
                signal = resample_poly(signal, 16000 // divisor, rate // divisor)
            expected = int(round(clip["audio"]["duration_s"] * 16000))
            if abs(len(signal) - expected) > 2 or not np.isfinite(signal).all() or len(signal) < 100:
                raise ValueError(f"invalid full-duration resampling: {clip['filename']}")
            signal.setflags(write=False)
            result[split][clip["filename"]] = signal
            result["records"][clip["filename"]] = dict(
                filename=clip["filename"], category=clip["category"], split=split,
                source_group=clip["source_group"], sha256=clip["sha256"],
                bytes=clip["bytes"], duration_s=clip["audio"]["duration_s"],
                samples=int(len(signal)))
    for split in ("development", "evaluation"):
        if len(result[split]) < 10:
            raise ValueError("expected speech, footsteps and sustained alarms in extended split")
    return result


def load_backgrounds(split, catalog_path, cache):
    catalog = json.loads(Path(catalog_path).read_text())
    clips = [clip for clip in catalog["clips"] if clip["category"] in BACKGROUNDS]
    if len(clips) < len(BACKGROUNDS):
        raise ValueError("incomplete background catalog")
    audio = load_audio(clips, cache)
    return audio, clips


def _positions(length, win_length, hop):
    fade = get_window("hann", win_length)
    starts = range(-win_length // 2, length, hop)
    for start in starts:
        lo, hi = max(start, 0), min(start + win_length, length)
        if lo >= hi:
            continue
        yield lo, hi, fade[lo - start:hi - start]


class ExtendedRecordedScene:
    """Continuous recorded background plus full-duration extended clips."""

    def __init__(self, seed, split, *, condition="recorded", snr_db=SNR_DB,
                 control=False, bank, background_audio, settings=None):
        if split not in bank or split not in ("development", "evaluation"):
            raise ValueError("unknown split")
        if condition not in ("recorded", "changed"):
            raise ValueError("unknown background condition")
        self.settings = settings or SceneConfig(rounds=10, snr_db=float(snr_db), collect_stems=True,
                                                snr_reference="post_residual")
        self.seed, self.split, self.condition, self.control = seed, split, condition, control
        self.snr_db = float(snr_db)
        sr = 16000
        rng_env = np.random.default_rng(np.random.SeedSequence([seed, 1801]))
        clips = sorted(bank[split]) if not control else sorted(bank[split])
        schedule_rng = np.random.default_rng(np.random.SeedSequence([seed, 1802]))
        order = []
        for _ in range(REPEATS):
            cycle = list(clips)
            schedule_rng.shuffle(cycle)
            order.extend(cycle)
        episodes, cursor, occurrence = [], WARMUP_S, Counter()
        for index, filename in enumerate(order):
            signal = bank[split][filename]
            duration = len(signal) / sr
            occurrence[filename] += 1
            start_s, stop_s = cursor, cursor + duration
            record = bank["records"][filename]
            episodes.append(dict(episode_id=index, recording_id=filename,
                category=record["category"],
                occurrence=occurrence[filename], start_s=start_s, stop_s=stop_s,
                duration_s=duration, start_sample=int(round(start_s * sr)),
                stop_sample=int(round(stop_s * sr)), sha256=bank["records"][filename]["sha256"]))
            cursor = stop_s + GAP_S
        total_frames = int(math.ceil((cursor + GAP_S) / 1.0))
        total_samples = total_frames * sr
        self.episodes = episodes
        self.total_frames = total_frames
        # Continuous recorded background from overlap-added 5 s ESC-10 clips.
        background = np.zeros(total_samples, dtype=np.float64)
        names = sorted(background_audio)
        if not names:
            raise ValueError("no background recordings")
        grain_rng = np.random.default_rng(np.random.SeedSequence([seed, 1803]))
        grain_len = 5 * sr
        fade = get_window("hann", grain_len + 1)[:-1]
        for start in range(-grain_len // 2, total_samples, grain_len // 2):
            name = names[int(grain_rng.integers(0, len(names)))]
            signal = np.asarray(background_audio[name], dtype=np.float64)
            if len(signal) != grain_len:
                raise ValueError("background clip must be complete 5 s")
            scale = .025 / max(float(np.sqrt(np.mean(signal ** 2))), 1e-12)
            scale *= 10 ** (float(grain_rng.uniform(-3, 3)) / 20)
            lo, hi = max(start, 0), min(start + grain_len, total_samples)
            if lo < hi:
                background[lo:hi] += signal[lo - start:hi - start] * fade[lo - start:hi - start] * scale
        if condition == "changed":
            time = np.arange(total_samples) / sr
            phase = float(rng_env.uniform(0, 2 * np.pi))
            background *= 1 + .45 * np.sin(2 * np.pi * 1.3 * time + phase)
            halfway = total_samples // 2
            background[halfway:] += .7 * .025 * np.sin(
                2 * np.pi * 340 * time[halfway:] + phase)
            background[halfway:] *= 1.35
        # Fixed room/microphone channel for this seed.
        room_len = max(8, int(rng_env.uniform(.03, .25) * sr))
        impulse = np.zeros(room_len)
        impulse[0] = 1.0
        for _ in range(24):
            delay = int(rng_env.uniform(.004, .25) * sr)
            delay = min(delay, room_len - 1)
            impulse[delay] += rng_env.uniform(-.5, .5) * np.exp(-4 * delay / room_len)
        low = float(rng_env.uniform(60, 450))
        high = float(rng_env.uniform(2800, .45 * sr))
        mic_b, mic_a = butter(2, [low, high], btype="bandpass", fs=sr)
        mic_gain = float(10 ** (rng_env.uniform(-6, 6) / 20))
        def channel(signal):
            values = fftconvolve(signal, impulse)
            values = lfilter(mic_b, mic_a, values) * mic_gain
            return values
        background_ch = channel(background)[:total_samples]
        # Episodes: full clip, room/mic channel and whole-clip post-channel SNR.
        source_track = np.zeros(total_samples, dtype=np.float64)
        episode_tracks = {}
        for episode in (() if control else episodes):
            signal = np.array(bank[split][episode["recording_id"]], dtype=np.float64, copy=True)
            ramp = min(int(.01 * sr), len(signal) // 2)
            if ramp:
                signal[:ramp] *= np.linspace(0, 1, ramp)
                signal[-ramp:] *= np.linspace(1, 0, ramp)
            filtered = channel(signal)
            start = episode["start_sample"]
            interval = slice(start, start + len(signal))
            residual = background_ch[interval]
            source_active = filtered[:len(signal)]
            residual_rms = float(np.sqrt(np.mean(residual ** 2)))
            source_rms = float(np.sqrt(np.mean(source_active ** 2)))
            scale = residual_rms * 10 ** (snr_db / 20) / max(source_rms, 1e-12)
            filtered *= scale
            stop = min(total_samples, start + len(filtered))
            source_track[start:stop] += filtered[:stop - start]
            episode["measured_snr_db"] = float(20 * np.log10(
                max(float(np.sqrt(np.mean(filtered[:len(signal)] ** 2))), 1e-12)
                / max(residual_rms, 1e-12)))
            track = np.zeros(total_samples, dtype=np.float64)
            track[start:stop] = filtered[:stop - start]
            episode_tracks[episode["episode_id"]] = track
        mixture = background_ch + source_track
        self.parameters = dict(seed=seed, split=split, condition=condition, snr_db=snr_db,
            control=control, total_seconds=total_frames, background_audio=names,
            background_grains_grain_len=5.0, episodes=episodes,
            room_length_s=room_len / sr, microphone_low_hz=low, microphone_high_hz=high,
            microphone_gain_db=float(20 * np.log10(mic_gain)),
            background_sha256=digest(background_ch.astype("<f8").tobytes()))
        # Build one-second frames from the continuous mixture.
        self._frames = []
        for step in range(total_frames):
            lo, hi = step * sr, (step + 1) * sr
            active = [episode for episode in episodes
                      if episode["start_sample"] < hi and episode["stop_sample"] > lo]
            if len(active) > 1:
                raise ValueError("episodes overlap; overlap is a separate robustness suite")
            label = None
            current = np.zeros(sr, dtype=np.float64)
            parameters = None
            event_start = event_stop = None
            active_snr = None
            if active and not control:
                episode = active[0]
                label = episode["recording_id"]
                overlap_start = max(lo, episode["start_sample"])
                overlap_stop = min(hi, episode["stop_sample"])
                event_start = (overlap_start - lo) / sr
                event_stop = (overlap_stop - lo) / sr
                current = episode_tracks[episode["episode_id"]][lo:hi]
                active_snr = episode["measured_snr_db"]
                parameters = dict(episode_id=episode["episode_id"], recording_id=label,
                    category=episode["category"], occurrence=episode["occurrence"],
                    duration_s=episode["duration_s"], start_s=episode["start_s"],
                    stop_s=episode["stop_s"], episode_offset_s=(lo - episode["start_sample"]) / sr,
                    event_start_s=event_start, event_stop_s=event_stop,
                    measured_snr_db=episode["measured_snr_db"])
            audio = mixture[lo:hi]
            background_frame = background_ch[lo:hi]
            source_frame = source_track[lo:hi]
            without_current = audio - current if label is not None else audio.copy()
            background_changed = condition == "changed" and step == total_frames // 2
            self._frames.append(SceneFrame(
                audio=audio.astype(np.float32), label=label, nuisance=False,
                background_changed=background_changed, active_snr_db=active_snr,
                event_start_s=event_start, event_stop_s=event_stop,
                previous_source_tail_s=0.0,
                background_audio=background_frame.astype(np.float32),
                source_audio=source_frame.astype(np.float32),
                current_source_audio=current.astype(np.float32),
                without_current_source_audio=without_current.astype(np.float32),
                post_channel_background_snr_db=active_snr,
                post_channel_residual_snr_db=active_snr,
                source_parameters=parameters))

    def __iter__(self):
        return iter(self._frames)

    def __len__(self):
        return len(self._frames)


class ContinuousQuietLearner:
    """Continuous-frame adapter wrapper exposing the clip observe contract."""
    def __init__(self):
        self._inner = BandForegroundLearner(BandAttentionConfig())
        self._adapter = ContinuousFrameWindowAdapter(
            self._inner, FrameWindowSettings(16000, 512, 160, 16000))

    @property
    def settings(self):
        return self._inner.settings

    @property
    def memory_size(self):
        return self._inner.memory_size

    def observe(self, clip):
        emitted = self._adapter.push(clip)
        if len(emitted) != 1:
            raise ValueError("expected exactly one completed window")
        return emitted[0]


def make_learners():
    return {
        "quiet_band": BandForegroundLearner(BandAttentionConfig()),
        "continuous_quiet": ContinuousQuietLearner(),
        "pcen": PCENForegroundLearner(PCENConfig()),
        "mcra": MCRAForegroundLearner(MCRAConfig()),
        "cosine": AlignedBandForegroundLearner(AlignedAttentionConfig(strategy="cosine")),
        "aligned": AlignedBandForegroundLearner(AlignedAttentionConfig(strategy="aligned")),
        "multi": AlignedBandForegroundLearner(AlignedAttentionConfig(strategy="multi")),
        "aligned_multi": AlignedBandForegroundLearner(AlignedAttentionConfig(strategy="aligned_multi")),
    }


def _region_iou(row):
    if row.get("region_start_s") is None or row.get("event_start_s") is None:
        return None
    try:
        return overlap_iou((row["region_start_s"], row["region_stop_s"]),
                           (row["event_start_s"], row["event_stop_s"]))
    except ValueError:
        return None


def run_stream(seed, split, suite, plan, bank, background_audio):
    condition, snr, kind = suite.split("/")
    scene = ExtendedRecordedScene(seed, split, condition=condition, snr_db=float(snr),
        control=kind == "control", bank=bank, background_audio=background_audio)
    learners = make_learners()
    rows = []
    assigned = {mode: {} for mode in MODES}
    admitted_episode = {mode: {} for mode in MODES}
    for step, frame in enumerate(scene):
        params = frame.source_parameters or {}
        for mode, learner in learners.items():
            probe = (deepcopy(learner).observe(frame.without_current_source_audio)
                     if frame.label is not None else None)
            probe_current = False
            if probe is not None:
                prior = (probe.prototype_id is not None
                         and probe.prototype_id in admitted_episode[mode]
                         and admitted_episode[mode][probe.prototype_id] != params.get("episode_id"))
                probe_current = (probe.status == "recognised" and prior
                                 and assigned[mode].get(probe.prototype_id) == frame.label)
            observation = learner.observe(frame.audio)
            row = dict(seed=seed, split=split, suite=suite, step=step, mode=mode,
                episode_id=params.get("episode_id"), recording_id=frame.label,
                category=params.get("category"), occurrence=params.get("occurrence"),
                event_start_s=frame.event_start_s, event_stop_s=frame.event_stop_s,
                episode_duration_s=params.get("duration_s"),
                episode_offset_s=params.get("episode_offset_s"),
                source_snr_db=params.get("measured_snr_db"),
                background_changed=frame.background_changed,
                status=observation.status, prototype_id=observation.prototype_id,
                novelty=observation.novelty, salience=observation.salience,
                memory_size=getattr(learner, "memory_size", None),
                region_start_s=observation.region_start_s,
                region_stop_s=observation.region_stop_s,
                probe_status=None if probe is None else probe.status,
                probe_prototype_id=None if probe is None else probe.prototype_id,
                probe_current_class=bool(probe_current))
            rows.append(row)
            if observation.status == "learned":
                assigned[mode][observation.prototype_id] = frame.label
                admitted_episode[mode][observation.prototype_id] = params.get("episode_id")
    return rows, scene.parameters


def summarize_rows(rows):
    first = rows[0]
    seed, split, suite = first["seed"], first["split"], first["suite"]
    modes = {}
    for mode in MODES:
        selected = [row for row in rows if row["mode"] == mode]
        assigned, admitted_episode = {}, {}
        learned_labels = set()
        counts = Counter()
        episodes = {}
        for row in selected:
            label = row["recording_id"]
            if label is None:
                counts["background_windows"] += 1
                status = row["status"]
                counts["background_attention"] += status in DETECTED
                counts["background_admissions"] += status == "learned"
                continue
            episode = row["episode_id"]
            item = episodes.setdefault(episode, dict(recording_id=label, occurrence=row["occurrence"],
                detected=False, localized=False, correct=False, localized_correct=False,
                wrong=False, deletion=False, probe_attention=False))
            counts["event_windows"] += 1
            status = row["status"]
            detected = status in DETECTED
            iou = _region_iou(row)
            localized = iou is not None and iou >= LOCALIZATION_IOU
            counts["detected_windows"] += detected
            counts["localized_detected_windows"] += detected and localized
            item["detected"] |= detected
            item["localized"] |= detected and localized
            prior_proto = (row["prototype_id"] is not None
                           and row["prototype_id"] in admitted_episode
                           and admitted_episode[row["prototype_id"]] != episode)
            correct = (status == "recognised" and prior_proto
                       and assigned.get(row["prototype_id"]) == label)
            wrong = (status == "recognised" and prior_proto
                     and assigned.get(row["prototype_id"]) != label)
            counts["correct_windows"] += correct
            counts["localized_correct_windows"] += correct and localized
            counts["wrong_windows"] += wrong
            item["correct"] |= correct
            item["localized_correct"] |= correct and localized
            item["wrong"] |= wrong
            if row["occurrence"] >= 3:
                counts["eligible_repeat_windows"] += 1
                counts["repeat_correct_windows"] += correct
                counts["localized_repeat_correct_windows"] += correct and localized
                item["repeat_eligible"] = True
            if row["probe_current_class"]:
                item["deletion"] = True
            if row["probe_status"] in DETECTED:
                item["probe_attention"] = True
            if row["status"] == "learned":
                counts["event_admissions"] += 1
                if label in learned_labels:
                    counts["duplicate_admissions"] += 1
                learned_labels.add(label)
                assigned[row["prototype_id"]] = label
                admitted_episode[row["prototype_id"]] = episode
        rates = {}
        def rate(key, denominator):
            return counts[key] / counts[denominator] if counts[denominator] else None
        rates["window_detection_rate"] = rate("detected_windows", "event_windows")
        rates["localized_window_detection_rate"] = rate("localized_detected_windows", "event_windows")
        rates["window_repeat_identity_rate"] = rate("correct_windows", "event_windows")
        rates["localized_window_repeat_identity_rate"] = rate("localized_correct_windows", "event_windows")
        rates["repeat_window_identity_rate"] = rate("repeat_correct_windows", "eligible_repeat_windows")
        rates["localized_repeat_window_identity_rate"] = rate("localized_repeat_correct_windows",
                                                              "eligible_repeat_windows")
        rates["wrong_identity_rate"] = rate("wrong_windows", "event_windows")
        rates["background_attention_rate"] = rate("background_attention", "background_windows")
        rates["background_admissions"] = counts["background_admissions"]
        rates["duplicate_admissions"] = counts["duplicate_admissions"]
        if episodes:
            total = len(episodes)
            repeat_items = [item for item in episodes.values() if item.get("repeat_eligible")]
            counts["episodes"] = total
            counts["detected_episodes"] = sum(item["detected"] for item in episodes.values())
            counts["localized_episodes"] = sum(item["localized"] for item in episodes.values())
            counts["repeat_episodes"] = len(repeat_items)
            counts["correct_repeat_episodes"] = sum(item["correct"] for item in repeat_items)
            counts["localized_correct_repeat_episodes"] = sum(item["localized_correct"] for item in repeat_items)
            counts["deletion_repeat_episodes"] = sum(item["deletion"] for item in repeat_items)
            counts["source_dependent_repeat_episodes"] = sum(
                item["correct"] and not item["deletion"] for item in repeat_items)
            counts["wrong_episodes"] = sum(item["wrong"] for item in episodes.values())
            rates["episode_detection_rate"] = rate("detected_episodes", "episodes")
            rates["localized_episode_detection_rate"] = rate("localized_episodes", "episodes")
            rates["episode_repeat_identity_rate"] = rate("correct_repeat_episodes", "repeat_episodes")
            rates["localized_episode_repeat_identity_rate"] = rate("localized_correct_repeat_episodes", "repeat_episodes")
            rates["deletion_repeat_identity_rate"] = rate("deletion_repeat_episodes", "repeat_episodes")
            rates["source_dependent_repeat_rate"] = rate(
                "source_dependent_repeat_episodes", "repeat_episodes")
            rates["wrong_episode_rate"] = rate("wrong_episodes", "episodes")
        else:
            for key in ("episode_detection_rate", "localized_episode_detection_rate",
                        "episode_repeat_identity_rate", "localized_episode_repeat_identity_rate",
                        "deletion_repeat_identity_rate", "source_dependent_repeat_rate",
                        "wrong_episode_rate"):
                rates[key] = None
        modes[mode] = dict(counts=dict(counts), rates=rates)
    return dict(seed=seed, split=split, suite=suite, modes=modes)


METRICS = ("window_detection_rate", "localized_window_detection_rate",
           "episode_detection_rate", "localized_episode_detection_rate",
           "repeat_window_identity_rate", "localized_repeat_window_identity_rate",
           "episode_repeat_identity_rate", "localized_episode_repeat_identity_rate",
           "wrong_identity_rate", "wrong_episode_rate",
           "background_attention_rate", "background_admissions",
           "duplicate_admissions", "deletion_repeat_identity_rate",
           "source_dependent_repeat_rate")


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
        for metric in ("localized_episode_repeat_identity_rate", "episode_repeat_identity_rate",
                       "wrong_identity_rate", "background_attention_rate",
                       "background_admissions", "duplicate_admissions",
                       "deletion_repeat_identity_rate"):
            values = []
            for run in runs:
                left = run["modes"]["aligned_multi"]["rates"][metric]
                right = run["modes"]["quiet_band"]["rates"][metric]
                values.append(None if left is None or right is None else left - right)
            contrast[metric] = _estimate(values)
        item["contrasts"]["aligned_multi_minus_quiet_band"] = contrast
        entries.append(item)
    return dict(schema="chuff.extended-recorded-benchmark-report.v1", entries=entries,
        uncertainty="Paired seed bootstrap over evaluation seeds, 10,000 draws; conditional on fixed recordings")


def markdown(report):
    lines = ["# Extended recorded full-duration benchmark", "",
             "Full clips (speech, footsteps, sustained alarms); defaults unchanged.", "",
             "| Suite | Mode | Episode detection | Localized episode detection | Episode repeat identity | Localized repeat identity | Wrong identity | Background attention | Background admissions |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(value, key):
        item = value.get(key)
        return "—" if item is None else f"{item['mean']:.3f}"
    for entry in report["entries"]:
        for mode in MODES:
            m = entry["modes"][mode]
            lines.append(f"| {entry['suite']} | {mode} | {fmt(m,'episode_detection_rate')} | "
                f"{fmt(m,'localized_episode_detection_rate')} | {fmt(m,'episode_repeat_identity_rate')} | "
                f"{fmt(m,'localized_episode_repeat_identity_rate')} | {fmt(m,'wrong_identity_rate')} | "
                f"{fmt(m,'background_attention_rate')} | {fmt(m,'background_admissions')} |")
    lines.extend(["", report["uncertainty"], ""])
    return "\n".join(lines)


def build(protocol_path, extended_catalog, cache, output, extended_cache=Path('../data/cache/extended')):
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
    bank = load_full_extended(extended_catalog, extended_cache)
    backgrounds = {}
    background_clips = {}
    for split in ("development", "evaluation"):
        audio, clips = load_backgrounds(split, resolve(plan["background_catalogs"][split]), cache)
        backgrounds[split] = audio
        background_clips[split] = clips
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema="chuff.extended-recorded-benchmark-archive.v1",
        source_sha256={}, input_sha256={}, output_sha256={},
        development_seeds=plan["development_seeds"], evaluation_seeds=plan["evaluation_seeds"],
        suites=plan["suites"], modes=plan["modes"],
        clips=sorted(bank["records"].values(), key=lambda row: (row["split"], row["category"], row["filename"])),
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
                                                  bank, backgrounds[split])
                    summary = summarize_rows(rows)
                    summary["scene"] = scene_info
                    summaries.append(summary)
                    for row in rows:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                    print(f"{split}: {suite} seed={seed} windows={len(rows)//len(MODES)}", flush=True)
    # Archive report focuses on evaluation split; development summaries remain in summary.json.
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
    assert manifest["schema"] == "chuff.extended-recorded-benchmark-archive.v1"
    for name, expected in manifest["source_sha256"].items():
        assert digest((folder / "source" / name).read_bytes()) == expected, name
    for group in ("input_sha256", "output_sha256"):
        for name, expected in manifest[group].items():
            assert digest((folder / name).read_bytes()) == expected, name
    summaries = load("summary.json")
    report = load("report.json")
    eval_summaries = [row for row in summaries if row["split"] == "evaluation"]
    assert analysis(eval_summaries) == report
    assert markdown(report) == (folder / "report.md").read_text()
    groups = defaultdict(list)
    with gzip.open(folder / "observations.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    for row in rows:
        groups[(row["seed"], row["suite"])].append(row)
    for summary in summaries:
        recomputed = summarize_rows(groups[(summary["seed"], summary["suite"])])
        assert recomputed["modes"] == summary["modes"]
        assert recomputed["split"] == summary["split"]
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
