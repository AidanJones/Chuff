"""Integrated aligned learner on recorded speech source variants.

Uses the extended recorded catalog evaluation split (source-group-disjoint
speakers from development) as recorded source events with the procedurally
varied room/microphone environment and optional pitch/time transforms. This is
a recorded-speech follow-up to the procedural `aligned_learner_experiment`.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import wave

import numpy as np
from scipy.signal import resample_poly

from chuff_mpu.aligned_foreground import AlignedAttentionConfig, AlignedBandForegroundLearner
from chuff_mpu.sim.aligned_learner_experiment import make_learners as procedural_learners
from chuff_mpu.sim.aligned_learner_experiment import row_iou
from chuff_mpu.sim.guarded_analysis import paired
from chuff_mpu.sim.independent_scene import IndependentSourceScene, transform_source
from chuff_mpu.sim.localization import DETECTED
from chuff_mpu.sim.pitch_alignment_experiment import CONFIRMED_STATUS, run_stream
from chuff_mpu.sim.scene import SceneConfig


SCHEMA = "chuff.aligned-recorded-protocol.v1"
STRATEGIES = ("cosine", "aligned_multi")
SUITES = ("reference/post_residual", "pitch_duration/post_residual")
SOURCE_FILES = (
    "python/src/chuff_mpu/aligned_foreground.py",
    "python/src/chuff_mpu/attention.py",
    "python/src/chuff_mpu/band_attention.py",
    "python/src/chuff_mpu/sim/extended_catalog.py",
    "python/src/chuff_mpu/sim/independent_scene.py",
    "python/src/chuff_mpu/sim/pitch_alignment_experiment.py",
    "python/src/chuff_mpu/sim/aligned_learner_experiment.py",
    "python/src/chuff_mpu/sim/aligned_recorded_experiment.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def protocol():
    return dict(schema=SCHEMA, task="ch-6w4.10.10",
        development_seeds=[7800, 7801],
        evaluation_seeds=list(range(7900, 7910)),
        frozen_before_evaluation=True,
        source_catalog="papers/data/extended-recorded/catalog.json",
        source_split="evaluation", source_category="speech",
        source_scope="Six source-group-disjoint FSDD speech recordings (speakers nicolas/yweweler/lucas); footsteps and sustained alarms in the extended catalog exceed the one-second scene margin and are not included in this recorded-speech follow-up.",
        suites=list(SUITES), strategies=list(STRATEGIES),
        aligned_settings=asdict(AlignedAttentionConfig(strategy="cosine")),
        rounds=120, snr_db=-6.0, event_probability=.35,
        localization_threshold=.25,
        memory_schema="chuff.foreground.aligned-band.v1; npz snapshot persists primary embedding, identifiers, hits, bank counts and bank vectors (up to4 per prototype)",
        metrics=["Detection", "Repeat and localized repeat identity IoU>=.25",
                 "Wrong identity/merging", "Background attention/admissions",
                 "Source-deletion probes", "Stored-vector bank size/memory footprint"],
        controls="Source-deletion probes and fresh seeds; recorded speech source identity, not semantic digit recognition",
        scope="Recorded-source follow-up on extended-catalog evaluation speech clips with procedurally varied environments and optional pitch/time transforms",
        limitations=["Recorded follow-up covers speech only; footsteps and sustained alarms exceed one-second event margin",
                     "No field or semantic-relevance claim",
                     "Aligned-multi uses up to four vectors per prototype versus one for cosine"])


def load_speech_bank(catalog_path, cache):
    catalog = json.loads(Path(catalog_path).read_text())
    if catalog.get("schema") != "chuff.recorded.extended-catalog.v1":
        raise ValueError("unsupported extended catalog schema")
    clips = [clip for clip in catalog["clips"]
             if clip["split"] == protocol()["source_split"]
             and clip["category"] == protocol()["source_category"]]
    if len(clips) < 2:
        raise ValueError("recorded speech source split too small")
    bank, records = {}, []
    for clip in clips:
        path = Path(cache) / "speech" / clip["filename"]
        content = path.read_bytes()
        if digest(content) != clip["sha256"] or len(content) != clip["bytes"]:
            raise ValueError(f"recorded clip checksum mismatch: {clip['filename']}")
        with wave.open(str(path), "rb") as handle:
            if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
                raise ValueError("expected mono PCM16 speech")
            rate = handle.getframerate()
            signal = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
        if rate != 16000:
            divisor = int(np.gcd(16000, rate))
            signal = resample_poly(signal, 16000 // divisor, rate // divisor)
        if signal.shape != (int(round(clip["audio"]["duration_s"] * 16000)),) or not np.isfinite(signal).all():
            raise ValueError("invalid recorded speech resampling")
        bank[clip["filename"]] = signal
        records.append(dict(filename=clip["filename"], sha256=clip["sha256"],
                            bytes=clip["bytes"], source_group=clip["source_group"],
                            duration_s=clip["audio"]["duration_s"]))
    return bank, records


class RecordedSpeechVariantScene(IndependentSourceScene):
    def __init__(self, seed, settings, *, environment_seed, transform, audio_bank):
        self.audio_bank = audio_bank
        super().__init__(seed, settings, environment_seed=environment_seed, transform=transform)
        self.event_labels = tuple(sorted(audio_bank))

    def _event(self, label):
        if label not in self.audio_bank:
            raise ValueError("unknown recorded speech label")
        event = self.audio_bank[label].copy()
        pitch = float(np.exp(self._pitch_rng.uniform(np.log(.85), np.log(1.15))))
        requested_duration = float(self._duration_rng.uniform(.8, 1.2))
        maximum = int(.94 * self.settings.sample_rate)
        duration = min(requested_duration, maximum / len(event))
        if self.transform not in ("pitch", "pitch_duration"):
            pitch = 1.0
        if self.transform not in ("duration", "pitch_duration"):
            duration = 1.0
        result = transform_source(event, self.settings.sample_rate, pitch, duration)
        if len(result) > maximum:
            result = result[:maximum]
        if self.transform != "reference":
            ramp = min(int(.008 * self.settings.sample_rate), len(result) // 2)
            result[:ramp] *= np.linspace(0, 1, ramp)
            result[-ramp:] *= np.linspace(1, 0, ramp)
        self._source_parameters = dict(recording_id=label, pitch_ratio=pitch,
            requested_duration_factor=requested_duration,
            applied_duration_factor=duration,
            realized_duration_factor=len(result) / len(event))
        return result

    def next_frame(self):
        from dataclasses import replace
        self._source_parameters = None
        frame = super(IndependentSourceScene, self).next_frame()
        return replace(frame, source_parameters=self._source_parameters)


def make_learners():
    learners = procedural_learners()
    return {strategy: learners[strategy] for strategy in STRATEGIES}


def summarize(rows, seed, suite):
    assigned = {mode: {} for mode in STRATEGIES}
    for row in rows:
        if row["status"] == "learned" and row["prototype_id"] is not None:
            assigned[row["mode"]][row["prototype_id"]] = row["truth"]
    result = dict(seed=seed, suite=suite, strategies={})
    for mode in STRATEGIES:
        selected = [row for row in rows if row["mode"] == mode]
        from collections import Counter
        occurrences, counts = Counter(), Counter()
        for row in selected:
            truth = row["truth"]
            if truth is not None:
                occurrences[truth] += 1
                repeat = occurrences[truth] >= 2
                counts["event_windows"] += 1
                counts["detected"] += row["status"] in DETECTED
                counts["repeat_windows"] += repeat
                counts["confirmed_repeats"] += row["status"] in CONFIRMED_STATUS if repeat else 0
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
                    counts["deletion_repeat_windows"] += repeat
                    counts["deletion_repeat_correct"] += bool(
                        repeat and probe.get("current_class_recognised"))
            else:
                counts["background_windows"] += 1
                counts["background_attention"] += row["status"] in DETECTED
                counts["background_admissions"] += row["status"] == "learned"
        def rate(numerator, denominator):
            return counts[numerator] / counts[denominator] if counts[denominator] else None
        result["strategies"][mode] = dict(counts=dict(counts),
            detection_rate=rate("detected", "event_windows"),
            confirmation_rate=rate("confirmed_repeats", "repeat_windows"),
            repeat_identity_rate=rate("repeat_correct", "repeat_windows"),
            localized_repeat_identity_rate=rate("localized_repeat_correct",
                                                "localized_repeat_windows"),
            wrong_identity_rate=rate("wrong_recognitions", "event_windows"),
            background_attention_rate=rate("background_attention", "background_windows"),
            deletion_repeat_identity_rate=rate("deletion_repeat_correct",
                                              "deletion_repeat_windows"),
            false_admissions=counts["background_admissions"])
    return result


def analysis(summaries):
    from collections import defaultdict
    by_suite = defaultdict(list)
    for summary in summaries:
        by_suite[summary["suite"]].append(summary)
    entries = []
    metrics = ("detection_rate", "confirmation_rate", "repeat_identity_rate",
               "localized_repeat_identity_rate", "wrong_identity_rate",
               "background_attention_rate", "deletion_repeat_identity_rate", "false_admissions")
    for suite in sorted(by_suite):
        runs = sorted(by_suite[suite], key=lambda row: row["seed"])
        item = dict(suite=suite, n_seeds=len(runs), strategies={}, contrasts={})
        for strategy in STRATEGIES:
            item["strategies"][strategy] = {
                metric: paired([run["strategies"][strategy][metric] for run in runs])
                for metric in metrics}
        contrasts = {}
        for metric in ("repeat_identity_rate", "localized_repeat_identity_rate",
                       "wrong_identity_rate", "false_admissions"):
            values = []
            for run in runs:
                left = run["strategies"]["aligned_multi"][metric]
                right = run["strategies"]["cosine"][metric]
                values.append(None if left is None or right is None else left - right)
            contrasts[metric] = paired(values)
        item["contrasts"]["aligned_multi_minus_cosine"] = contrasts
        entries.append(item)
    return dict(schema="chuff.aligned-recorded-report.v1", entries=entries,
        uncertainty="Paired seed bootstrap over fresh evaluation seeds, 10,000 draws; conditional on six fixed recorded speech clips")


def markdown(report):
    lines = ["# Integrated aligned learner on recorded speech source variants", "",
             "Recorded-speech follow-up; defaults unchanged.", "",
             "| Suite | Strategy | Detection | Repeat identity | Localized repeat identity | Wrong identity | Background admissions | Deletion repeat identity |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    def fmt(m, key):
        value = m.get(key)
        return "—" if value is None else f"{value['mean']:.3f}"
    for entry in report["entries"]:
        for strategy in STRATEGIES:
            m = entry["strategies"][strategy]
            lines.append(f"| {entry['suite']} | {strategy} | {fmt(m, 'detection_rate')} | "
                f"{fmt(m, 'repeat_identity_rate')} | {fmt(m, 'localized_repeat_identity_rate')} | "
                f"{fmt(m, 'wrong_identity_rate')} | {fmt(m, 'false_admissions')} | "
                f"{fmt(m, 'deletion_repeat_identity_rate')} |")
    lines.extend(["", report["uncertainty"], ""])
    return "\n".join(lines)


def build(protocol_path, catalog_path, cache, output):
    plan = json.loads(Path(protocol_path).read_text())
    if plan != protocol():
        raise ValueError("protocol differs from runner")
    bank, clip_records = load_speech_bank(catalog_path, cache)
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[4]
    manifest = dict(schema="chuff.aligned-recorded-archive.v1", source_sha256={},
        input_sha256={}, output_sha256={}, seeds=plan["evaluation_seeds"],
        suites=plan["suites"], strategies=list(STRATEGIES), clips=clip_records)
    for name in SOURCE_FILES:
        content = (root / name).read_bytes()
        destination = output / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        manifest["source_sha256"][name] = digest(content)
    for source, name in ((protocol_path, "protocol.json"),
                         (catalog_path, "catalog.json")):
        content = Path(source).read_bytes()
        destination = output / "input" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        manifest["input_sha256"]["input/" + name] = digest(content)
    summaries = []
    with gzip.open(output / "observations.jsonl.gz", "wt", encoding="utf-8") as stream:
        for suite in plan["suites"]:
            transform, reference = suite.split("/")
            for seed in plan["evaluation_seeds"]:
                settings = SceneConfig(rounds=plan["rounds"], collect_stems=True,
                    snr_db=plan["snr_db"], snr_reference=reference,
                    nuisance_probability=0, event_probability=plan["event_probability"])
                scene = RecordedSpeechVariantScene(seed, settings,
                    environment_seed=100500 + seed, transform=transform, audio_bank=bank)
                learners = make_learners()
                rows, _, max_error = run_stream(scene, learners, probes=True, seed=seed)
                summary = summarize(rows, seed, suite)
                for mode, learner in learners.items():
                    patterns = getattr(learner, "_patterns", [])
                    banks = [len(getattr(pattern, "bank", [pattern.embedding]))
                             for pattern in patterns]
                    summary["strategies"][mode]["memory"] = dict(
                        prototypes=len(patterns), stored_vectors=sum(banks),
                        max_bank=max(banks) if banks else 0,
                        match_calls=learner.match_calls, bank_appends=learner.bank_appends)
                summary["max_component_error"] = max_error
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
    assert manifest["schema"] == "chuff.aligned-recorded-archive.v1"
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
    assert all(row["truth"] in {clip["filename"] for clip in manifest["clips"]}
               for row in rows if row["truth"] is not None)
    print(f"{len(rows)} recorded-speech decisions: hashes, summaries, paired report and source-disjoint labels verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "audit"))
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("../data/cache/extended"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        build(args.protocol, args.catalog, args.cache, args.output)
    else:
        audit(args.folder)


if __name__ == "__main__":
    main()
