"""Pitch/duration-tolerant identity matching on matched channel evidence.

This module extends the matched -6 dB post-residual channel study (see
`chuff_mpu.sim.channel_experiment`) with an evaluator-side identity matching
layer over stored prototype embeddings. Three strategies are compared on the
same evidence, causally (only prototypes admitted before a query are visible):

* ``cosine``: fixed cosine matching against the single stored prototype
  embedding, the learner's own KNN rule (match when cosine similarity reaches
  ``1 - match_distance``).
* ``aligned``: bounded frequency alignment, where the stored exemplar is
  resampled along the mel-band frequency axis by a bounded scale search
  (``ALIGNMENT_SCALE_LIMITS``) before cosine matching.
* ``multi``: multiple exemplars, where each prototype keeps a bounded causal
  bank of vectors (up to ``EXEMPLAR_BANK_MAX``) and a query matches when any
  stored vector reaches the cosine threshold. A query that matches a
  prototype is appended to that prototype's bank, so later, more-transformed
  repeats can match an earlier observation of the same source.

Learner frontends (original, quiet-band, calibrated-gain) and their calibrated
masking, false-admission and source-deletion controls are unchanged. The
matching layer only reads existing private memory objects and observation
embeddings; it does not change selection, confirmation, admission or stored
vectors. No oracle pitch, duration or transform parameters are used: the
matching layer never reads frame source parameters or evaluator labels for
matching (labels are only used after the decision to score identity).
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from chuff_mpu.attention import AttentionConfig, ForegroundLearner
from chuff_mpu.band_attention import BandForegroundLearner
from chuff_mpu.gain_attention import CalibratedGainForegroundLearner
from chuff_mpu.sim.channel_metrics import intervention_metrics
from chuff_mpu.sim.independent_scene import TRANSFORMS, IndependentSourceScene
from chuff_mpu.sim.localization import DETECTED, overlap_iou, score_regions
from chuff_mpu.sim.masked_experiment import class_metrics
from chuff_mpu.sim.scene import SceneConfig

STRATEGIES = ("cosine", "aligned", "multi")
ALIGNMENT_SCALE_LIMITS = (0.9, 1.1)
ALIGNMENT_SCALE_COUNT = 21
EXEMPLAR_BANK_MAX = 4
CONFIRMED_STATUS = ("learned", "recognised")
LOCALIZATION_THRESHOLD = 0.25

_SOURCE_FILES = ["python/src/chuff_mpu/attention.py", "python/src/chuff_mpu/band_attention.py",
    "python/src/chuff_mpu/gain_attention.py", "python/src/chuff_mpu/sim/scene.py",
    "python/src/chuff_mpu/sim/challenge_scene.py", "python/src/chuff_mpu/sim/varied_scene.py",
    "python/src/chuff_mpu/sim/independent_scene.py", "python/src/chuff_mpu/sim/channel_metrics.py",
    "python/src/chuff_mpu/sim/localization.py", "python/src/chuff_mpu/sim/masked_experiment.py",
    "python/src/chuff_mpu/sim/pitch_alignment_experiment.py", "python/pyproject.toml",
    "python/uv.lock"]


def similarity_threshold():
    """Cosine similarity at or above which an exemplar matches."""
    return 1.0 - AttentionConfig().match_distance


# ---------------------------------------------------------------------------
# Embedding feature geometry and bounded frequency alignment


def split_embedding(vector, settings):
    """Reshape a 3*bands learner embedding into its three band segments."""
    values = np.asarray(vector, dtype=np.float64)
    bands = settings.bands
    if values.ndim != 1 or values.size != 3 * bands:
        raise ValueError("expected a 1-D learner embedding of length 3*bands")
    return values.reshape(3, bands)


def band_frequency_table(settings):
    """One representative frequency per mel band, from the learner geometry."""
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    edges = 700 * (10 ** (np.linspace(mel(100), mel(settings.sample_rate / 2),
        settings.bands + 2) / 2595) - 1)
    return edges[1:-1]


def _cosine(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _norm(vector):
    values = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(values))
    return values / norm if norm > 1e-12 else values


def align_similarity(exemplar, query, settings):
    """Best cosine similarity of an exemplar aligned to the query.

    The exemplar is resampled along the frequency axis by a bounded scale
    search; the scale never leaves ``ALIGNMENT_SCALE_LIMITS``. The returned
    scale is estimated from the two vectors, not an oracle.
    """
    exemplar_segments = split_embedding(exemplar, settings)
    query_segments = split_embedding(query, settings)
    frequencies = band_frequency_table(settings)
    best_score, best_scale = -1.0, None
    for scale in np.geomspace(ALIGNMENT_SCALE_LIMITS[0], ALIGNMENT_SCALE_LIMITS[1], ALIGNMENT_SCALE_COUNT):
        aligned = np.concatenate([
            np.interp(frequencies / scale, frequencies, exemplar_segments[segment])
            for segment in range(3)])
        score = _cosine(aligned, np.concatenate([query_segments[segment] for segment in range(3)]))
        if score > best_score:
            best_score, best_scale = float(score), float(scale)
    return best_score, best_scale


# ---------------------------------------------------------------------------
# Matching layer (evaluator side; no labels or transform parameters)


def exemplar_scores(query, vectors, settings, strategy):
    """Per-exemplar similarity under one matching strategy."""
    query_norm = _norm(query)
    scores = []
    for vector in vectors:
        vector = _norm(vector)
        if not np.linalg.norm(query_norm) or not np.linalg.norm(vector):
            scores.append(0.0)
            continue
        if strategy in ("cosine", "multi"):
            scores.append(float(np.dot(query_norm, vector)))
        else:
            score, _ = align_similarity(vector, query, settings)
            scores.append(score)
    return np.array(scores, dtype=np.float64)


def predict_identity(query, exemplars, labels, settings, strategy, threshold):
    """Predict the identity of a query against stored exemplars.

    ``exemplars`` maps exemplar id to vector; ``labels`` maps exemplar id
    to its observed class. The predicted label is the best-scoring exemplar
    when any exemplar reaches ``threshold``; ``ambiguous`` reports that
    several exemplars reached the threshold.
    """
    ids = list(exemplars)
    vectors = [exemplars[identifier] for identifier in ids]
    scores = exemplar_scores(query, vectors, settings, strategy)
    order = [ids[index] for index in np.argsort(-scores)] if len(ids) else []
    best = order[0] if order else None
    passing = [ids[index] for index, score in enumerate(scores) if score >= threshold]
    matched = bool(passing)
    predicted = labels.get(best) if matched and best is not None else None
    return {"matched": matched, "predicted": predicted, "ambiguous": len(passing) > 1,
            "passing": [labels.get(identifier) for identifier in passing],
            "scores": [float(score) for score in scores]}


def match_query(query, banks, settings, strategy, threshold):
    """Causal matching of one query against prototype exemplar banks.

    ``banks`` maps prototype id to a list of stored exemplar vectors. Each
    prototype's score is the best score over its exemplars under the chosen
    strategy. Returns best prototype and passing prototype ids.
    """
    query_norm = _norm(query)
    best_id, best_score = None, -1.0
    passing = []
    for identifier, vectors in banks.items():
        if not vectors:
            continue
        scores = exemplar_scores(query_norm, vectors, settings, strategy)
        score = float(np.max(scores))
        if score > best_score:
            best_id, best_score = identifier, score
        if score >= threshold:
            passing.append(identifier)
    return {"best_id": best_id, "best_score": best_score,
            "matched": bool(passing), "passing_ids": passing}


# ---------------------------------------------------------------------------
# Stream execution with embedding capture and source-deletion probes


def run_stream(scene, learners, *, probes=True, seed=0):
    """Feed frames to the given learners and capture observation embeddings.

    Rows mirror `chuff_mpu.sim.attention_experiment.evaluate` rows, plus the
    observation embedding of each detected window, the stored embedding at a
    prototype's admission, and the source-deletion probe outcome. Only
    frame.audio reaches the real learners.
    """
    rows, assigned = [], {mode: {} for mode in learners}
    max_error = 0.0
    for step, frame in enumerate(scene):
        recombined = frame.background_audio + frame.source_audio
        counterfactual_sum = frame.without_current_source_audio + frame.current_source_audio
        scale = max(float(np.max(np.abs(frame.audio))), 1e-6)
        error = max(float(np.max(np.abs(frame.audio - recombined))),
                     float(np.max(np.abs(frame.audio - counterfactual_sum))))
        if error > 2e-6 * scale + 1e-8:
            raise ValueError("linear component recombination failed")
        max_error = max(max_error, error)
        for mode, learner in learners.items():
            probe = None
            probe_current_class = False
            if probes and frame.label is not None:
                if frame.without_current_source_audio is None:
                    raise ValueError("counterfactual probe requires a source-removed waveform")
                probe = deepcopy(learner).observe(frame.without_current_source_audio)
                probe_current_class = (probe.status == "recognised"
                    and assigned[mode].get(probe.prototype_id) == frame.label)
            observation = learner.observe(frame.audio)
            row = {"seed": seed, "step": step, "mode": mode, "truth": frame.label,
                "nuisance": frame.nuisance, "background_changed": frame.background_changed,
                "active_snr_db_before_channel": frame.active_snr_db,
                "status": observation.status, "novelty": observation.novelty,
                "salience": observation.salience, "prototype_id": observation.prototype_id,
                "memory_size": learner.memory_size,
                "event_start_s": frame.event_start_s, "event_stop_s": frame.event_stop_s,
                "previous_source_tail_s": frame.previous_source_tail_s,
                "region_start_s": observation.region_start_s,
                "region_stop_s": observation.region_stop_s,
                "post_channel_background_snr_db": frame.post_channel_background_snr_db,
                "post_channel_residual_snr_db": frame.post_channel_residual_snr_db,
                "source_parameters": frame.source_parameters}
            if observation.embedding is not None:
                row["query_embedding"] = [float(value) for value in observation.embedding]
            if observation.status == "learned" and getattr(learner, "_patterns", None):
                row["stored_embedding"] = [float(value) for value in learner._patterns[-1].embedding]
            if probe is not None:
                row["without_current_probe"] = dict(status=probe.status,
                    prototype_id=probe.prototype_id, region_start_s=probe.region_start_s,
                    region_stop_s=probe.region_stop_s, current_class_recognised=probe_current_class)
            rows.append(row)
            if observation.status == "learned":
                assigned[mode][observation.prototype_id] = frame.label
    return rows, assigned, max_error


def exemplar_embeddings(learner):
    """Read stored prototype embeddings from the existing private memory."""
    return {pattern.identifier: np.array(pattern.embedding, dtype=np.float64)
            for pattern in getattr(learner, "_patterns", [])}


def collect_mode_evidence(learners, assigned):
    """Collect final stored exemplars and observed labels per mode.

    Exemplars without an observed class (false admissions) are reported
    separately and never used as identity labels.
    """
    evidence = {}
    for mode, learner in learners.items():
        stored = exemplar_embeddings(learner)
        exemplars, false_admission = {}, []
        for identifier, vector in stored.items():
            if identifier in assigned[mode] and assigned[mode][identifier] is not None:
                exemplars[identifier] = vector
            else:
                false_admission.append(identifier)
        labels = {identifier: label for identifier, label in assigned[mode].items()
                  if label is not None}
        evidence[mode] = dict(exemplars=exemplars, labels=labels,
            false_admission_exemplars=false_admission, settings=learner.settings)
    return evidence


# ---------------------------------------------------------------------------
# Per-strategy query records and summaries


def event_duration(row):
    if row["event_start_s"] is None or row["event_stop_s"] is None:
        return None
    return float(row["event_stop_s"] - row["event_start_s"])


def row_iou(row):
    region = (row.get("region_start_s"), row.get("region_stop_s"))
    event = (row.get("event_start_s"), row.get("event_stop_s"))
    if None in region or None in event:
        return None
    try:
        return overlap_iou(region, event)
    except ValueError:
        return None


def strategy_records(rows, mode, evidence, strategy, threshold):
    """Causal query-level match records for one mode and strategy.

    Prototypes become visible only after the step that admitted them; a
    prototype's stored vector is captured at admission (``stored_embedding``)
    rather than read from final memory. For the ``multi`` strategy a matched
    query is appended to the prototype's bounded exemplar bank, using no
    evaluator labels or transform parameters.
    """
    labels = evidence[mode]["labels"]
    settings = evidence[mode]["settings"]
    final_exemplars = evidence[mode]["exemplars"]
    banks = {}
    occurrences = Counter()
    records = []
    for row in sorted((r for r in rows if r["mode"] == mode), key=lambda r: r["step"]):
        query = row.get("query_embedding")
        query_array = np.asarray(query, dtype=np.float64) if query is not None else None
        match = None
        if query_array is not None and banks:
            match = match_query(query_array, banks, settings, strategy, threshold)
        if row.get("truth") is not None and query_array is not None:
            label = row["truth"]
            occurrences[label] += 1
            occurrence = occurrences[label]
            iou = row_iou(row)
            predicted = None
            if match is not None and match["matched"]:
                best_id = match["best_id"]
                predicted = labels.get(best_id)
                if predicted is None:
                    predicted = "unlabelled"
            passing = [labels.get(identifier, "unlabelled") for identifier in
                       (match["passing_ids"] if match else [])]
            records.append(dict(step=row["step"], truth=label, occurrence=occurrence,
                repeat=occurrence >= 2, status=row.get("status"),
                matched=bool(match and match["matched"]),
                predicted=predicted,
                best_score=(match["best_score"] if match else None),
                ambiguous=len(passing) > 1, passing=passing,
                duration_s=event_duration(row), iou=iou,
                localized=(iou is not None and iou >= LOCALIZATION_THRESHOLD)))
        # Update after evaluation: the current query cannot see its own
        # admission or its own exemplar addition.
        if row.get("status") == "learned" and row.get("prototype_id") is not None:
            identifier = row["prototype_id"]
            stored = row.get("stored_embedding")
            if stored is None:
                stored = final_exemplars.get(identifier)
            if stored is None and query_array is not None:
                stored = query
            if stored is not None and identifier not in banks:
                banks[identifier] = [np.asarray(stored, dtype=np.float64).copy()]
        if strategy == "multi" and match is not None and match["matched"]:
            identifier = match["best_id"]
            if identifier in banks and query_array is not None:
                bank = banks[identifier]
                if (len(bank) < EXEMPLAR_BANK_MAX
                        and all(_cosine(query_array, vector) < 0.999 for vector in bank)):
                    bank.append(query_array.copy())
    return records


def summarize_records(records):
    """Aggregate query-level records into identity, confusion and class effects."""
    records = [record for record in records if record.get("truth") is not None]
    confusion = {}
    per_class = {}
    repeat_queries = repeat_correct = 0
    localized_repeat_queries = localized_repeat_correct = 0
    for record in records:
        truth = record["truth"]
        predicted = record["predicted"] if record["matched"] else "none"
        item = confusion.setdefault(truth, {})
        item[predicted] = item.get(predicted, 0) + 1
        entry = per_class.setdefault(truth, dict(queries=0, identity_correct=0))
        entry["queries"] += 1
        correct = predicted == truth
        if correct:
            entry["identity_correct"] += 1
        if record.get("repeat"):
            repeat_queries += 1
            repeat_correct += bool(correct)
        if record.get("repeat") and record.get("localized"):
            localized_repeat_queries += 1
            localized_repeat_correct += bool(correct)
        if record["duration_s"] is not None:
            entry.setdefault("durations", []).append(record["duration_s"])
    for entry in per_class.values():
        entry["identity_rate"] = (entry["identity_correct"] / entry["queries"]
            if entry["queries"] else None)
        if "durations" in entry:
            entry["mean_duration_s"] = float(np.mean(entry.pop("durations")))
    identity_correct = sum(1 for record in records if record["predicted"] == record["truth"])
    matched = sum(1 for record in records if record["matched"])
    return dict(queries=len(records), matched=matched, identity_correct=identity_correct,
        identity_rate=(identity_correct / len(records) if records else None),
        matched_rate=(matched / len(records) if records else None),
        ambiguous=sum(1 for record in records if record["ambiguous"]),
        repeat_queries=repeat_queries, repeat_identity_correct=repeat_correct,
        repeat_identity_rate=(repeat_correct / repeat_queries if repeat_queries else None),
        localized_repeat_queries=localized_repeat_queries,
        localized_repeat_identity_correct=localized_repeat_correct,
        localized_repeat_identity_rate=(localized_repeat_correct / localized_repeat_queries
            if localized_repeat_queries else None),
        confusion=confusion, per_class=per_class)


def labeled_rows(mode_rows):
    """Rows with truth, with per-label occurrence index and repeat flag."""
    occurrences = Counter()
    result = []
    for row in mode_rows:
        if row["truth"] is None:
            continue
        label = row["truth"]
        occurrences[label] += 1
        result.append((row, occurrences[label], occurrences[label] >= 2))
    return result


def mode_summary(mode_rows, mode, evidence, threshold):
    """Detection/confirmation separation and per-strategy summaries."""
    labeled = labeled_rows(mode_rows)
    detected = sum(1 for row, _, _ in labeled if row["status"] in DETECTED)
    repeats = [row for row, _, repeat in labeled if repeat]
    confirmed = sum(1 for row in repeats if row["status"] in CONFIRMED_STATUS)
    strategies = {}
    for strategy in STRATEGIES:
        records = strategy_records(mode_rows, mode, evidence, strategy, threshold)
        summary = summarize_records(records)
        summary["records"] = records
        strategies[f"{mode}/{strategy}"] = summary
    return {"detection": {"rate": (detected / len(labeled) if labeled else None),
        "counts": {"event_windows": len(labeled), "detected_events": detected}},
        "confirmation": {"rate": (confirmed / len(repeats) if repeats else None),
        "counts": {"repeat_windows": len(repeats), "confirmed_repeats": confirmed}},
        "strategies": strategies}


def analyze_suite(rows, evidence, threshold):
    """Full per-seed summary: modes, strategies, class metrics and controls."""
    result = {"modes": {}}
    for mode in sorted({row["mode"] for row in rows}):
        mode_rows = [row for row in rows if row["mode"] == mode]
        mode_entry = mode_summary(mode_rows, mode, evidence, threshold)
        mode_entry["by_class"] = class_metrics(mode_rows)
        mode_entry["localization"] = score_regions(mode_rows)
        mode_entry["interventions"] = intervention_metrics(mode_rows)
        mode_entry["false_admission_exemplars"] = evidence[mode]["false_admission_exemplars"]
        result["modes"][mode] = mode_entry
    return result


# ---------------------------------------------------------------------------
# Aggregation


def _bootstrap_stats(values):
    array = np.asarray(values, dtype=float)
    draws = np.random.default_rng(731).integers(0, len(values), (10000, len(values)))
    return {"mean": float(array.mean()),
        "bootstrap_95": np.quantile(array[draws].mean(axis=1), [0.025, 0.975]).tolist()}


_STRATEGY_METRICS = ("queries", "matched", "identity_correct", "identity_rate",
    "matched_rate", "ambiguous", "repeat_queries", "repeat_identity_correct",
    "repeat_identity_rate", "localized_repeat_queries",
    "localized_repeat_identity_correct", "localized_repeat_identity_rate")


def aggregate(summaries):
    """Bootstrap over seeds for each suite/mode/strategy metric."""
    grouped = {}
    for summary in summaries:
        for mode in summary["modes"]:
            for strategy in STRATEGIES:
                key = (summary["suite"], mode, strategy)
                grouped.setdefault(key, []).append(
                    summary["modes"][mode]["strategies"][f"{mode}/{strategy}"])
    result = []
    for (suite, mode, strategy), items in sorted(grouped.items()):
        metrics = {}
        for metric in _STRATEGY_METRICS:
            values = [item[metric] for item in items]
            if any(value is None for value in values):
                metrics[metric] = None
                continue
            metrics[metric] = _bootstrap_stats(values)
        result.append(dict(suite=suite, mode=mode, strategy=strategy, metrics=metrics))
    return result


def paired_strategy_estimates(summaries):
    """Paired seed differences of each strategy metric against cosine."""
    result = []
    suite_modes = sorted({(summary["suite"], mode) for summary in summaries for mode in summary["modes"]})
    for suite, mode in suite_modes:
        values = {strategy: [] for strategy in STRATEGIES}
        for summary in summaries:
            if summary["suite"] != suite or mode not in summary["modes"]:
                continue
            for strategy in STRATEGIES:
                values[strategy].append(summary["modes"][mode]["strategies"][f"{mode}/{strategy}"])
        for metric in _STRATEGY_METRICS:
            for strategy in STRATEGIES[1:]:
                base = [item[metric] for item in values["cosine"]]
                other = [item[metric] for item in values[strategy]]
                if any(value is None for value in base + other):
                    continue
                differences = np.array(other) - np.array(base)
                draws = np.random.default_rng(731).integers(0, len(base), (10000, len(base)))
                result.append(dict(suite=suite, mode=mode, strategy=strategy, metric=metric,
                    mean=float(differences.mean()),
                    bootstrap_95=np.quantile(differences[draws].mean(axis=1), [0.025, 0.975]).tolist()))
    return result


# ---------------------------------------------------------------------------
# CLI


def save_manifest(output, args):
    root = Path(__file__).resolve().parents[4]
    hashes = {}
    for name in _SOURCE_FILES:
        content = (root / name).read_bytes()
        target = output / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    manifest = {"phase": args.phase, "seed_start": args.seed_start, "seeds": args.seeds,
        "rounds": args.rounds, "snr_db": args.snr_db, "suites": args.suites,
        "strategies": list(STRATEGIES),
        "strategy_definitions": {
            "cosine": "fixed cosine matching to the single stored prototype embedding",
            "aligned": "bounded mel-band frequency alignment (scale 0.9-1.1, 21 log steps) then cosine",
            "multi": "cosine matching against a bounded causal exemplar bank per prototype "
                     f"(up to {EXEMPLAR_BANK_MAX} exemplars, added when a query matches)"},
        "localization_threshold": LOCALIZATION_THRESHOLD,
        "source_sha256": hashes, "source_snapshot": "source/",
        "scope": "Evaluator-side identity matching over causally admitted prototype embeddings; "
                 "learner frontends, calibrated masking, false-admission and "
                 "source-deletion controls unchanged; no oracle pitch/transform "
                 "parameters or labels enter matching"}
    path = output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("development", "evaluation"), required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=120)
    parser.add_argument("--snr-db", type=float, default=-6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seed_start < 0 or args.seeds < 1 or args.rounds <= 6:
        parser.error("nonnegative seed-start, positive seeds and >6 rounds required")
    SceneConfig(rounds=args.rounds, snr_db=args.snr_db)
    conditions = [(transform, reference) for transform in TRANSFORMS for reference in ("input", "post_residual")]
    conditions.append(("background", "input"))
    args.suites = ["/".join(condition) for condition in conditions]
    args.output.mkdir(parents=True, exist_ok=False)
    save_manifest(args.output, args)
    threshold = similarity_threshold()
    summaries = []
    with gzip.open(args.output / "observations.jsonl.gz", "wt", encoding="utf-8") as stream:
        for transform, reference in conditions:
            suite = "/".join((transform, reference))
            for seed in range(args.seed_start, args.seed_start + args.seeds):
                settings = SceneConfig(rounds=args.rounds, collect_stems=True,
                    snr_db=args.snr_db, snr_reference=reference,
                    nuisance_probability=0,
                    event_probability=0 if transform == "background" else .35)
                scene = IndependentSourceScene(seed, settings, environment_seed=100000 + seed,
                    transform="reference" if transform == "background" else transform)
                learners = {"original": ForegroundLearner(), "quiet_band": BandForegroundLearner(),
                    "calibrated_gain": CalibratedGainForegroundLearner()}
                rows, assigned, max_error = run_stream(scene, learners, probes=True, seed=seed)
                evidence = collect_mode_evidence(learners, assigned)
                summary = analyze_suite(rows, evidence, threshold)
                summary.update(seed=seed, suite=suite,
                    scene=asdict(scene.settings), environment=scene.parameters,
                    snr_db=args.snr_db, max_component_recombination_error=max_error)
                summaries.append(summary)
                for row in rows:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                print(f"{suite} seed={seed}", flush=True)
    (args.output / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    (args.output / "aggregate.json").write_text(json.dumps(aggregate(summaries), indent=2), encoding="utf-8")
    (args.output / "analysis.json").write_text(json.dumps(paired_strategy_estimates(summaries), indent=2), encoding="utf-8")
    matching_path = args.output / "matching.jsonl.gz"
    with gzip.open(matching_path, "wt", encoding="utf-8") as stream:
        for summary in summaries:
            for mode in summary["modes"]:
                for strategy in STRATEGIES:
                    for record in summary["modes"][mode]["strategies"][f"{mode}/{strategy}"]["records"]:
                        stream.write(json.dumps(dict(seed=summary["seed"], suite=summary["suite"],
                            mode=mode, strategy=strategy, **record)) + "\n")


if __name__ == "__main__":
    main()
