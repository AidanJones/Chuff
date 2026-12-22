"""Mixture-only candidate-admission evidence diagnostic on observed archives."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from chuff_mpu.sim.feature_dependence_report import CONTEXTS, STAGES, in_stage, window_context
from chuff_mpu.sim.localization import DETECTED
from chuff_mpu.sim.recorded_catalog import digest


SOURCE_FILES = (
    "python/src/chuff_mpu/sim/admission_evidence.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def protocol():
    return dict(
        schema="chuff.admission-evidence-diagnostic.v1",
        task="ch-6w4.10.9",
        inputs=dict(evaluation="published-evaluation/observations.jsonl.gz",
                    probes="published-feature-dependence/probes.jsonl.gz",
                    vectors="published-feature-dependence/vectors/"),
        scope="Observed-data diagnostic only; mixture-only features from learner-owned observations and stored vectors; evaluator bed probes/labels never enter features",
        feature_definition={
            "salience": "learner observation salience",
            "novelty": "learner observation novelty",
            "region_duration_s": "detected region stop minus start",
            "band_entropy": "mean normalized entropy of three-segment actual band profile",
            "peak_band_fraction": "mean top-4 band energy fraction of actual profile",
            "temporal_cosine": "cosine between first and third actual temporal segments",
            "distance_to_stored": "learner-owned distance to candidate stored vector",
            "candidate_gap_ticks": "ticks since previous candidate observation",
            "hits_before": "candidate hit count before observation",
            "attention_rate_prev10": "own prior-10-window detected-status rate",
            "admission_rate_prev10": "own prior-10-window learned-status rate",
            "recent_embedding_similarity": "max cosine to previous 20 own actual candidate embeddings",
        },
        evaluation_label="evaluator-only bed probe feature matches stored vector conditional on actual feature matching stored vector",
        uncertainty="Descriptive observed-data counts and deterministic feature AUC/mann-whitney differences; no causal or field claim",
        limitations=["Observed fold4 recordings already inspected in papers 08-10",
                     "No new source-disjoint policy evaluation; no admission rule selected",
                     "Some recordings/regions contain other real sound energy",
                     "One-off/broadband recordings are counterexample categories, not semantic labels"],
        decision="No policy threshold proposed before a fresh source-disjoint evaluation",
    )


def auc(values, labels):
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    positives = values[labels]
    negatives = values[~labels]
    if not len(positives) or not len(negatives):
        return None
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1)
    # Tie-corrected average ranks.
    sorted_values = values[order]
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2
        start = stop
    rank_sum = ranks[labels].sum()
    return float((rank_sum - len(positives) * (len(positives) + 1) / 2) /
                 (len(positives) * len(negatives)))


def vector_features(vector, stored, bands):
    vector = np.asarray(vector, dtype=np.float64).reshape(3, bands)
    stored = np.asarray(stored, dtype=np.float64).reshape(3, bands)
    energies = []
    entropies = []
    top4 = []
    for segment in vector:
        e = segment ** 2
        e = e / max(float(e.sum()), 1e-12)
        entropies.append(float(-np.sum(e * np.log(e + 1e-12)) / np.log(bands)))
        top4.append(float(np.sort(e)[-4:].sum()))
        energies.append(e)
    def cos(a, b):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return float(np.dot(a, b) / max(na * nb, 1e-12))
    return dict(
        band_entropy=float(np.mean(entropies)),
        peak_band_fraction=float(np.mean(top4)),
        temporal_cosine=cos(vector[0], vector[2]),
        distance_to_stored=float(np.clip(1 - np.dot(vector.ravel(), stored.ravel()), 0, 2)),
    )


def derive(root):
    root = Path(root)
    probes_path = root / "published-feature-dependence/probes.jsonl.gz"
    rows_path = root / "published-evaluation/observations.jsonl.gz"
    with gzip.open(rows_path, "rt", encoding="utf-8") as stream:
        original_rows = [json.loads(line) for line in stream]
    history = defaultdict(list)
    row_lookup = {}
    for row in original_rows:
        key = (row["suite"], row["seed"], row["mode"])
        history[key].append(row)
        row_lookup[(row["suite"], row["seed"], row["mode"], row["step"])] = row
    for key in history:
        history[key].sort(key=lambda r: r["step"])
    attention_history = {}
    admission_history = {}
    for key, rows in history.items():
        attention_history[key] = {}
        admission_history[key] = {}
        statuses = [row["status"] in DETECTED for row in rows]
        learned = [row["status"] == "learned" for row in rows]
        for index, row in enumerate(rows):
            window = slice(max(0, index - 10), index)
            attention_history[key][row["step"]] = (sum(statuses[window]) /
                max(1, len(statuses[window])))
            admission_history[key][row["step"]] = (sum(learned[window]) /
                max(1, len(learned[window])))
    with gzip.open(probes_path, "rt", encoding="utf-8") as stream:
        probes = [json.loads(line) for line in stream]
    probes.sort(key=lambda r: (r["mode"], r["suite"], r["seed"], r["step"]))
    vector_cache = {}
    def get_vectors(name):
        if name not in vector_cache:
            with np.load(root / "published-feature-dependence" / name, allow_pickle=False) as data:
                vector_cache[name] = {key: data[key] for key in data.files}
        return vector_cache[name]
    recent_embeddings = defaultdict(list)
    enriched = []
    for row in probes:
        mode, suite, seed, step = row["mode"], row["suite"], row["seed"], row["step"]
        vectors = get_vectors(row["vector_file"])
        index = row["vector_index"]
        bands = vectors[f"{mode}__actual"].shape[1] // 3
        actual_vec = vectors[f"{mode}__actual"][index]
        stored_vec = vectors[f"{mode}__stored"][index]
        features = vector_features(actual_vec, stored_vec, bands)
        actual_packet = row["observations"]["actual"]
        features.update(
            salience=float(actual_packet["salience"]),
            novelty=float(actual_packet["novelty"]),
            region_duration_s=(None if actual_packet["region_start_s"] is None else
                               float(actual_packet["region_stop_s"] - actual_packet["region_start_s"])),
            candidate_gap_ticks=(None if row["previous_observation_tick"] is None else
                                 int(row["step"] - row["previous_observation_tick"] + 1)),
            hits_before=int(row["hits_before"]),
            attention_rate_prev10=float(attention_history[suite, seed, mode][step]),
            admission_rate_prev10=float(admission_history[suite, seed, mode][step]),
        )
        key = (mode, suite, seed)
        recent = recent_embeddings[key][-20:]
        if recent:
            v = np.asarray(actual_vec, dtype=np.float64)
            similarities = [float(np.dot(v, old) /
                                  max(np.linalg.norm(v) * np.linalg.norm(old), 1e-12))
                            for old in recent]
            features["recent_embedding_similarity"] = max(similarities)
        else:
            features["recent_embedding_similarity"] = None
        recent_embeddings[key].append(np.asarray(actual_vec, dtype=np.float64))
        bed_match = (actual_packet["matches_stored"] and
                     row["observations"]["bed"]["matches_stored"])
        without_match = (actual_packet["matches_stored"] and
                         row["observations"]["without_current"]["matches_stored"])
        enriched.append(dict(row=row, features=features, bed_match=bed_match,
                             without_match=without_match))
    feature_names = list(protocol()["feature_definition"])
    # Global and context/stage summaries; feature association only on actual-match windows.
    summary = {}
    for mode in sorted({item["row"]["mode"] for item in enriched}):
        selected = [item for item in enriched if item["row"]["mode"] == mode]
        mode_result = dict(contexts={}, stages={})
        for stage in STAGES:
            rows = [item for item in selected if in_stage(item["row"], stage)]
            eligible = [item for item in rows if item["row"]["observations"]["actual"]["matches_stored"]]
            labels = [item["bed_match"] for item in eligible]
            feature_stats = {}
            for feature in feature_names:
                pairs = [(item["features"][feature], item["bed_match"]) for item in eligible
                         if item["features"][feature] is not None]
                values = [pair[0] for pair in pairs]
                labs = [pair[1] for pair in pairs]
                pos = [v for v, l in pairs if l]
                neg = [v for v, l in pairs if not l]
                feature_stats[feature] = dict(
                    n=len(pairs), auc=auc(values, labs),
                    positive_mean=float(np.mean(pos)) if pos else None,
                    negative_mean=float(np.mean(neg)) if neg else None)
            contexts = Counter(window_context(item["row"]) for item in rows)
            mode_result["stages"][stage] = dict(
                windows=len(rows), actual_matches=len(eligible),
                bed_matches=sum(labels),
                conditional_bed_rate=(sum(labels) / len(eligible) if eligible else None),
                without_current_matches=sum(item["without_match"] for item in eligible),
                contexts=dict(contexts), feature_stats=feature_stats)
        # Recording breakdown for admissions/births and broadband counterexamples.
        by_recording = defaultdict(lambda: Counter())
        for item in selected:
            context = item["row"]["window_context"]
            recording = context.get("recording_id")
            if recording is None:
                continue
            stage = "birth" if item["row"]["is_birth"] else (
                "admission" if item["row"]["is_admission"] else "other")
            by_recording[recording][stage + "_windows"] += 1
            if item["row"]["observations"]["actual"]["matches_stored"]:
                by_recording[recording][stage + "_actual_matches"] += 1
                by_recording[recording][stage + "_bed_matches"] += item["bed_match"]
        mode_result["by_recording"] = {key: dict(value) for key, value in by_recording.items()}
        # Contexts/stages for target-window recording_changed_audio only (summary table).
        changed = [item for item in selected if window_context(item["row"]) == "recording"
                   and item["row"]["waveform_sha256"]["bed"] != item["row"]["waveform_sha256"]["actual"]]
        mode_result["recording_changed_audio_birth"] = {
            "windows": sum(in_stage(item["row"], "birth") for item in changed),
            "actual_matches": sum(in_stage(item["row"], "birth") and
                                  item["row"]["observations"]["actual"]["matches_stored"] for item in changed),
            "bed_matches": sum(in_stage(item["row"], "birth") and item["bed_match"] for item in changed)}
        summary[mode] = mode_result
    return dict(schema="chuff.admission-evidence-report.v1",
        protocol=protocol(), modes=summary,
        input_hashes={
            "published-feature-dependence/probes.jsonl.gz": digest(probes_path.read_bytes()),
            "published-evaluation/observations.jsonl.gz": digest(rows_path.read_bytes()),
        })


def markdown(report):
    lines = ["# Mixture-only admission evidence diagnostic", "",
             report["protocol"]["scope"], "",
             "| Mode | Stage | Actual matches | Bed matches | Conditional bed % |",
             "|---|---:|---:|---:|---:|"]
    for mode, item in report["modes"].items():
        for stage in STAGES:
            entry = item["stages"][stage]
            rate = entry["conditional_bed_rate"]
            lines.append(f"| {mode} | {stage} | {entry['actual_matches']} | {entry['bed_matches']} | "
                         f"{'—' if rate is None else f'{100*rate:.2f}'} |")
    lines.extend(["", "Feature-level AUC/means and per-recording counterexamples are in report.json; no admission threshold is selected here.", ""])
    return "\n".join(lines)


def build(root, output):
    root = Path(root)
    report = derive(root)
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema="chuff.admission-evidence-archive.v1", source_sha256={},
                    input_sha256=dict(report["input_hashes"]), output_sha256={})
    repo = Path(__file__).resolve().parents[4]
    for name in SOURCE_FILES:
        content = (repo / name).read_bytes()
        dest = output / "source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        manifest["source_sha256"][name] = digest(content)
    dest = output / "input/protocol.json"
    dest.parent.mkdir(parents=True)
    dest.write_text(json.dumps(protocol(), indent=2), encoding="utf-8")
    manifest["input_sha256"]["input/protocol.json"] = digest(dest.read_bytes())
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "report.md").write_text(markdown(report), encoding="utf-8")
    manifest["output_sha256"] = {name: digest((output / name).read_bytes())
        for name in ("report.json", "report.md")}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def audit(folder, root):
    folder, root = Path(folder), Path(root)
    load = lambda name: json.loads((folder / name).read_text())
    manifest = load("manifest.json")
    assert manifest["schema"] == "chuff.admission-evidence-archive.v1"
    for name, expected in manifest["source_sha256"].items():
        assert digest((folder / "source" / name).read_bytes()) == expected, name
    for name, expected in manifest["input_sha256"].items():
        assert digest((folder / name).read_bytes()) == expected if name.startswith("input/") \
            else digest((root / name).read_bytes()) == expected, name
    for name, expected in manifest["output_sha256"].items():
        assert digest((folder / name).read_bytes()) == expected, name
    result = derive(root)
    assert result == load("report.json")
    assert markdown(result) == (folder / "report.md").read_text()
    print("observed feature evidence, input hashes and mixture-only diagnostic report verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "audit"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        build(args.root, args.output)
    else:
        audit(args.folder, args.root)


if __name__ == "__main__":
    main()
