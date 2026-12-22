"""Observed-data MCRA state, region and stored-feature drift diagnostic."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from chuff_mpu.published_attention import MCRAConfig, MCRAForegroundLearner
from chuff_mpu.sim.localization import DETECTED
from chuff_mpu.sim.published_protocol import actor
from chuff_mpu.sim.recorded_catalog import digest
from chuff_mpu.sim.recorded_experiment import evaluate
from chuff_mpu.sim.recorded_metrics import episode_metrics
from chuff_mpu.sim.recorded_scene import RecordedScene, load_audio
from chuff_mpu.sim.scene import SceneConfig


MODES = ("mcra128-f0-l3.5-b1.5", "mcra128-f1-l3.5-b1.5")
QUIET = "quiet160-f0-l3.5-b1.5"
TRACE_SEEDS = [2900, 2901]
TRACE_SUITES = ("recorded/0/positive", "recorded/-6/positive",
                "modulated/0/positive", "modulated/-6/positive",
                "recorded/0/control", "modulated/0/control")
SOURCE_FILES = (
    "python/src/chuff_mpu/published_attention.py",
    "python/src/chuff_mpu/band_attention.py",
    "python/src/chuff_mpu/sim/mcra_drift.py",
    "python/src/chuff_mpu/sim/published_protocol.py",
    "python/src/chuff_mpu/sim/recorded_scene.py",
    "python/src/chuff_mpu/sim/recorded_experiment.py",
    "python/src/chuff_mpu/sim/recorded_metrics.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def _vector_stats(values):
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        return None
    logs = 10 * np.log10(np.maximum(array, 1e-12))
    return dict(mean=float(logs.mean()), p10=float(np.quantile(logs, .1)),
                p90=float(np.quantile(logs, .9)), min=float(logs.min()), max=float(logs.max()))


class TracedMCRA(MCRAForegroundLearner):
    def __init__(self, settings=None):
        super().__init__(settings)
        self.state_trace = []
        self._last_noise = None
        self._last_presence = None
        self._last_smooth = None

    def observe(self, clip):
        result = super().observe(clip)
        state = self._mcra
        noise = getattr(state, "_noise", None)
        presence = getattr(state, "_presence", None)
        smooth = getattr(state, "_smooth", None)
        minimum = getattr(state, "_minimum", None)
        noise_stats = _vector_stats(noise)
        noise_change = (None if noise_stats is None or self._last_noise is None
                        else float(np.mean(np.abs(10 * np.log10(np.maximum(noise, 1e-12))
                                                   - self._last_noise))))
        presence_mean = None if presence is None else float(np.mean(presence))
        smooth_noise = None
        if smooth is not None and noise is not None:
            smooth_noise = _vector_stats(np.asarray(smooth) / np.maximum(noise, 1e-12))
        self.state_trace.append(dict(
            noise=noise_stats, noise_change_db=noise_change,
            presence_mean=presence_mean,
            presence_max=None if presence is None else float(np.max(presence)),
            minimum=_vector_stats(minimum),
            smooth_over_noise=smooth_noise,
            feature_norm=None if result.embedding is None else float(np.linalg.norm(result.embedding)),
            region_start_s=result.region_start_s, region_stop_s=result.region_stop_s,
            status=result.status, salience=result.salience))
        if noise is not None:
            self._last_noise = 10 * np.log10(np.maximum(noise, 1e-12))
        if presence is not None:
            self._last_presence = float(np.mean(presence))
        return result


def _paths(root):
    base = Path(root)
    return dict(
        original=base / "published-evaluation",
        provenance=base / "published-provenance",
        dependence=base / "published-feature-dependence",
    )


def _load(root):
    paths = _paths(root)
    plan = json.loads((paths["original"] / "input/protocol.json").read_text())
    old = json.loads((paths["dependence"] / "input/original-manifest.json").read_text())
    catalog = json.loads((paths["original"] / "input/catalog.json").read_text())
    with gzip.open(paths["original"] / "observations.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    admissions = json.loads((paths["provenance"] / "admissions.json").read_text())
    with gzip.open(paths["dependence"] / "probes.jsonl.gz", "rt", encoding="utf-8") as stream:
        probes = [json.loads(line) for line in stream]
    return paths, plan, old, catalog, rows, admissions, probes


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


def trace_selected(paths, plan, old, catalog, root_cache):
    audio = load_audio(catalog["clips"], Path(root_cache))
    gold = {}
    with gzip.open(paths["original"] / "observations.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["mode"] in MODES and row["seed"] in TRACE_SEEDS and row["suite"] in TRACE_SUITES:
                gold.setdefault((row["suite"], row["seed"], row["mode"]), {})[row["step"]] = row
    trace = []
    for suite in TRACE_SUITES:
        condition, snr, kind = suite.split("/")
        for seed in TRACE_SEEDS:
            settings = SceneConfig(duration_s=5, rounds=42, warmup=2, nuisance_probability=0,
                background_change=False, collect_stems=True, snr_reference="post_residual", snr_db=float(snr))
            scene = RecordedScene(seed, settings, environment_seed=200000 + seed, audio=audio,
                foregrounds=tuple(old["foregrounds"]), backgrounds=tuple(old["backgrounds"]),
                modulation=condition == "modulated", control=kind == "control")
            actors = {mode: TracedMCRA(MCRAConfig(**plan["candidates"][mode]["settings"])) for mode in MODES}
            rows, _ = evaluate(scene, actors)
            for row in rows:
                expected = gold[(suite, seed, row["mode"])][row["step"]]
                compare = {k: v for k, v in expected.items()
                           if k not in ("observe_ns", "seed", "suite")}
                actual = {k: row[k] for k in compare}
                if not _close(actual, compare):
                    raise ValueError(f"trace replay differs from original row {suite}/{seed}/{row['mode']}/{row['step']}")
            for row in rows:
                actor_trace = actors[row["mode"]].state_trace[row["step"]]
                extra = {k: v for k, v in actor_trace.items()
                         if k not in ("status", "salience", "region_start_s", "region_stop_s")}
                trace.append(dict(suite=suite, seed=seed, mode=row["mode"], step=row["step"],
                    chunk=row["chunk"], recording_id=row["recording_id"], occurrence=row["occurrence"],
                    episode_offset=row["episode_offset"], status=row["status"],
                    prototype_id=row["prototype_id"], memory_size=row["memory_size"],
                    region_start_s=row["region_start_s"], region_stop_s=row["region_stop_s"],
                    salience=row["salience"], **extra))
            print(f"traced {suite} seed={seed}", flush=True)
    return trace


def derive(root, trace):
    paths, plan, old, catalog, rows, admissions, probes = _load(root)
    by_mode = {}
    for mode in MODES + (QUIET,):
        selected = [row for row in rows if row["mode"] == mode]
        runs = defaultdict(list)
        for row in selected:
            runs[(row["suite"], row["seed"])].append(row)
        total = Counter()
        for run_rows in runs.values():
            metrics = episode_metrics(run_rows, details=False, exclusion=True)[mode]
            total.update(metrics["counts"])
        divide = lambda a, b: total[a] / total[b] if total[b] else None
        rates = dict(
            episode_detection=divide("detected_episodes", "episodes"),
            repeat_identity=divide("correct_repeat_episodes", "eligible_repeat_episodes"),
            source_dependent_repeat=divide("source_dependent_repeat_episodes", "eligible_repeat_episodes"),
            deletion_repeat_identity=divide("deletion_correct_repeat_episodes", "eligible_repeat_episodes"),
            deletion_attention=divide("deletion_attention_episodes", "episodes"),
            wrong_repeat_identity=divide("wrong_repeat_episodes", "eligible_repeat_episodes"),
            strict_episode_exclusion=divide("strict_episode_exclusion_hits", "eligible_repeat_episodes"),
            background_attention=divide("background_attention", "background_windows"),
            first_episode_novel_attention=divide("first_episode_novel_attention", "distinct_recordings"))
        # Occurrence breakdown and region statistics.
        occurrence = defaultdict(lambda: Counter())
        episodes = defaultdict(lambda: dict(detected=False))
        for row in selected:
            if row["episode_id"] is None:
                continue
            key = row["occurrence"]
            occurrence[key]["windows"] += 1
            occurrence[key]["detected_windows"] += row["status"] in DETECTED
            item = episodes[row["suite"], row["seed"], row["episode_id"]]
            item["occurrence"] = row["occurrence"]
            item["detected"] |= row["status"] in DETECTED
        for item in episodes.values():
            occurrence[item["occurrence"]]["episodes"] += 1
            occurrence[item["occurrence"]]["episodes_detected"] += item["detected"]
        region_durations = [row["region_stop_s"] - row["region_start_s"] for row in selected
                            if row["status"] in DETECTED and row["region_start_s"] is not None
                            and row["region_stop_s"] is not None]
        by_mode[mode] = dict(
            episode_metrics=dict(total), rates=rates,
            by_occurrence={str(k): dict(v) for k, v in sorted(occurrence.items())},
            region_duration_s=dict(mean=float(np.mean(region_durations)) if region_durations else None,
                                   median=float(np.median(region_durations)) if region_durations else None,
                                   count=len(region_durations)))
    # Provenance admissions and feature drift for MCRA modes.
    provenance = {}
    for mode in MODES:
        admitted = [row for row in admissions if row["mode"] == mode]
        provenance[mode] = dict(
            admissions=len(admitted),
            transitions=dict(Counter(row["transition"] for row in admitted)),
            birth_contexts=dict(Counter(
                "recording" if row["birth_context"]["recording_id"] is not None else
                ("gap_tail" if row["birth_context"]["previous_source_tail_s"] > 0 else "gap_no_tail")
                for row in admitted)),
            admission_contexts=dict(Counter(
                "recording" if row["admission_context"]["recording_id"] is not None else
                ("gap_tail" if row["admission_context"]["previous_source_tail_s"] > 0 else "gap_no_tail")
                for row in admitted)),
            identity_feature_changed_birth_to_stored=sum(
                row["birth_feature_sha256"] != row["stored_feature_sha256"] for row in admitted),
            admission_feature_differs_from_stored=sum(
                row["admission_observed_feature_sha256"] != row["stored_feature_sha256"] for row in admitted))
    probes_by_mode = {}
    for mode in MODES:
        selected = [row for row in probes if row["mode"] == mode]
        stages = {}
        for stage, predicate in (
            ("birth", lambda r: r["is_birth"]),
            ("confirmation", lambda r: r["is_confirmation"]),
            ("admission", lambda r: r["is_admission"]),
            ("later", lambda r: not r["is_birth"] and not r["is_admission"]),
        ):
            items = [row for row in selected if predicate(row)]
            distances = [row["observations"]["actual"]["distance_to_stored"] for row in items
                         if row["observations"]["actual"]["distance_to_stored"] is not None]
            stages[stage] = dict(
                windows=len(items),
                actual_matches=sum(row["observations"]["actual"]["matches_stored"] for row in items),
                exact_actual_feature=sum(row["observations"]["actual"]["exact_actual_feature"] for row in items),
                distance_to_stored=dict(mean=float(np.mean(distances)) if distances else None,
                                        median=float(np.median(distances)) if distances else None,
                                        max=float(np.max(distances)) if distances else None),
                region_changed_after_removal=sum(
                    row["observations"]["without_current"]["region_start_s"] !=
                    row["observations"]["actual"]["region_start_s"] or
                    row["observations"]["without_current"]["region_stop_s"] !=
                    row["observations"]["actual"]["region_stop_s"]
                    for row in items if row["observations"]["without_current"]["region_start_s"] is not None and
                    row["observations"]["actual"]["region_start_s"] is not None))
        contexts = Counter(
            "recording" if row["window_context"]["recording_id"] is not None else
            ("gap_tail" if row["window_context"]["previous_source_tail_s"] > 0 else "gap_no_tail")
            for row in selected)
        probes_by_mode[mode] = dict(stages=stages, contexts=dict(contexts),
            occurrences=dict(Counter(str(row["window_context"]["occurrence"])
                                     for row in selected if row["window_context"]["occurrence"] is not None)))
    # Internal state trace summaries by mode/occurrence and controls.
    trace_summaries = {}
    for mode in MODES:
        selected = [row for row in trace if row["mode"] == mode]
        trace_summaries[mode] = {}
        for group, items in (
            ("all", selected),
            ("episode_occurrence_1", [r for r in selected if r["occurrence"] == 1]),
            ("episode_occurrence_2_plus", [r for r in selected if r["occurrence"] is not None and r["occurrence"] >= 2]),
            ("background", [r for r in selected if r["recording_id"] is None]),
            ("control", [r for r in selected if r["suite"].endswith("/control")]),
        ):
            def mean_of(getter):
                values = [getter(r) for r in items if getter(r) is not None]
                return float(np.mean(values)) if values else None
            trace_summaries[mode][group] = dict(
                windows=len(items),
                detected=sum(r["status"] in DETECTED for r in items),
                noise_mean_db=mean_of(lambda r: r["noise"]["mean"] if r["noise"] else None),
                noise_change_db=mean_of(lambda r: r["noise_change_db"]),
                presence_mean=mean_of(lambda r: r["presence_mean"]),
                smooth_over_noise_mean_db=mean_of(
                    lambda r: r["smooth_over_noise"]["mean"] if r["smooth_over_noise"] else None),
                feature_norm_mean=mean_of(lambda r: r["feature_norm"]),
                region_duration_s=mean_of(lambda r: (r["region_stop_s"] - r["region_start_s"])
                                          if r["region_start_s"] is not None else None))
    return dict(schema="chuff.mcra-drift-report.v1",
        scope="Observed-data diagnostic; no revised method or new evaluation claim",
        input_hashes={
            "published-evaluation/observations.jsonl.gz": digest((paths["original"] / "observations.jsonl.gz").read_bytes()),
            "published-provenance/admissions.json": digest((paths["provenance"] / "admissions.json").read_bytes()),
            "published-feature-dependence/probes.jsonl.gz": digest((paths["dependence"] / "probes.jsonl.gz").read_bytes()),
            "published-evaluation/input/protocol.json": digest((paths["original"] / "input/protocol.json").read_bytes()),
        },
        modes=by_mode, provenance=provenance, feature_drift=probes_by_mode,
        state_trace=trace_summaries, trace_seeds=TRACE_SEEDS, trace_suites=list(TRACE_SUITES),
        trace_rows=len(trace))


def build(root, output, cache):
    root = Path(root)
    paths, plan, old, catalog, rows, admissions, probes = _load(root)
    trace = trace_selected(paths, plan, old, catalog, cache)
    result = derive(root, trace)
    output.mkdir(parents=True, exist_ok=False)
    package = Path(__file__).resolve().parents[1]
    repo = package.parents[2]
    manifest = dict(schema="chuff.mcra-drift-archive.v1", source_sha256={},
                    input_sha256=result["input_hashes"], output_sha256={})
    for name in SOURCE_FILES:
        content = (repo / name).read_bytes()
        destination = output / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        manifest["source_sha256"][name] = digest(content)
    destination = output / "input/protocol.json"
    destination.parent.mkdir(parents=True)
    destination.write_bytes((paths["original"] / "input/protocol.json").read_bytes())
    destination = output / "input/diagnostic-plan.json"
    destination.write_text(json.dumps(dict(trace_seeds=TRACE_SEEDS, trace_suites=list(TRACE_SUITES),
        modes=list(MODES), scope=result["scope"]), indent=2), encoding="utf-8")
    with gzip.open(output / "state-trace.jsonl.gz", "wt", encoding="utf-8") as stream:
        for row in trace:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    manifest["input_sha256"]["input/protocol.json"] = digest((output / "input/protocol.json").read_bytes())
    manifest["input_sha256"]["input/diagnostic-plan.json"] = digest((output / "input/diagnostic-plan.json").read_bytes())
    manifest["output_sha256"] = {name: digest((output / name).read_bytes())
        for name in ("state-trace.jsonl.gz", "report.json")}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def audit(folder, root):
    folder = Path(folder)
    root = Path(root)
    load = lambda name: json.loads((folder / name).read_text())
    manifest = load("manifest.json")
    assert manifest["schema"] == "chuff.mcra-drift-archive.v1"
    for name, expected in manifest["source_sha256"].items():
        assert digest((folder / "source" / name).read_bytes()) == expected, name
    for name, expected in manifest["input_sha256"].items():
        assert digest((folder / name).read_bytes()) == expected if name.startswith("input/") else \
            digest((root / name).read_bytes()) == expected, name
    for name, expected in manifest["output_sha256"].items():
        assert digest((folder / name).read_bytes()) == expected, name
    with gzip.open(folder / "state-trace.jsonl.gz", "rt", encoding="utf-8") as stream:
        trace = [json.loads(line) for line in stream]
    assert derive(root, trace) == load("report.json")
    print(f"{len(trace)} traced windows; original inputs, state trace, hashes and derived observed-data report verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "audit"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("../data/cache"))
    args = parser.parse_args()
    if args.action == "build":
        build(args.root, args.output, args.cache)
    else:
        audit(args.folder, args.root)


if __name__ == "__main__":
    main()
