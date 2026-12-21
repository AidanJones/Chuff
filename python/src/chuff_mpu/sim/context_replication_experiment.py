"""Frozen context-inference replication on reserved seeds and unseen rule families.

The development pilot source and archive remain untouched. This runner uses
the same frozen settings from `papers/data/context-token-protocol.json` and
evaluates reserved seeds 3400-3429 on the six observed cases plus three new
rule families, with matched-history return-retention probes, false-switch
and calibration metrics, matched-memory/training-budget controls, an IID
seen-symbol null predictor, and pre-specified parameter/confidence sensitivity
reports. Token predictors see only `observe(token)`; scenarios, phase labels,
truth and corruption flags stay in the evaluator.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform

import numpy as np

from chuff_mpu.context_prediction import ALPHABET, MODES as LEGACY_MODES
from chuff_mpu.context_replication import (MODES, RESOURCE_COUNTS, build_training, make_predictor,
                                           noisy_tokens)

OBSERVED_CASES = ("unchanged", "known_context", "new_symbol", "unsupported_rule", "stochastic", "one_off")
UNSEEN_FAMILIES = {
    "unseen_period4": [0, 1, 2, 1],
    "unseen_balanced_order2": [0, 0, 1, 0, 2, 1, 1, 2, 2],
    "unseen_order3": [0, 1, 1, 1],
}
CASES = OBSERVED_CASES + tuple(UNSEEN_FAMILIES)
SOURCE_FILES = (
    "python/src/chuff_mpu/context_prediction.py",
    "python/src/chuff_mpu/context_replication.py",
    "python/src/chuff_mpu/sim/context_experiment.py",
    "python/src/chuff_mpu/sim/context_replication_experiment.py",
    "python/src/chuff_mpu/sim/audit_context_replication.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def protocol():
    return dict(
        schema="chuff.context-token-replication-protocol.v1",
        phase="reserved-seed replication",
        scope=("Token prediction only; reserved seeds of observed rule families and three new rule families; "
               "no audio perception, memory admission, semantic relevance or causal-discovery claim"),
        observed_families=list(OBSERVED_CASES),
        unseen_families={name: list(pattern) for name, pattern in UNSEEN_FAMILIES.items()},
        patterns=dict(A=[0, 1, 2], B=[0, 2, 1], new_symbol=[0, 1, 3],
                      unsupported_rule=[0, 1, 2, 0, 2, 1]),
        noise_probabilities=[0.0, 0.02],
        phase_length=96,
        score_start=2,
        training_seeds=[3100, 3101],
        training_length=6000,
        training_noise=0.02,
        reserved_seeds=list(range(3400, 3430)),
        namespace=811,
        alphabet=ALPHABET,
        settings=dict(context_window=8, context_confidence=0.9, update_rate=0.15,
                      probability_floor=0.001, bank2_prior=[0.5, 0.5], bank3_prior=[0.49, 0.49, 0.02]),
        context_confirmation_windows=3,
        recovery=dict(window=12, consecutive_windows=2, excess_nll=0.1),
        bootstrap=dict(seed=1803, draws=10000),
        modes=list(MODES),
        predictor_resources={mode: dict(RESOURCE_COUNTS[mode]) for mode in MODES},
        context_window_loglikelihood_cells=dict(bank2=16, bank3=24),
        contrast_pairs=[
            ["online_order2", "online_order1"], ["bank3", "online_order1"],
            ["bank3", "online_order2"], ["bank3", "bank2"], ["bank3", "mixed_order1"],
            ["bank3", "mixed_order2"], ["bank3", "frozen_order2"], ["bank3", "iid_seen"],
        ],
        sensitivity=dict(
            context_window=[4, 16],
            update_rate=[0.05, 0.30],
            confidence_thresholds=[0.6, 0.7, 0.8, 0.9, 0.95, 0.99],
            note=("Pre-specified diagnostic on reserved seeds; primary settings context_window=8, "
                  "update_rate=0.15, confidence=0.9. No parameter selection or re-tuning."),
        ),
        false_switch_definition=(
            "For bank modes, a scored observation is a false switch when the confident context label is "
            "a known component A or B and differs from the phase's expected rule; phases with no bank "
            "component expected count any confident A/B as a false switch; uncertain and unexplained "
            "are reported separately."),
        matched_history_probe=(
            "At the first return-phase step, each predictor is compared with a deep-copied end-of-initial-"
            "phase state whose token history is replaced by the actual current history; both then observe "
            "the return-phase stream in lockstep. Delta=actual phase-2 NLL - matched-history clone phase-2 NLL."),
        stochastic_optimal_nll=float(math.log(3)),
        limitations=[
            "Reserved seeds are new seeds of observed rule families; the three unseen rule families are "
            "designed in the protocol, not estimated from data, and are not evidence of open-ended discovery",
            "Clean deterministic trajectories repeat across seeds; degenerate bootstrap intervals are repeated "
            "deterministic demonstrations, not generalisation estimates",
            "The reserved symbol slot is preallocated; unexplained is a model-relative rejection state",
            "Probability-cell counts and training observations are explicit representation contrasts, not total RAM",
            "Sensitivity grids are diagnostics over reserved seeds, not selection used to change primary settings",
            "No waveform recognition, acoustic noise, memory admission or semantic importance is tested",
        ],
    )


def _case_order(plan):
    return list(plan["observed_families"]) + list(plan["unseen_families"])


def scenario(seed, case, noise, plan):
    length = plan["phase_length"]
    latent = np.resize(np.array(plan["patterns"]["A"]), 3 * length)
    if case == "unchanged":
        pass
    elif case == "known_context":
        latent[length:2 * length] = np.resize(np.array(plan["patterns"]["B"]), length)
    elif case in ("new_symbol", "unsupported_rule"):
        latent[length:2 * length] = np.resize(np.array(plan["patterns"][case]), length)
    elif case == "stochastic":
        rng = np.random.default_rng(np.random.SeedSequence([seed, plan["namespace"], 0]))
        latent[length:2 * length] = rng.integers(0, 3, length)
    elif case == "one_off":
        latent[length + length // 2] = 3
    elif case in plan["unseen_families"]:
        latent[length:2 * length] = np.resize(np.array(plan["unseen_families"][case]), length)
    else:
        raise ValueError(f"unknown scenario case: {case}")
    observed, corrupted = noisy_tokens(latent, seed, noise, plan["namespace"])
    return latent, observed, corrupted


def expected_target(case, phase, plan):
    if phase in (0, 2):
        return "A"
    if case in ("unchanged", "one_off"):
        return "A"
    if case == "known_context":
        return "B"
    return None


def context_delay(labels, target, run):
    consecutive = 0
    for index, label in enumerate(labels):
        consecutive = consecutive + 1 if label == target else 0
        if consecutive == run:
            return index + 1
    return None


def recovery_delay(losses, reference, plan):
    window = plan["recovery"]["window"]
    consecutive = plan["recovery"]["consecutive_windows"]
    span = window * consecutive
    threshold = reference + plan["recovery"]["excess_nll"]
    for stop in range(span, len(losses) + 1):
        if all(np.mean(losses[stop - span + i * window:stop - span + (i + 1) * window]) <= threshold
               for i in range(consecutive)):
            return stop
    return None


def run_stream(seed, case, noise, plan, training, modes=None):
    modes = list(plan["modes"] if modes is None else modes)
    latent, observed, corrupted = scenario(seed, case, noise, plan)
    actors = {mode: make_predictor(mode, training, plan["settings"]) for mode in modes}
    snapshots = None
    clones = None
    length = plan["phase_length"]
    for step, token in enumerate(observed):
        phase = step // length
        if step == 2 * length:
            clones = {}
            for mode in modes:
                clone = deepcopy(snapshots[mode])
                clone.history = list(actors[mode].history)
                clones[mode] = clone
        predictions, probes = {}, {}
        for mode, actor in actors.items():
            if clones is not None:
                probe = clones[mode].observe(int(token))
                probes[mode] = dict(nll=probe["nll"], entropy=probe["entropy"])
            result = actor.observe(int(token))
            probabilities = np.asarray(result["probabilities"], dtype=float)
            onehot = np.zeros(len(probabilities))
            onehot[int(token)] = 1.0
            predictions[mode] = dict(result, brier=float(np.sum((probabilities - onehot) ** 2)))
        if step == length - 1:
            snapshots = {mode: deepcopy(actor) for mode, actor in actors.items()}
        yield dict(seed=seed, case=case, noise=noise, step=step, phase=phase,
                   latent_token=int(latent[step]), token=int(token),
                   corruption_draw=bool(corrupted[step]),
                   observation_changed=bool(token != latent[step]),
                   predictions=predictions, probes=probes)


def _mean(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def summarize(rows, plan):
    result = {}
    case, noise, seed = rows[0]["case"], rows[0]["noise"], rows[0]["seed"]
    for mode in plan["modes"]:
        phases = []
        for phase in range(3):
            selected = [r["predictions"][mode] for r in rows
                        if r["phase"] == phase and r["step"] >= plan["score_start"]]
            nll = _mean(r["nll"] for r in selected)
            entropy = _mean(r["entropy"] for r in selected)
            phases.append(dict(
                nll=nll, entropy=entropy,
                brier=_mean(r["brier"] for r in selected),
                nll_minus_entropy=_mean(r["nll"] - r["entropy"] for r in selected),
                contexts=dict(Counter(r["context"] or "not_applicable" for r in selected)),
                windows=len(selected)))
        change = case not in ("unchanged", "one_off")
        delays, confirmations = {}, {}
        for phase in (1, 2):
            losses = [r["predictions"][mode]["nll"] for r in rows if r["phase"] == phase]
            delays[str(phase)] = recovery_delay(losses, phases[0]["nll"], plan) if change else None
            target = ("B" if phase == 1 and case == "known_context"
                      else "A" if phase == 2 and change else None)
            labels = [r["predictions"][mode]["context"] for r in rows if r["phase"] == phase]
            applicable = mode.startswith("bank") and target is not None
            confirmations[str(phase)] = dict(
                target=target if applicable else None,
                observations=(context_delay(labels, target, plan["context_confirmation_windows"])
                              if applicable else None))
        false_switch = None
        if mode.startswith("bank"):
            false_switch = {}
            for phase in range(3):
                selected = [r for r in rows if r["phase"] == phase and r["step"] >= plan["score_start"]]
                expected = expected_target(case, phase, plan)
                flags = [r["predictions"][mode]["context"] in ("A", "B")
                         and r["predictions"][mode]["context"] != expected for r in selected]
                count = sum(flags)
                false_switch[str(phase)] = dict(
                    scored=len(selected), count=count,
                    rate=(count / len(selected) if selected else None), any=count > 0,
                    expected=expected)
        recovery_optimal = None
        middle_minus_optimal = None
        if case == "stochastic":
            middle_minus_optimal = phases[1]["nll"] - math.log(3)
            losses = [r["predictions"][mode]["nll"] for r in rows if r["phase"] == 1]
            recovery_optimal = recovery_delay(losses, math.log(3), plan)
        probe_values = [r["probes"][mode]["nll"] for r in rows
                        if r["phase"] == 2 and mode in r["probes"]]
        matched_nll = _mean(probe_values)
        result[mode] = dict(
            phases=phases,
            recovery_observations=delays,
            recovery_optimal_observations=recovery_optimal,
            middle_minus_optimal=middle_minus_optimal,
            known_context_confirmation=confirmations,
            false_switch=false_switch,
            matched_history_phase2_nll=matched_nll,
            matched_history_return_delta=((phases[2]["nll"] - matched_nll)
                                           if matched_nll is not None else None),
            first_seen_steps=[r["step"] for r in rows if r["predictions"][mode]["first_seen"]],
            return_minus_initial_nll=phases[2]["nll"] - phases[0]["nll"],
        )
    return dict(seed=seed, case=case, noise=noise, modes=result)


def _estimate(values, draws):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None
    return dict(mean=float(values.mean()),
                bootstrap_95=np.quantile(values[draws].mean(axis=1), [0.025, 0.975]).tolist())


def aggregate(summaries, plan):
    seeds = list(plan["reserved_seeds"])
    cases = _case_order(plan)
    indexed = {(r["case"], r["noise"], r["seed"]): r for r in summaries}
    expected = {(case, noise, seed) for case in cases for noise in plan["noise_probabilities"] for seed in seeds}
    if len(indexed) != len(summaries) or set(indexed) != expected:
        raise ValueError("incomplete or duplicate replication matrix")
    draws = np.random.default_rng(plan["bootstrap"]["seed"]).integers(
        0, len(seeds), (plan["bootstrap"]["draws"], len(seeds)))
    reports = []
    for noise in plan["noise_probabilities"]:
        for case in cases:
            streams = [indexed[case, noise, seed] for seed in seeds]
            modes = {}
            for mode in plan["modes"]:
                items = [r["modes"][mode] for r in streams]
                phases = []
                for phase in range(3):
                    phase_items = [r["phases"][phase] for r in items]
                    def mean_of(key):
                        return _estimate([r[key] for r in phase_items], draws)
                    phases.append(dict(
                        nll=mean_of("nll"), entropy=mean_of("entropy"), brier=mean_of("brier"),
                        nll_minus_entropy=mean_of("nll_minus_entropy"),
                        unexplained_fraction=_estimate([r["contexts"].get("unexplained", 0) / r["windows"]
                                                        for r in phase_items], draws),
                        uncertain_fraction=_estimate([r["contexts"].get("uncertain", 0) / r["windows"]
                                                      for r in phase_items], draws)))
                recovery = {}
                for phase in ("1", "2"):
                    values = [r["recovery_observations"][phase] for r in items]
                    defined = [v for v in values if v is not None]
                    recovery[phase] = dict(
                        per_seed=values, resolved=len(defined), total=len(values),
                        median_resolved=float(np.median(defined)) if defined else None,
                        applicable=case not in ("unchanged", "one_off"))
                confirmations = {}
                for phase in ("1", "2"):
                    values = [r["known_context_confirmation"][phase]["observations"] for r in items]
                    defined = [v for v in values if v is not None]
                    confirmations[phase] = dict(
                        per_seed=values, resolved=len(defined), total=len(values),
                        median_resolved=float(np.median(defined)) if defined else None,
                        target=items[0]["known_context_confirmation"][phase]["target"])
                false_switch = None
                if mode.startswith("bank"):
                    false_switch = {}
                    for phase in range(3):
                        false_switch[str(phase)] = dict(
                            rate=_estimate([r["false_switch"][str(phase)]["rate"] for r in items], draws),
                            stream_any_fraction=_estimate([1.0 if r["false_switch"][str(phase)]["any"] else 0.0
                                                           for r in items], draws),
                            expected=expected_target(case, phase, plan))
                optimal = None
                if case == "stochastic":
                    values = [r["recovery_optimal_observations"] for r in items]
                    defined = [v for v in values if v is not None]
                    optimal = dict(per_seed=values, resolved=len(defined), total=len(values),
                                   median_resolved=float(np.median(defined)) if defined else None,
                                   reference_nll=math.log(3))
                modes[mode] = dict(
                    phases=phases, recovery=recovery, known_context_confirmation=confirmations,
                    false_switch=false_switch, recovery_optimal=optimal,
                    return_minus_initial_nll=_estimate([r["return_minus_initial_nll"] for r in items], draws),
                    matched_history_phase2_nll=_estimate([r["matched_history_phase2_nll"] for r in items], draws),
                    matched_history_return_delta=_estimate([r["matched_history_return_delta"] for r in items], draws),
                    middle_minus_optimal=(_estimate([r["middle_minus_optimal"] for r in items], draws)
                                          if case == "stochastic" else None))
            difference = [r["modes"]["online_order2"]["phases"][1]["nll"]
                          - r["modes"]["online_order1"]["phases"][1]["nll"] for r in streams]
            reports.append(dict(
                case=case, family=("observed" if case in plan["observed_families"] else "unseen"),
                noise=noise, modes=modes,
                order2_minus_order1_middle_nll=_estimate(difference, draws)))
    paired = []
    for noise in plan["noise_probabilities"]:
        for case in cases:
            streams = [indexed[case, noise, seed] for seed in seeds]
            for left, right in plan["contrast_pairs"]:
                for metric, key in (("middle_nll", lambda r, m: r["modes"][m]["phases"][1]["nll"]),
                                    ("return_nll", lambda r, m: r["modes"][m]["phases"][2]["nll"])):
                    differences = [key(r, left) - key(r, right) for r in streams]
                    paired.append(dict(case=case, family=("observed" if case in plan["observed_families"]
                                                         else "unseen"),
                                       noise=noise, left=left, right=right, metric=metric,
                                       estimate=_estimate(differences, draws)))
    return dict(
        schema="chuff.context-token-replication-report.v1",
        phase=plan["phase"],
        observed_families=list(plan["observed_families"]),
        unseen_families=list(plan["unseen_families"]),
        predictor_resources=plan["predictor_resources"],
        context_window_loglikelihood_cells=plan["context_window_loglikelihood_cells"],
        conditions=reports, paired_differences=paired,
        uncertainty=("Paired seed bootstrap over 30 reserved seeds, conditional on fixed token rules and "
                     "designed families; clean deterministic trajectories have degenerate intervals"),
        recovery=("Two consecutive 12-observation windows within initial mean NLL + 0.1; stochastic case "
                  "also reports recovery relative to optimal log(3) and NLL minus log(3)"),
        false_switch=plan["false_switch_definition"],
        matched_history_probe=plan["matched_history_probe"],
    )


def markdown(report):
    modes = list(report["predictor_resources"])
    lines = ["# Frozen context-inference replication", "",
             "Reserved seeds 3400-3429 and pre-specified unseen rule families; token prediction only.",
             ""]
    for family in ("observed", "unseen"):
        lines += [f"## {family.capitalize()} families — middle-phase mean NLL", "",
                  "| Case | Corruption | " + " | ".join(modes) + " |",
                  "|---|---:|" + "---:|" * len(modes)]
        for row in report["conditions"]:
            if row["family"] != family:
                continue
            scores = [f"{row['modes'][mode]['phases'][1]['nll']['mean']:.3f}" for mode in modes]
            lines.append(f"| {row['case']} | {row['noise']:.2f} | " + " | ".join(scores) + " |")
        lines.append("")
    lines += ["## Notes", "", report["uncertainty"], "", report["recovery"], "",
              report["false_switch"], "", report["matched_history_probe"], ""]
    return "\n".join(lines)


def _threshold_label(posterior, threshold, bank_mode):
    weights = np.asarray(posterior, dtype=float)
    index = int(weights.argmax())
    labels = ("A", "B") if bank_mode == "bank2" else ("A", "B", "unexplained")
    return labels[index] if weights[index] >= threshold else "uncertain"


def threshold_sensitivity(rows, plan):
    """Post-hoc common-threshold sensitivity derived only from saved posteriors."""
    thresholds = plan["sensitivity"]["confidence_thresholds"]
    bank_modes = ("bank2", "bank3")
    stream_counts = defaultdict(Counter)
    stream_windows = Counter()
    known_labels = defaultdict(list)
    for row in rows:
        seed, case, noise, phase = row["seed"], row["case"], row["noise"], row["phase"]
        if row["step"] < plan["score_start"]:
            continue
        for bank in bank_modes:
            prediction = row["predictions"].get(bank)
            if not prediction or prediction.get("posterior") is None:
                continue
            for threshold in thresholds:
                label = _threshold_label(prediction["posterior"], threshold, bank)
                if phase == 1:
                    key = (seed, case, noise, threshold, bank)
                    stream_counts[key][label] += 1
                    stream_windows[key] += 1
                if case == "known_context" and phase in (1, 2):
                    known_labels[(seed, noise, threshold, bank, str(phase))].append(label)
    results = []
    seeds = list(plan["reserved_seeds"])
    for threshold in thresholds:
        for case in _case_order(plan):
            family = "observed" if case in plan["observed_families"] else "unseen"
            for noise in plan["noise_probabilities"]:
                for bank in bank_modes:
                    labels = ("A", "B", "uncertain") if bank == "bank2" else ("A", "B", "unexplained", "uncertain")
                    fractions = {label: [] for label in labels}
                    false_switch_rates = []
                    expected = expected_target(case, 1, plan)
                    for seed in seeds:
                        counts = stream_counts[(seed, case, noise, threshold, bank)]
                        windows = stream_windows[(seed, case, noise, threshold, bank)]
                        for label in labels:
                            fractions[label].append(counts.get(label, 0) / windows if windows else 0.0)
                        wrong = sum(counts.get(label, 0) for label in ("A", "B") if label != expected)
                        false_switch_rates.append(wrong / windows if windows else 0.0)
                    confirmation = None
                    if case == "known_context":
                        confirmation = {}
                        for phase in ("1", "2"):
                            target = "B" if phase == "1" else "A"
                            values = []
                            for seed in seeds:
                                sequence = known_labels.get((seed, noise, threshold, bank, phase), [])
                                values.append(context_delay(
                                    sequence, target, plan["context_confirmation_windows"]))
                            defined = [v for v in values if v is not None]
                            confirmation[phase] = dict(
                                resolved=len(defined), total=len(values),
                                median_resolved=float(np.median(defined)) if defined else None)
                    results.append(dict(
                        threshold=threshold, bank=bank, case=case, family=family, noise=noise,
                        middle_context_fractions={label: _mean(values) for label, values in fractions.items()},
                        middle_false_switch_rate=_mean(false_switch_rates),
                        known_context_confirmation=confirmation))
    return dict(schema="chuff.context-token-threshold-sensitivity.v1", results=results)


def parameter_sensitivity(plan, training):
    """Pre-specified context-window and update-rate sensitivity grid."""
    entries = []
    grid = []
    for window in plan["sensitivity"]["context_window"]:
        for bank in ("bank2", "bank3"):
            grid.append(dict(parameter="context_window", value=window, mode=bank,
                             settings=dict(plan["settings"], context_window=window)))
    for rate in plan["sensitivity"]["update_rate"]:
        for mode in ("online_order1", "online_order2"):
            grid.append(dict(parameter="update_rate", value=rate, mode=mode,
                             settings=dict(plan["settings"], update_rate=rate)))
    seeds = list(plan["reserved_seeds"])
    draws = np.random.default_rng(plan["bootstrap"]["seed"]).integers(
        0, len(seeds), (plan["bootstrap"]["draws"], len(seeds)))
    for config in grid:
        for noise in plan["noise_probabilities"]:
            for case in _case_order(plan):
                per_seed = []
                for seed in seeds:
                    settings = config["settings"]
                    latent, observed, _ = scenario(seed, case, noise, plan)
                    predictor = make_predictor(config["mode"], training, settings)
                    nlls, contexts = [], []
                    for step, token in enumerate(observed):
                        prediction = predictor.observe(int(token))
                        if step // plan["phase_length"] == 1 and step >= plan["score_start"]:
                            nlls.append(prediction["nll"])
                            contexts.append(prediction["context"])
                    per_seed.append(dict(
                        nll=_mean(nlls),
                        unexplained=(sum(c == "unexplained" for c in contexts) / len(contexts)
                                     if config["mode"].startswith("bank") else None),
                        uncertain=(sum(c == "uncertain" for c in contexts) / len(contexts)
                                   if config["mode"].startswith("bank") else None)))
                nll_est = _estimate([r["nll"] for r in per_seed], draws)
                unexplained = (_estimate([r["unexplained"] for r in per_seed], draws)
                               if per_seed[0]["unexplained"] is not None else None)
                uncertain = (_estimate([r["uncertain"] for r in per_seed], draws)
                             if per_seed[0]["uncertain"] is not None else None)
                entries.append(dict(
                    parameter=config["parameter"], value=config["value"], mode=config["mode"],
                    case=case, family=("observed" if case in plan["observed_families"] else "unseen"),
                    noise=noise, middle_nll=nll_est, unexplained_fraction=unexplained,
                    uncertain_fraction=uncertain))
    return dict(schema="chuff.context-token-parameter-sensitivity.v1", entries=entries)


def build(plan_path, output):
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan != protocol():
        raise ValueError("protocol differs from this replication runner; version changes explicitly")
    training = build_training(plan)
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[4]
    manifest = dict(
        schema="chuff.context-token-replication-archive.v1", phase=plan["phase"],
        source_sha256={}, input_sha256={}, output_sha256={},
        dependencies=dict(python=platform.python_version(), numpy=np.__version__),
        streams=0, observations=0, predictions=0, modes=list(plan["modes"]),
        predictor_resources=plan["predictor_resources"],
        context_window_loglikelihood_cells=plan["context_window_loglikelihood_cells"],
    )
    for name in SOURCE_FILES:
        content = (root / name).read_bytes()
        destination = output / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        manifest["source_sha256"][name] = digest(content)
    destination = output / "input/protocol.json"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(plan_path.read_bytes())
    manifest["input_sha256"]["input/protocol.json"] = digest(destination.read_bytes())
    summaries = []
    with gzip.open(output / "observations.jsonl.gz", "wt", encoding="utf-8") as stream:
        for noise in plan["noise_probabilities"]:
            for case in _case_order(plan):
                for seed in plan["reserved_seeds"]:
                    rows = list(run_stream(seed, case, noise, plan, training))
                    for row in rows:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                    summaries.append(summarize(rows, plan))
                    manifest["streams"] += 1
                    manifest["observations"] += len(rows)
                    manifest["predictions"] += len(rows) * len(plan["modes"])
                print(f"{case} corruption={noise}: {len(plan['reserved_seeds'])} reserved streams", flush=True)
    report = aggregate(summaries, plan)
    for name, value in (("summary.json", summaries), ("report.json", report)):
        (output / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    (output / "report.md").write_text(markdown(report), encoding="utf-8")
    with gzip.open(output / "observations.jsonl.gz", "rt", encoding="utf-8") as handle:
        threshold = threshold_sensitivity((json.loads(line) for line in handle), plan)
    (output / "threshold_sensitivity.json").write_text(json.dumps(threshold, indent=2, allow_nan=False),
                                                       encoding="utf-8")
    sensitivity = parameter_sensitivity(plan, training)
    (output / "sensitivity.json").write_text(json.dumps(sensitivity, indent=2, allow_nan=False),
                                             encoding="utf-8")
    for name in ("observations.jsonl.gz", "summary.json", "report.json", "report.md",
                 "threshold_sensitivity.json", "sensitivity.json"):
        manifest["output_sha256"][name] = digest((output / name).read_bytes())
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.protocol, args.output)


if __name__ == "__main__":
    main()
