"""Selective temporal model expansion on token sequences with complexity penalties."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from chuff_mpu.context_expansion import MODES, make_predictor
from chuff_mpu.context_prediction import ALPHABET
from chuff_mpu.context_replication import build_training
from chuff_mpu.sim.context_replication_experiment import context_delay, recovery_delay


CASES = (
    "unchanged",
    "known_context",
    "rapid_known_switch",
    "unsupported_rule",
    "stochastic",
    "new_symbol",
    "one_off",
    "unseen_period4",
    "unseen_balanced_order2",
    "unseen_order3",
    "unseen_period5",
)
OBSERVED_CASES = CASES[:7]
UNSEEN_FAMILIES = {
    "unseen_period4": [0, 1, 2, 1],
    "unseen_balanced_order2": [0, 0, 1, 0, 2, 1, 1, 2, 2],
    "unseen_order3": [0, 1, 1, 1],
    "unseen_period5": [0, 1, 2, 0, 2],
}
SOURCE_FILES = (
    "python/src/chuff_mpu/context_expansion.py",
    "python/src/chuff_mpu/context_prediction.py",
    "python/src/chuff_mpu/context_replication.py",
    "python/src/chuff_mpu/sim/context_expansion_experiment.py",
    "python/src/chuff_mpu/sim/context_replication_experiment.py",
    "python/src/chuff_mpu/sim/audit_context_expansion.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def protocol():
    return dict(
        schema="chuff.context-expansion-protocol.v1",
        phase="frozen development and reserved-seed expansion evaluation",
        scope=("Token prediction only; selective expansion among known-rule switching, "
               "IID-seen null and online order-1/order-2 tables; no audio, admission, "
               "semantic or causal claim"),
        cases=list(CASES),
        observed_cases=list(OBSERVED_CASES),
        unseen_families={name: list(pattern) for name, pattern in UNSEEN_FAMILIES.items()},
        patterns=dict(A=[0, 1, 2], B=[0, 2, 1], new_symbol=[0, 1, 3],
                      unsupported_rule=[0, 1, 2, 0, 2, 1]),
        phase_length=96,
        score_start=2,
        training_seeds=[3100, 3101],
        training_length=6000,
        training_noise=.02,
        development_seeds=list(range(3600, 3610)),
        reserved_seeds=list(range(3700, 3730)),
        namespace=811,
        scenario_namespace=812,
        rapid_switch_hazard=.15,
        alphabet=ALPHABET,
        settings=dict(
            context_window=8, context_confidence=.9, update_rate=.15,
            probability_floor=.001, bank2_prior=[.5, .5], bank3_prior=[.49, .49, .02],
            switch_hazard=.15, switch_uniform_leak=.01, switch_prior=[.49, .49, .02],
        ),
        expansion=dict(
            selection_window=32,
            complexity_penalty_per_cell=.06,
            switch_margin=1.5,
            sustained_steps=12,
        ),
        complexity_sensitivity=dict(
            complexity_penalty_per_cell=[.02, .04, .06, .08, .12],
            sustained_steps=[6, 12, 18],
            switch_margin=[1.0, 1.5, 2.0],
            note="Pre-specified diagnostic on reserved seeds; primary settings are not retuned",
        ),
        modes=list(MODES),
        predictor_resources={
            "frozen": dict(probability_cells=16, training_observations=6000),
            "online_order1": dict(probability_cells=16, training_observations=6000),
            "online_order2": dict(probability_cells=64, training_observations=6000),
            "frozen_order2": dict(probability_cells=64, training_observations=6000),
            "mixed_order1": dict(probability_cells=16, training_observations=12000),
            "mixed_order2": dict(probability_cells=64, training_observations=12000),
            "bank2": dict(probability_cells=32, training_observations=12000),
            "bank3": dict(probability_cells=48, training_observations=12000),
            "iid_seen": dict(probability_cells=4, training_observations=0),
            "switch_bank": dict(probability_cells=48, training_observations=12000,
                                state="three component beliefs plus fixed switching matrix",
                                context_window_loglikelihood_cells=0),
            "selective": dict(
                probability_cells=132, training_observations=12000,
                incremental_order1_cells=16, incremental_order2_cells=64,
                shared_pretrained_cells=48, null_cells=4,
                context_window_loglikelihood_cells=24,
                state="banks + switch + null + order1 + order2; all experts updated online",
                note="Total cells count unique tables if shared; not total RAM or compute"),
        },
        context_window_loglikelihood_cells=dict(bank2=16, bank3=24),
        uncertainty=("Seed bootstrap within each partition, conditional on fixed token rules "
                     "and designed scenarios; development seeds were observed during design "
                     "and are not held out"),
        recovery=dict(window=12, consecutive_windows=2, excess_nll=.1),
        context_confirmation_windows=3,
        bootstrap=dict(seed=1803, draws=10000),
        limitations=[
            "Development seeds 3600-3609 were observed during design; reserved seeds 3700-3729 were frozen before evaluation",
            "Unseen rule families were pre-specified, not discovered, and use the existing alphabet",
            "Rapid known-rule switching is a hidden Markov switching process over A/B; deterministic unsupported_rule remains a learnable order-2 pattern",
            "Complexity penalties compare explicit probability cells and training observations, not total RAM or compute",
            "Selective expansion has delayed adaptation because it requires sustained evidence; it does not solve open-ended structural revision",
            "No audio perception, semantic relevance, memory admission or causal-discovery claim",
        ],
        selected_configuration="Primary expansion settings fixed before reserved seeds 3700-3729 were opened",
    )


def scenario(seed, case, plan):
    if case not in CASES:
        raise ValueError("unknown context-expansion case")
    length = plan["phase_length"]
    latent = np.resize(np.array(plan["patterns"]["A"], dtype=int), 3 * length)
    if case == "unchanged":
        pass
    elif case == "known_context":
        latent[length:2 * length] = np.resize(np.array(plan["patterns"]["B"], dtype=int), length)
    elif case == "rapid_known_switch":
        rng = np.random.default_rng(np.random.SeedSequence(
            [seed, plan["scenario_namespace"], 17]))
        state = int(rng.integers(0, 2))
        previous = int(latent[length - 1])
        transitions = ({0: 1, 1: 2, 2: 0}, {0: 2, 2: 1, 1: 0})
        for index in range(length):
            if rng.random() < plan["rapid_switch_hazard"]:
                state = 1 - state
            following = transitions[state][previous]
            latent[length + index] = following
            previous = following
    elif case == "unsupported_rule":
        latent[length:2 * length] = np.resize(np.array(plan["patterns"]["unsupported_rule"], dtype=int), length)
    elif case == "stochastic":
        rng = np.random.default_rng(np.random.SeedSequence(
            [seed, plan["scenario_namespace"], 0]))
        latent[length:2 * length] = rng.integers(0, 3, length)
    elif case == "new_symbol":
        latent[length:2 * length] = np.resize(np.array(plan["patterns"]["new_symbol"], dtype=int), length)
    elif case == "one_off":
        latent[length + length // 2] = 3
    elif case in UNSEEN_FAMILIES:
        latent[length:2 * length] = np.resize(np.array(UNSEEN_FAMILIES[case], dtype=int), length)
    else:
        raise ValueError("unhandled case")
    return latent


def run_stream(seed, case, plan, training):
    tokens = scenario(seed, case, plan)
    actors = {mode: make_predictor(mode, training, plan["settings"], plan["expansion"])
              for mode in MODES}
    for step, token in enumerate(tokens):
        token = int(token)
        predictions = {mode: actor.observe(token) for mode, actor in actors.items()}
        yield dict(seed=seed, case=case, step=step, phase=step // plan["phase_length"],
                   latent_token=token, token=token, predictions=predictions)


def summarize(rows, plan):
    seed, case = rows[0]["seed"], rows[0]["case"]
    result = dict(seed=seed, case=case, family=("observed" if case in OBSERVED_CASES else "unseen"),
                  partition=None, modes={}, selective={})
    change = case not in ("unchanged", "one_off")
    onehot = np.eye(ALPHABET)
    for mode in MODES:
        phases = []
        for phase in range(3):
            selected = [(row["token"], row["predictions"][mode]) for row in rows
                        if row["phase"] == phase and row["step"] >= plan["score_start"]]
            entries = [entry for _, entry in selected]
            contexts = Counter(entry.get("context") or "not_applicable" for entry in entries)
            phases.append(dict(
                nll=float(np.mean([entry["nll"] for entry in entries])),
                entropy=float(np.mean([entry["entropy"] for entry in entries])),
                brier=float(np.mean([
                    np.sum((np.asarray(entry["probabilities"]) - onehot[token]) ** 2)
                    for token, entry in selected
                ])),
                nll_minus_entropy=float(np.mean([entry["nll"] - entry["entropy"] for entry in entries])),
                contexts=dict(contexts), windows=len(entries)))
        recovery, confirmations = {}, {}
        for phase in (1, 2):
            losses = [row["predictions"][mode]["nll"] for row in rows if row["phase"] == phase]
            recovery[str(phase)] = recovery_delay(losses, phases[0]["nll"], plan) if change else None
            target = "B" if phase == 1 and case == "known_context" else (
                "A" if phase == 2 and change else None)
            labels = [row["predictions"][mode].get("context") for row in rows if row["phase"] == phase]
            applicable = mode.startswith("bank") and target is not None
            confirmations[str(phase)] = dict(
                target=target if applicable else None, applicable=applicable,
                observations=context_delay(labels, target, plan["context_confirmation_windows"])
                if applicable else None)
        result["modes"][mode] = dict(
            phases=phases, recovery_observations=recovery,
            known_context_confirmation=confirmations,
            return_minus_initial_nll=phases[2]["nll"] - phases[0]["nll"])
    # Selective-expansion proposal/state diagnostics.
    selected_rows = [row for row in rows if "selective" in row["predictions"]]
    proposals = []
    for row in selected_rows:
        entry = row["predictions"]["selective"]
        if entry.get("proposed"):
            proposals.append(dict(step=row["step"], phase=row["phase"],
                                  previous=entry.get("transition_from"), model=entry.get("transition_to"),
                                  evidence=entry.get("adjusted_scores", {})))
    mid_proposals = [item for item in proposals if item["phase"] == 1]
    return_proposals = [item for item in proposals if item["phase"] == 2]
    state_fractions = {}
    for phase in range(3):
        states = Counter(row["predictions"]["selective"].get("active_model")
                         for row in selected_rows if row["phase"] == phase)
        total = sum(states.values())
        state_fractions[str(phase)] = {
            name: (states.get(name, 0) / total if total else None)
            for name in ("known", "null", "order1", "order2")}
    result["selective"] = dict(
        proposals=proposals,
        proposal_count=len(proposals), mid_proposal_count=len(mid_proposals),
        return_proposal_count=len(return_proposals),
        expansion_mid=bool(mid_proposals), expansion_return=bool(return_proposals),
        first_mid_proposal_delay=(min(item["step"] for item in mid_proposals)
                                  - plan["phase_length"] + 1 if mid_proposals else None),
        mid_models=[item["model"] for item in mid_proposals],
        state_fractions=state_fractions,
        transitions=[dict(step=row["step"], previous=row["predictions"]["selective"].get("transition_from"),
                          current=row["predictions"]["selective"].get("transition_to"))
                     for row in selected_rows
                     if row["predictions"]["selective"].get("transition_to") is not None])
    return result


def _estimate(values, draws):
    values = np.asarray(values, dtype=float)
    return dict(mean=float(values.mean()),
                bootstrap_95=np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist())


def aggregate(summaries, plan):
    report = dict(schema="chuff.context-expansion-report.v1", phase=plan["phase"],
                  uncertainty=plan["uncertainty"], partitions={})
    for partition in ("development", "reserved"):
        seeds = plan[partition + "_seeds"]
        indexed = {(row["partition"], row["case"], row["seed"]): row
                   for row in summaries if row["partition"] == partition}
        expected = {(partition, case, seed) for case in plan["cases"] for seed in seeds}
        if len(indexed) != len(summaries_by_partition(summaries, partition)) or set(indexed) != expected:
            raise ValueError("incomplete or duplicate expansion matrix")
        draws = np.random.default_rng(plan["bootstrap"]["seed"]).integers(
            0, len(seeds), (plan["bootstrap"]["draws"], len(seeds)))
        conditions = []
        for case in plan["cases"]:
            streams = [indexed[partition, case, seed] for seed in seeds]
            condition = dict(case=case, family=("observed" if case in OBSERVED_CASES else "unseen"),
                             modes={}, selective={}, contrasts={})
            for mode in MODES:
                phases = []
                for phase in range(3):
                    items = [row["modes"][mode]["phases"][phase] for row in streams]
                    contexts = {key: _estimate(
                        [item["contexts"].get(key, 0) / item["windows"] for item in items], draws)
                        for key in ("A", "B", "uncertain", "unexplained", "known", "null", "expanded",
                                    "not_applicable")}
                    phases.append(dict(
                        nll=_estimate([item["nll"] for item in items], draws),
                        entropy=_estimate([item["entropy"] for item in items], draws),
                        brier=_estimate([item["brier"] for item in items], draws),
                        nll_minus_entropy=_estimate([item["nll_minus_entropy"] for item in items], draws),
                        context_fractions=contexts))
                recovery, confirmations = {}, {}
                for phase in ("1", "2"):
                    values = [row["modes"][mode]["recovery_observations"][phase] for row in streams]
                    defined = [value for value in values if value is not None]
                    recovery[phase] = dict(per_seed=values, resolved=len(defined), total=len(values),
                        median_resolved=float(np.median(defined)) if defined else None,
                        applicable=case not in ("unchanged", "one_off"))
                    confirm = [row["modes"][mode]["known_context_confirmation"][phase] for row in streams]
                    values = [item["observations"] for item in confirm]
                    defined = [value for value in values if value is not None]
                    confirmations[phase] = dict(per_seed=values, resolved=len(defined), total=len(values),
                        median_resolved=float(np.median(defined)) if defined else None,
                        target=confirm[0]["target"], applicable=confirm[0]["applicable"])
                condition["modes"][mode] = dict(
                    phases=phases, recovery=recovery, known_context_confirmation=confirmations,
                    return_minus_initial_nll=_estimate(
                        [row["modes"][mode]["return_minus_initial_nll"] for row in streams], draws))
            for baseline in ("bank3", "switch_bank", "online_order1", "online_order2", "iid_seen"):
                keys = ("selective_minus_" + baseline + "_phase_nll",)
                condition["contrasts"]["selective_minus_" + baseline] = [
                    _estimate([row["modes"]["selective"]["phases"][phase]["nll"]
                               - row["modes"][baseline]["phases"][phase]["nll"] for row in streams], draws)
                    for phase in range(3)]
            selective_items = [row["selective"] for row in streams]
            condition["selective"] = dict(
                expansion_mid_seed_fraction=float(np.mean([item["expansion_mid"] for item in selective_items])),
                expansion_return_seed_fraction=float(np.mean([item["expansion_return"] for item in selective_items])),
                mean_proposals_mid=float(np.mean([item["mid_proposal_count"] for item in selective_items])),
                mean_proposals_total=float(np.mean([item["proposal_count"] for item in selective_items])),
                first_mid_proposal_delay=dict(
                    per_seed=[item["first_mid_proposal_delay"] for item in selective_items],
                    resolved=sum(item["first_mid_proposal_delay"] is not None for item in selective_items),
                    total=len(selective_items),
                    median_resolved=(float(np.median([item["first_mid_proposal_delay"] for item in selective_items
                                                      if item["first_mid_proposal_delay"] is not None]))
                                      if any(item["first_mid_proposal_delay"] is not None for item in selective_items)
                                      else None)),
                mid_model_counts={name: int(sum(item["mid_models"].count(name) for item in selective_items))
                                  for name in ("order1", "order2")},
                state_fraction_estimates={
                    str(phase): {state: _estimate(
                        [item["state_fractions"][str(phase)][state] for item in selective_items], draws)
                        for state in ("known", "null", "order1", "order2")}
                    for phase in range(3)})
            conditions.append(condition)
        report["partitions"][partition] = dict(seeds=list(seeds), conditions=conditions)
    return report


def summaries_by_partition(summaries, partition):
    return [row for row in summaries if row["partition"] == partition]


def markdown(report):
    lines = ["# Selective temporal-model expansion", "",
             "Token prediction only. Development seeds were observed during design; reserved seeds were frozen before evaluation.", ""]
    for partition in ("development", "reserved"):
        lines.extend(["## " + partition.capitalize() + " — middle-phase mean NLL", "",
                      "| Case | bank3 | switch_bank | online_order1 | online_order2 | iid_seen | selective |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for condition in report["partitions"][partition]["conditions"]:
            scores = [f"{condition['modes'][mode]['phases'][1]['nll']['mean']:.3f}"
                      for mode in ("bank3", "switch_bank", "online_order1", "online_order2", "iid_seen", "selective")]
            lines.append(f"| {condition['case']} | " + " | ".join(scores) + " |")
        lines.extend(["", "## " + partition.capitalize() + " — selective expansion events", "",
                      "| Case | Middle expansion seeds | Mean middle proposals | Median first middle delay | Models in middle |",
                      "|---|---:|---:|---:|---|"])
        for condition in report["partitions"][partition]["conditions"]:
            selective = condition["selective"]
            delay = selective["first_mid_proposal_delay"]
            lines.append("| {case} | {fraction:.2f} | {count:.2f} | {delay} | {models} |".format(
                case=condition["case"], fraction=selective["expansion_mid_seed_fraction"],
                count=selective["mean_proposals_mid"],
                delay="—" if delay["median_resolved"] is None else f"{delay['median_resolved']:.1f}",
                models=selective["mid_model_counts"]))
        lines.append("")
    lines.extend([report["uncertainty"], "",
                  "Complexity penalty is charged per probability cell over the selection window; expansion requires sustained advantage over known-rule bank/switch and IID null."])
    return "\n".join(lines)


def _run_selective(seed, case, plan, training, expansion):
    tokens = scenario(seed, case, plan)
    actor = make_predictor("selective", training, plan["settings"], expansion)
    losses, proposals = [], []
    for step, token in enumerate(tokens):
        result = actor.observe(int(token))
        losses.append((step // plan["phase_length"], result["nll"]))
        if result.get("proposed"):
            proposals.append((step, result.get("transition_to")))
    phase_nll = {
        str(phase): float(np.mean([loss for p, loss in losses if p == phase]))
        for phase in range(3)}
    return dict(phase_nll=phase_nll,
                mid_proposals=sum(1 for step, _ in proposals if plan["phase_length"] <= step < 2 * plan["phase_length"]),
                expansion_mid=any(plan["phase_length"] <= step < 2 * plan["phase_length"] for step, _ in proposals))


def sensitivity(plan, training):
    entries = []
    base = dict(plan["expansion"])
    for parameter in ("complexity_penalty_per_cell", "sustained_steps", "switch_margin"):
        values = plan["complexity_sensitivity"][parameter]
        for value in values:
            expansion = dict(base, **{parameter: value})
            for case in plan["cases"]:
                streams = [_run_selective(seed, case, plan, training, expansion)
                           for seed in plan["reserved_seeds"]]
                entries.append(dict(
                    parameter=parameter, value=value, case=case,
                    family=("observed" if case in OBSERVED_CASES else "unseen"),
                    middle_nll=float(np.mean([row["phase_nll"]["1"] for row in streams])),
                    return_nll=float(np.mean([row["phase_nll"]["2"] for row in streams])),
                    expansion_mid_seed_fraction=float(np.mean([row["expansion_mid"] for row in streams])),
                    mean_mid_proposals=float(np.mean([row["mid_proposals"] for row in streams]))))
    return dict(schema="chuff.context-expansion-sensitivity.v1",
                primary=plan["expansion"], entries=entries)


def build(plan_path, output):
    plan = json.loads(plan_path.read_text())
    if plan != protocol():
        raise ValueError("protocol differs from this runner; version changes explicitly")
    training = build_training(plan)
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[4]
    manifest = dict(schema="chuff.context-expansion-archive.v1", phase=plan["phase"],
                    source_sha256={}, input_sha256={}, output_sha256={},
                    dependencies=dict(python=platform.python_version(), numpy=np.__version__),
                    streams=0, observations=0, predictions=0, modes=list(MODES),
                    predictor_resources=plan["predictor_resources"],
                    expansion=plan["expansion"],
                    context_window_loglikelihood_cells=plan["context_window_loglikelihood_cells"])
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
        for partition in ("development", "reserved"):
            for case in plan["cases"]:
                for seed in plan[partition + "_seeds"]:
                    rows = list(run_stream(seed, case, plan, training))
                    for row in rows:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                    summary = summarize(rows, plan)
                    summary["partition"] = partition
                    summaries.append(summary)
                    manifest["streams"] += 1
                    manifest["observations"] += len(rows)
                    manifest["predictions"] += len(rows) * len(MODES)
    (output / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    report = aggregate(summaries, plan)
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "report.md").write_text(markdown(report), encoding="utf-8")
    sensitivity_result = sensitivity(plan, training)
    (output / "sensitivity.json").write_text(json.dumps(sensitivity_result, indent=2), encoding="utf-8")
    manifest["output_sha256"] = {
        name: digest((output / name).read_bytes())
        for name in ("observations.jsonl.gz", "summary.json", "report.json", "report.md", "sensitivity.json")
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.protocol, args.output)


if __name__ == "__main__":
    main()
