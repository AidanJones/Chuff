"""Information-seeking probe calls under an explicit call budget."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


SCHEMA = "chuff.information-seeking-probes.v1"
CONDITIONS = ("stable", "partner_change", "echo_change")
POLICIES = ("passive", "random_probe", "hypothesis_directed")
RULES = {"R0": {0: 1, 1: 2, 2: 0}, "R1": {0: 2, 1: 0, 2: 1}}
HYPOTHESES = (("R0", "echo_off"), ("R1", "echo_off"), ("R0", "echo_on"), ("R1", "echo_on"))
STEPS = 96
CHANGE_STEP = 48
ECHO_DELAY = 1
RESPONSE_DELAY = 3
CALL_BUDGET = 12
EMISSION_NOISE = .02
CALL_COST = .05
SOURCE_FILES = (
    "python/src/chuff_mpu/information_seeking_probes.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def protocol():
    opportunities = list(range(1, STEPS - RESPONSE_DELAY, 3))
    return dict(schema="chuff.information-seeking-protocol.v1",
        task="ch-6w4.3.1.6", conditions=list(CONDITIONS), policies=list(POLICIES),
        development_seeds=[5400, 5401], evaluation_seeds=list(range(5500, 5510)),
        steps=STEPS, tokens=3, change_step=CHANGE_STEP,
        echo_delay=ECHO_DELAY, response_delay=RESPONSE_DELAY,
        call_budget=CALL_BUDGET, action_opportunities=opportunities,
        random_call_probability=.5, call_cost_nats=CALL_COST,
        emission_noise=EMISSION_NOISE, hypothesis_switch_hazard=.001,
        hypothesis_space=[dict(rule=r, echo=e) for r, e in HYPOTHESES],
        hidden_transition=dict(stable="(R0, echo_off) throughout",
            partner_change="at step48 (R0,off)->(R1,off)",
            echo_change="at step48 (R0,off)->(R0,on)"),
        likelihood="Deterministic response/echo predicted with .98/.01 emission noise; exogenous/no-consequence observations uniform 1/3",
        metrics=dict(information_gain="initial entropy - posterior entropy (bits)",
                     adaptation="steps after change until correct new hypothesis posterior >=.9; censored reported",
                     calls="number of calls used out of explicit budget12",
                     task_cost="cumulative prequential NLL of posterior predictive + .05 nats per call",
                     self_echo="echo-source observation count and posterior argmax echo-mode correctness, modeled separately"),
        uncertainty="Paired seed bootstrap over10 evaluation seeds, conditional on fixed exogenous schedule",
        scope="Synthetic token/action simulation only; physical bench validation remains HUMAN_TODO",
        limitations=["Discrete token observation model with deterministic response/echo except event noise",
                     "Exogenous schedule identical across policies/conditions; policy cannot see latent hypothesis",
                     "Self-echo modeled by action-history prediction, not microphone echo cancellation"])


def exogenous_schedule(seed, plan):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1101]))
    tokens = []
    previous = 0
    for step in range(plan["steps"]):
        if step == 0:
            token = 0
        else:
            token = int(rng.integers(0, 3)) if rng.random() < .10 else (previous + 1) % 3
        tokens.append(token)
        previous = token
    return tokens


def hidden_hypothesis(condition, step, plan):
    rule, echo = "R0", "echo_off"
    if step >= plan["change_step"]:
        if condition == "partner_change":
            rule = "R1"
        elif condition == "echo_change":
            echo = "echo_on"
    return rule, echo


def observation_at(step, actions, exogenous, hypothesis, plan):
    rule_name, echo_mode = hypothesis
    due_response = None
    if step >= plan["response_delay"]:
        candidate = actions[step - plan["response_delay"]]
        if candidate is not None:
            due_response = candidate
    if due_response is not None:
        return RULES[rule_name][due_response], "response"
    if echo_mode == "echo_on" and step >= plan["echo_delay"]:
        candidate = actions[step - plan["echo_delay"]]
        if candidate is not None:
            return candidate, "echo"
    return exogenous[step], "exogenous"


def observation_predictability(step, action_history, hypothesis, plan):
    """Return predicted token if consequence due under hypothesis, else None."""
    token, source = observation_at(step, action_history, [0] * plan["steps"],
                                   hypothesis, plan)
    return (token if source != "exogenous" else None, source)


def predictive_distribution(step, action_history, hypothesis, plan):
    predicted, source = observation_predictability(step, action_history, hypothesis, plan)
    if predicted is None:
        return np.full(3, 1 / 3)
    p = np.full(3, plan["emission_noise"] / 2)
    p[predicted] += 1 - plan["emission_noise"]
    return p


def posterior_update(posterior, step, action_history, token, plan):
    likelihood = np.array([predictive_distribution(step, action_history, h, plan)[token]
                           for h in HYPOTHESES])
    updated = posterior * likelihood
    return updated / max(float(updated.sum()), 1e-300)


def entropy_bits(posterior):
    posterior = np.asarray(posterior, dtype=float)
    p = posterior[posterior > 1e-12]
    return float(-np.sum(p * np.log2(p)))


def expected_information_gain(posterior, action, step, action_history, plan):
    """Expected entropy reduction from issuing action at this opportunity."""
    future_actions = list(action_history)
    future_actions.extend([None] * (plan["steps"] - len(future_actions)))
    future_actions[step] = action
    steps = [future for future in (step + plan["echo_delay"],
                                   step + plan["response_delay"]) if future < plan["steps"]]
    frontier = [(np.asarray(posterior, dtype=float).copy(), 1.0)]
    for future_step in steps:
        next_frontier = []
        for post_state, weight in frontier:
            outcome_probs = np.zeros(3)
            outcome_posts = []
            for token in range(3):
                likelihood = np.array([predictive_distribution(
                    future_step, future_actions, hypothesis, plan)[token]
                    for hypothesis in HYPOTHESES])
                probs = post_state * likelihood
                probability = float(probs.sum())
                outcome_probs[token] = probability
                outcome_posts.append(probs / max(probability, 1e-300))
            total = max(float(outcome_probs.sum()), 1e-300)
            for token in range(3):
                if outcome_probs[token] > 1e-15:
                    next_frontier.append((outcome_posts[token],
                                          weight * outcome_probs[token] / total))
        frontier = next_frontier
    expected_entropy = sum(weight * entropy_bits(post_state)
                           for post_state, weight in frontier)
    return max(0.0, entropy_bits(posterior) - expected_entropy)


def choose_action(policy, step, posterior, action_history, budget_left, opportunity_index,
                  rng, plan):
    if policy == "passive" or budget_left <= 0:
        return None, False
    if policy == "random_probe":
        if rng.random() < plan["random_call_probability"]:
            return int(rng.integers(0, 3)), True
        return None, False
    entropy = entropy_bits(posterior)
    maintenance = opportunity_index % 4 == 0
    gains = [expected_information_gain(posterior, action, step, action_history, plan)
             for action in range(3)]
    best = int(np.argmax(gains))
    if entropy < .15:
        return (best, True) if maintenance else (None, False)
    if gains[best] < .01:
        return None, False
    return best, True


def run_stream(seed, condition, policy, plan):
    exogenous = exogenous_schedule(seed, plan)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1102, POLICIES.index(policy)]))
    posterior = np.full(len(HYPOTHESES), 1 / len(HYPOTHESES))
    action_history = [None] * plan["steps"]
    actions_used = 0
    calls = 0
    rows = []
    opportunities = plan["action_opportunities"]
    opportunity_index = 0
    adaptation_step = None
    for step in range(plan["steps"]):
        truth_hyp = hidden_hypothesis(condition, step, plan)
        observed, source = observation_at(step, action_history, exogenous, truth_hyp, plan)
        # Pre-observation posterior predictive distribution.
        mix = sum(posterior[i] * predictive_distribution(step, action_history, h, plan)
                  for i, h in enumerate(HYPOTHESES))
        nll = float(-np.log(max(mix[observed], 1e-12)))
        truth_index = HYPOTHESES.index(truth_hyp)
        preposterior = posterior.copy()
        posterior = posterior_update(posterior, step, action_history, observed, plan)
        if plan.get("hypothesis_switch_hazard", 0) > 0:
            hazard = plan["hypothesis_switch_hazard"]
            posterior = (1 - hazard) * posterior + hazard / len(HYPOTHESES)
        if (condition != "stable" and step >= plan["change_step"] and adaptation_step is None
                and posterior[truth_index] >= .9):
            adaptation_step = step - plan["change_step"] + 1
        action = None
        called = False
        if step in opportunities:
            action, called = choose_action(policy, step, posterior, action_history,
                                           plan["call_budget"] - calls, opportunity_index,
                                           rng, plan)
            opportunity_index += 1
            if called:
                calls += 1
        action_history[step] = action
        rows.append(dict(
            seed=seed, condition=condition, policy=policy, step=step,
            exogenous=exogenous[step], observation=observed, source=source,
            action=action, called=bool(called), calls_so_far=calls,
            posterior=posterior.tolist(), pre_posterior=preposterior.tolist(),
            predictive=mix.tolist(), nll=nll, entropy=entropy_bits(posterior),
            pre_entropy=entropy_bits(preposterior),
            correct_posterior=float(posterior[truth_index]),
            truth_hypothesis=dict(rule=truth_hyp[0], echo=truth_hyp[1]),
            echo_source=source == "echo", response_source=source == "response",
            echo_mode_correct=bool((posterior[2] + posterior[3]) >= .5) if source == "echo" else None,
            adaptation_step=adaptation_step))
    return rows


def summarize(rows, plan):
    seed, condition, policy = rows[0]["seed"], rows[0]["condition"], rows[0]["policy"]
    nll = [row["nll"] for row in rows]
    calls = rows[-1]["calls_so_far"]
    entropy_initial = float(np.log2(len(HYPOTHESES)))
    pre = [row for row in rows if row["step"] < plan["change_step"]]
    post = [row for row in rows if row["step"] >= plan["change_step"]]
    final_entropy = rows[-1]["entropy"]
    pre_end_entropy = pre[-1]["entropy"]
    adaptation = next((row["adaptation_step"] for row in post
                       if row["adaptation_step"] is not None), None)
    echo_rows = [row for row in rows if row["echo_source"]]
    response_rows = [row for row in rows if row["response_source"]]
    return dict(seed=seed, condition=condition, policy=policy,
        nll=float(np.mean(nll)),
        task_cost=float(np.sum(nll) + plan["call_cost_nats"] * calls),
        calls=int(calls),
        information_gain_pre=entropy_initial - pre_end_entropy,
        information_gain_total=entropy_initial - final_entropy,
        pre_entropy=pre_end_entropy, final_entropy=final_entropy,
        adaptation_step=adaptation,
        echo_events=len(echo_rows),
        echo_mode_correct_fraction=float(np.mean([row["echo_mode_correct"] for row in echo_rows]))
        if echo_rows else None,
        response_events=len(response_rows),
        call_opportunity_used=sum(row["called"] for row in rows))


def _estimate(values, draws):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None
    return dict(mean=float(values.mean()),
                bootstrap_95=np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist())


def aggregate(summaries, plan):
    seeds = plan["evaluation_seeds"]
    indexed = {(row["condition"], row["policy"], row["seed"]): row for row in summaries}
    expected = {(c, p, s) for c in plan["conditions"] for p in plan["policies"] for s in seeds}
    if len(indexed) != len(summaries) or set(indexed) != expected:
        raise ValueError("incomplete probe matrix")
    draws = np.random.default_rng(1803).integers(0, len(seeds), (10000, len(seeds)))
    result = dict(schema="chuff.information-seeking-report.v1",
        uncertainty="Paired seed bootstrap over10 evaluation seeds; adaptation censoring reported explicitly")
    conditions = {}
    for condition in plan["conditions"]:
        item = {}
        for policy in plan["policies"]:
            runs = [indexed[condition, policy, seed] for seed in seeds]
            metrics = {}
            for key in ("nll", "task_cost", "information_gain_pre", "information_gain_total",
                        "pre_entropy", "final_entropy", "calls"):
                metrics[key] = _estimate([run[key] for run in runs], draws)
            adaptation_values = [run["adaptation_step"] for run in runs]
            defined = [value for value in adaptation_values if value is not None]
            metrics["adaptation"] = dict(
                per_seed=adaptation_values, resolved=len(defined), total=len(runs),
                median=float(np.median(defined)) if defined else None,
                applicable=condition != "stable")
            metrics["echo_events"] = _estimate([run["echo_events"] for run in runs], draws)
            echo_fracs = [run["echo_mode_correct_fraction"] for run in runs
                          if run["echo_mode_correct_fraction"] is not None]
            if len(echo_fracs) == len(seeds):
                metrics["echo_mode_correct"] = _estimate(echo_fracs, draws)
            elif echo_fracs:
                metrics["echo_mode_correct"] = dict(mean=float(np.mean(echo_fracs)),
                                                   bootstrap_95=None, paired_seeds=len(echo_fracs))
            else:
                metrics["echo_mode_correct"] = None
            metrics["response_events"] = _estimate([run["response_events"] for run in runs], draws)
            item[policy] = metrics
        contrasts = {}
        for other in ("passive", "random_probe"):
            contrasts["hypothesis_directed_minus_" + other] = {
                key: _estimate([indexed[condition, "hypothesis_directed", seed][key]
                                - indexed[condition, other, seed][key] for seed in seeds], draws)
                for key in ("nll", "task_cost", "information_gain_pre",
                            "information_gain_total", "calls")}
        item["contrasts"] = contrasts
        conditions[condition] = item
    result["conditions"] = conditions
    return result


def markdown(report):
    lines = ["# Information-seeking probe calls under a call budget", "",
             "Synthetic token/action simulation; calls cost .05 nats each; physical validation remains separate.", "",
             "| Condition | Policy | Mean NLL | Task cost | Calls | IG pre (bits) | IG total | Adaptation (resolved/10, median) | Echo events | Echo mode correct |",
             "|---|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    for condition, item in report["conditions"].items():
        for policy in POLICIES:
            m = item[policy]
            ad = m["adaptation"]
            lines.append("| {c} | {p} | {nll:.3f} | {cost:.2f} | {calls:.1f} | {ig:.2f} | {igt:.2f} | {res}/{tot}, {med} | {echo:.1f} | {ec} |".format(
                c=condition, p=policy, nll=m["nll"]["mean"], cost=m["task_cost"]["mean"],
                calls=m["calls"]["mean"], ig=m["information_gain_pre"]["mean"],
                igt=m["information_gain_total"]["mean"], res=ad["resolved"], tot=ad["total"],
                med="—" if ad["median"] is None else f"{ad['median']:.1f}",
                echo=m["echo_events"]["mean"],
                ec="—" if m["echo_mode_correct"] is None else f"{m['echo_mode_correct']['mean']:.2f}"))
    lines.extend(["", report["uncertainty"], ""])
    return "\n".join(lines)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def build(plan_path, output):
    plan = json.loads(Path(plan_path).read_text())
    if plan != protocol():
        raise ValueError("protocol differs from runner")
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[3]
    manifest = dict(schema="chuff.information-seeking-archive.v1", source_sha256={},
                    input_sha256={}, output_sha256={}, seeds=plan["evaluation_seeds"],
                    conditions=plan["conditions"], policies=plan["policies"])
    for name in SOURCE_FILES:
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
        for condition in plan["conditions"]:
            for policy in plan["policies"]:
                for seed in plan["evaluation_seeds"]:
                    rows = run_stream(seed, condition, policy, plan)
                    for row in rows:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                    summaries.append(summarize(rows, plan))
                    print(f"{condition}/{policy} seed={seed}", flush=True)
    (output / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    report = aggregate(summaries, plan)
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "report.md").write_text(markdown(report), encoding="utf-8")
    manifest["output_sha256"] = {name: digest((output / name).read_bytes())
        for name in ("observations.jsonl.gz", "summary.json", "report.json", "report.md")}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def audit(folder):
    folder = Path(folder)
    load = lambda name: json.loads((folder / name).read_text())
    manifest = load("manifest.json")
    assert manifest["schema"] == "chuff.information-seeking-archive.v1"
    for name, expected in manifest["source_sha256"].items():
        assert digest((folder / "source" / name).read_bytes()) == expected, name
    for name, expected in manifest["input_sha256"].items():
        assert digest((folder / name).read_bytes()) == expected, name
    for name, expected in manifest["output_sha256"].items():
        assert digest((folder / name).read_bytes()) == expected, name
    plan = load("input/protocol.json")
    assert plan == protocol()
    summaries = []
    with gzip.open(folder / "observations.jsonl.gz", "rt", encoding="utf-8") as stream:
        source = iter(json.loads(line) for line in stream)
        for condition in plan["conditions"]:
            for policy in plan["policies"]:
                for seed in plan["evaluation_seeds"]:
                    rows = []
                    for expected in run_stream(seed, condition, policy, plan):
                        assert next(source) == expected
                        rows.append(expected)
                    summaries.append(summarize(rows, plan))
        try:
            next(source)
            raise AssertionError("extra rows")
        except StopIteration:
            pass
    assert summaries == load("summary.json")
    report = aggregate(summaries, plan)
    assert report == load("report.json")
    assert markdown(report) == (folder / "report.md").read_text()
    print(f"{len(summaries)} streams; hashes, exact replay, summaries and probe report verified")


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
