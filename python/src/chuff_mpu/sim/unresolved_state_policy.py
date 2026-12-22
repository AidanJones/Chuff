"""Bounded unresolved-state behaviour: recurrence versus learning-progress/feedback."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from chuff_mpu.context_replication import build_training, make_predictor


SCHEMA = "chuff.unresolved-state-policy.v1"
CASES = ("unchanged", "transient_surprise", "sustained_mismatch",
         "irreducible_noise", "useful_one_off")
POLICIES = ("two_sighting", "bounded_unresolved")
STEPS = 96
CHANGE_START = 32
CHANGE_STOP = 64
NOVEL_TOKEN = 3
KNOWN_TOKENS = (0, 1, 2)
PERMANENT_BUDGET = 4
PENDING_BUDGET = 8
PENDING_TTL = 8
LEARNING_SIGHTINGS = 3
LEARNING_IMPROVEMENT = .25
SOURCE_FILES = (
    "python/src/chuff_mpu/sim/unresolved_state_policy.py",
    "python/src/chuff_mpu/context_prediction.py",
    "python/src/chuff_mpu/context_replication.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def protocol():
    return dict(schema="chuff.unresolved-state-policy-protocol.v1",
        task="ch-6w4.3.1.4", cases=list(CASES), policies=list(POLICIES),
        development_seeds=[5600, 5601],
        evaluation_seeds=list(range(5700, 5710)),
        steps=STEPS, change_start=CHANGE_START, change_stop=CHANGE_STOP,
        novel_token=NOVEL_TOKEN, known_tokens=list(KNOWN_TOKENS),
        budgets=dict(permanent_prototypes=PERMANENT_BUDGET,
                     pending_entries=PENDING_BUDGET, pending_ttl_steps=PENDING_TTL),
        learning_progress=dict(sightings=LEARNING_SIGHTINGS,
                               min_nll_improvement=LEARNING_IMPROVEMENT,
                               density_window=8, min_window_density=.75,
                               predictor="online_order1 continuation trained on A/B prototype tables"),
        feedback="Useful one-off has an explicit external feedback bit at step49; feedback triggers immediate response only and never bypasses recurrence/learning for permanent admission",
        scope="Token simulation only; no audio, semantic relevance or deployed learner changes",
        limitations=["Token/discrete events and synthetic schedules",
                     "Equal budgets are explicit prototype/pending slots, not total RAM",
                     "Importance exists only through the declared feedback signal for useful_one_off",
                     "Panel noise is IID uniform over four tokens; no field robustness claim"])


def _monitor_plan():
    return dict(training_seeds=[3100, 3101], training_length=600, training_noise=.02,
                namespace=811, patterns=dict(A=[0, 1, 2], B=[0, 2, 1]),
                settings=dict(update_rate=.15, probability_floor=.001,
                              context_window=8, context_confidence=.9,
                              bank2_prior=[.5, .5], bank3_prior=[.49, .49, .02]))


def scenario(seed, case, plan):
    tokens = [i % 3 for i in range(plan["steps"])]
    feedback = [False] * plan["steps"]
    if case == "transient_surprise":
        tokens[48] = NOVEL_TOKEN
    elif case == "sustained_mismatch":
        for step in range(plan["change_start"], plan["change_stop"]):
            tokens[step] = NOVEL_TOKEN
    elif case == "irreducible_noise":
        rng = np.random.default_rng(np.random.SeedSequence([seed, 1201]))
        for step in range(plan["change_start"], plan["change_stop"]):
            tokens[step] = int(rng.integers(0, 4))
    elif case == "useful_one_off":
        tokens[48] = NOVEL_TOKEN
        feedback[49] = True
    elif case != "unchanged":
        raise ValueError("unknown case")
    return tokens, feedback


class BoundedPolicy:
    def __init__(self, policy, plan):
        if policy not in POLICIES:
            raise ValueError("unknown policy")
        self.policy = policy
        self.plan = plan
        self.permanent = set(KNOWN_TOKENS)
        self.pending = {}
        self.sightings = defaultdict(list)
        self.unresolved = []
        self.feedback_alert = None
        self.step = 0
        self.observation_history = []

    def observe(self, step, token, nll, feedback):
        self.step = step
        self.observation_history.append(token)
        # expire bounded pending entries
        self.pending = {key: value for key, value in self.pending.items()
                        if step - value["last"] <= self.plan["budgets"]["pending_ttl_steps"]}
        known = token in self.permanent
        mismatch = not known
        response = bool(feedback)
        admitted = False
        unresolved = False
        if mismatch:
            self.sightings[token].append(nll)
            if self.policy == "two_sighting":
                entry = self.pending.get(token)
                if entry is None:
                    if len(self.pending) < self.plan["budgets"]["pending_entries"]:
                        self.pending[token] = dict(hits=1, last=step, first=step)
                elif step - entry["last"] >= 2:
                    entry["hits"] += 1
                    entry["last"] = step
                    if entry["hits"] >= 2 and len(self.permanent) < self.plan["budgets"]["permanent_prototypes"]:
                        self.permanent.add(token)
                        self.pending.pop(token, None)
                        admitted = True
            else:
                unresolved = True
                if token not in self.unresolved:
                    self.unresolved.append(token)
                entry = self.pending.get(token)
                if entry is None:
                    if len(self.pending) < self.plan["budgets"]["pending_entries"]:
                        self.pending[token] = dict(hits=1, last=step, first=step, errors=[nll])
                else:
                    if step - entry["last"] >= 2:
                        entry["hits"] += 1
                        entry["last"] = step
                    entry["errors"].append(nll)
                    errors = entry["errors"]
                    window = self.observation_history[-self.plan["learning_progress"]["density_window"]:]
                    density = sum(value == token for value in window) / max(1, len(window))
                    if (entry["hits"] >= self.plan["learning_progress"]["sightings"]
                            and len(errors) >= self.plan["learning_progress"]["sightings"]
                            and density >= self.plan["learning_progress"]["min_window_density"]
                            and len(self.permanent) < self.plan["budgets"]["permanent_prototypes"]):
                        early = float(np.mean(errors[:2]))
                        late = float(np.mean(errors[-2:]))
                        if early - late >= self.plan["learning_progress"]["min_nll_improvement"]:
                            self.permanent.add(token)
                            self.pending.pop(token, None)
                            admitted = True
                            unresolved = False
        if response and self.feedback_alert is None:
            self.feedback_alert = step
        return dict(recognition=bool(token in self.permanent and not admitted),
                    unresolved=unresolved, learned=admitted,
                    feedback_response=response, mismatch=bool(mismatch),
                    permanent=list(sorted(self.permanent)),
                    pending=list(sorted(self.pending)),
                    response=bool(unresolved or response or admitted))


def run_stream(seed, case, policy, plan, training):
    tokens, feedback = scenario(seed, case, plan)
    model = make_predictor("online_order1", training, plan["_settings"])
    actor = BoundedPolicy(policy, plan)
    rows = []
    for step, (token, fb) in enumerate(zip(tokens, feedback)):
        result = model.observe(token)
        nll = result["nll"]
        action = actor.observe(step, token, nll, fb)
        rows.append(dict(seed=seed, case=case, policy=policy, step=step,
                         token=token, feedback=bool(fb), nll=nll,
                         prediction_nll=nll, **action))
    return rows


def summarize(rows, plan):
    seed, case, policy = rows[0]["seed"], rows[0]["case"], rows[0]["policy"]
    mismatches = [row for row in rows if row["mismatch"]]
    noise_rows = [row for row in rows if plan["change_start"] <= row["step"] < plan["change_stop"]]
    admitted_tokens = sorted({row["token"] for row in rows if row["learned"]})
    # Recognition risk: post-admission observations of a learned novel token
    # (outside intended sustained class) treated as recognized noise.
    learned_novel = set(admitted_tokens) - set(KNOWN_TOKENS)
    if case == "sustained_mismatch":
        learned_novel_observations = 0
    else:
        learned_novel_observations = sum(row["recognition"] and row["token"] in learned_novel
                                         and plan["change_start"] <= row["step"] < plan["change_stop"]
                                         for row in rows)
    first_mismatch = next((row["step"] for row in rows if row["mismatch"]), None)
    first_response = next((row["step"] for row in rows if row["mismatch"] and row["response"]), None)
    first_feedback = next((row["step"] for row in rows if row["feedback"]), None)
    first_feedback_response = next((row["step"] for row in rows
                                    if row["feedback"] and row["feedback_response"]), None)
    return dict(seed=seed, case=case, policy=policy,
        mismatch_observations=len(mismatches),
        unresolved_observations=sum(row["unresolved"] for row in rows),
        abstention_coverage=(sum(row["unresolved"] for row in mismatches) / len(mismatches)
                             if mismatches else None),
        recognition_risk=(learned_novel_observations / max(1, sum(row["token"] in learned_novel for row in rows))
                          if learned_novel else 0.0),
        novel_observations=sum(row["token"] == NOVEL_TOKEN for row in rows),
        false_admissions=len(learned_novel) if case != "sustained_mismatch" else 0,
        sustained_admitted=bool(learned_novel) if case == "sustained_mismatch" else None,
        response_latency=(None if first_mismatch is None or first_response is None else first_response - first_mismatch + 1),
        feedback_response_latency=(None if first_feedback is None or first_feedback_response is None
                                   else first_feedback_response - first_feedback + 1),
        final_permanent=list(rows[-1]["permanent"]))


def _estimate(values, draws):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None
    return dict(mean=float(values.mean()),
                bootstrap_95=np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist())


def aggregate(summaries, plan):
    seeds = plan["evaluation_seeds"]
    indexed = {(row["case"], row["policy"], row["seed"]): row for row in summaries}
    expected = {(c, p, s) for c in plan["cases"] for p in plan["policies"] for s in seeds}
    if len(indexed) != len(summaries) or set(indexed) != expected:
        raise ValueError("incomplete unresolved matrix")
    draws = np.random.default_rng(1803).integers(0, len(seeds), (10000, len(seeds)))
    result = dict(schema="chuff.unresolved-state-report.v1",
        uncertainty="Paired seed bootstrap over10 evaluation seeds; conditional on synthetic schedules")
    cases = {}
    for case in plan["cases"]:
        item = {}
        for policy in plan["policies"]:
            runs = [indexed[case, policy, seed] for seed in seeds]
            metrics = {}
            for key in ("mismatch_observations", "unresolved_observations",
                        "abstention_coverage", "recognition_risk", "false_admissions"):
                metrics[key] = _estimate([run[key] for run in runs
                                          if run[key] is not None], draws)
            for key in ("response_latency", "feedback_response_latency"):
                values = [run[key] for run in runs if run[key] is not None]
                metrics[key] = dict(resolved=len(values), total=len(runs),
                                    median=None if not values else float(np.median(values)),
                                    mean=None if not values else float(np.mean(values)))
            if case == "sustained_mismatch":
                metrics["sustained_admitted_count"] = sum(bool(run["sustained_admitted"]) for run in runs)
            item[policy] = metrics
        cases[case] = item
    result["cases"] = cases
    return result


def markdown(report):
    lines = ["# Bounded unresolved-state behaviour", "",
             "Token simulation; relevance only through declared feedback for useful_one_off.", "",
             "| Case | Policy | Mismatch obs | Unresolved obs | Abstention coverage | Recognition risk | False admissions | Response latency | Feedback latency |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for case, item in report["cases"].items():
        for policy in POLICIES:
            m = item[policy]
            rl = m["response_latency"]
            fl = m["feedback_response_latency"]
            lines.append("| {c} | {p} | {mo:.2f} | {uo:.2f} | {ac} | {rr:.3f} | {fa:.2f} | {rl} | {fl} |".format(
                c=case, p=policy, mo=m["mismatch_observations"]["mean"],
                uo=m["unresolved_observations"]["mean"],
                ac="—" if m["abstention_coverage"] is None else f"{m['abstention_coverage']['mean']:.2f}",
                rr=m["recognition_risk"]["mean"], fa=m["false_admissions"]["mean"],
                rl="—" if rl["median"] is None else f"{rl['median']:.1f} ({rl['resolved']}/{rl['total']})",
                fl="—" if fl["median"] is None else f"{fl['median']:.1f} ({fl['resolved']}/{fl['total']})"))
    lines.extend(["", report["uncertainty"], ""])
    return "\n".join(lines)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def build(plan_path, output):
    plan = json.loads(Path(plan_path).read_text())
    if plan != protocol():
        raise ValueError("protocol differs from runner")
    training_plan = _monitor_plan()
    training = build_training(training_plan)
    plan["_settings"] = training_plan["settings"]
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[4]
    manifest = dict(schema="chuff.unresolved-state-archive.v1", source_sha256={},
                    input_sha256={}, output_sha256={}, seeds=plan["evaluation_seeds"],
                    cases=plan["cases"], policies=plan["policies"])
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
        for case in plan["cases"]:
            for policy in plan["policies"]:
                for seed in plan["evaluation_seeds"]:
                    rows = run_stream(seed, case, policy, plan, training)
                    for row in rows:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                    summaries.append(summarize(rows, plan))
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
    assert manifest["schema"] == "chuff.unresolved-state-archive.v1"
    for name, expected in manifest["source_sha256"].items():
        assert digest((folder / "source" / name).read_bytes()) == expected, name
    for name, expected in manifest["input_sha256"].items():
        assert digest((folder / name).read_bytes()) == expected, name
    for name, expected in manifest["output_sha256"].items():
        assert digest((folder / name).read_bytes()) == expected, name
    plan = load("input/protocol.json")
    assert plan == protocol()
    training = build_training(_monitor_plan())
    internal = dict(plan, _settings=_monitor_plan()["settings"])
    summaries = []
    with gzip.open(folder / "observations.jsonl.gz", "rt", encoding="utf-8") as stream:
        source = iter(json.loads(line) for line in stream)
        for case in plan["cases"]:
            for policy in plan["policies"]:
                for seed in plan["evaluation_seeds"]:
                    rows = []
                    for expected in run_stream(seed, case, policy, internal, training):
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
    print(f"{len(summaries)} streams; hashes, exact replay, unresolved policy summaries and report verified")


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
