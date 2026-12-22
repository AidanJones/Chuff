"""Recurrence, learning-progress and one-off importance policy comparison.

Token-only simulation for `ch-6w4.3`. Equal explicit memory budgets are used
across policies. Mixture-side prediction error comes from the online order-1
predictor; importance exists only through an explicit external feedback bit
supplied for declared important events, which only the importance policy reads.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from chuff_mpu.context_replication import build_training, make_predictor


SCHEMA = "chuff.importance-policy.v1"
CONDITIONS = ("unchanged", "recurring_useful", "recurring_nuisance",
              "random_distractors", "one_off_foreground")
POLICIES = ("recurrence", "learning_progress", "learning_progress_importance")
KNOWN_TOKENS = (0, 1, 2)
NOVEL_TOKEN = 3
SOURCES = (
    "python/src/chuff_mpu/sim/importance_policy_experiment.py",
    "python/src/chuff_mpu/context_prediction.py",
    "python/src/chuff_mpu/context_replication.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def protocol():
    return dict(schema="chuff.importance-policy-protocol.v1", task="ch-6w4.3",
        conditions=list(CONDITIONS), policies=list(POLICIES),
        development_seeds=[7400, 7401],
        evaluation_seeds=list(range(7500, 7510)),
        frozen_before_evaluation=True, steps=128,
        known_tokens=list(KNOWN_TOKENS), novel_token=NOVEL_TOKEN,
        event_slots=list(range(20, 116, 12)), event_block_length=4,
        random_change_start=48, random_change_stop=80,
        scenario_namespace=911,
        budgets=dict(permanent_prototypes=4, pending_entries=8,
                     pending_ttl_steps=16, response_buffer_entries=4,
                     response_ttl_steps=3),
        learning_progress=dict(sightings=3, density_window=8,
                               min_window_density=.45,
                               min_nll_improvement=.25, max_recent_nll=.6,
                               predictor="online_order1 continuation trained on A/B prototype tables"),
        importance="Explicit external feedback bit supplied one step after declared important-event onsets: recurring_useful slots+1 and one_off_foreground step49. Only learning_progress_importance reads it; recurrence and learning_progress ignore it. Feedback triggers bounded short-term immediate response (TTL3, capacity4) and never bypasses permanent-admission requirements. No tonality or prediction error is assumed to equal human value.",
        memory="Permanent prototypes, pending entries and one-off response entries are equal explicit slots, not total RAM; feedback is the only supplied relevance signal.",
        metrics=["Permanent novel admissions", "False admissions", "Repeat recognition after admission",
                 "Unresolved coverage", "Immediate attention and feedback response latency",
                 "Separate immediate response versus permanent memory"],
        scope="Synthetic token/event policy comparison; no audio, semantic-relevance or deployed learner change",
        limitations=["Single reserved novel symbol (alphabet 4)",
                     "Operational recurring nuisance is stochastic/unpredictable recurring symbols, not semantic nuisance annotation",
                     "Recurring useful and one-off importance events use supplied external feedback; mixture-only baselines do not receive it",
                     "Random distractors are IID uniform over four tokens in the declared middle phase"])


def _monitor_plan():
    return dict(training_seeds=[3100, 3101], training_length=600, training_noise=.02,
                namespace=811, patterns=dict(A=[0, 1, 2], B=[0, 2, 1]),
                settings=dict(update_rate=.15, probability_floor=.001,
                              context_window=8, context_confidence=.9,
                              bank2_prior=[.5, .5], bank3_prior=[.49, .49, .02]))


def scenario(seed, condition, plan):
    if condition not in CONDITIONS:
        raise ValueError("unknown condition")
    tokens = [step % 3 for step in range(plan["steps"])]
    feedback = [False] * plan["steps"]
    rng = np.random.default_rng(np.random.SeedSequence([seed, plan["scenario_namespace"]]))
    block = plan["event_block_length"]
    if condition == "recurring_useful":
        for slot in plan["event_slots"]:
            for offset in range(block):
                tokens[slot + offset] = NOVEL_TOKEN
            feedback[slot + 1] = True
    elif condition == "recurring_nuisance":
        for slot in plan["event_slots"]:
            for offset in range(block):
                tokens[slot + offset] = int(rng.choice([0, NOVEL_TOKEN]))
    elif condition == "random_distractors":
        for step in range(plan["random_change_start"], plan["random_change_stop"]):
            tokens[step] = int(rng.integers(0, 4))
    elif condition == "one_off_foreground":
        tokens[48] = NOVEL_TOKEN
        feedback[49] = True
    return tokens, feedback


class ImportantPolicy:
    def __init__(self, policy, plan):
        if policy not in POLICIES:
            raise ValueError("unknown policy")
        self.policy = policy
        self.plan = plan
        self.permanent = set(KNOWN_TOKENS)
        self.pending = {}
        self.observation_history = []
        self.previous_token = None
        self.response_buffer = []
        self.feedback_seen = None
        self.feedback_response_seen = None
        self.uses_feedback = policy == "learning_progress_importance"

    def observe(self, step, token, nll, feedback):
        budgets = self.plan["budgets"]
        if self.uses_feedback:
            self.response_buffer = [entry for entry in self.response_buffer
                                    if step - entry["step"] <= budgets["response_ttl_steps"]]
        else:
            self.response_buffer = []
        external_feedback = bool(feedback) if self.uses_feedback else False
        self.observation_history.append(token)
        run_start = token != self.previous_token
        admitted = False
        unresolved = False
        mismatch = token not in self.permanent
        feedback_response = False
        immediate_attention = mismatch
        if external_feedback:
            if self.feedback_seen is None:
                self.feedback_seen = step
            if len(self.response_buffer) < budgets["response_buffer_entries"]:
                self.response_buffer.append(dict(token=token, step=step))
            if self.feedback_response_seen is None:
                self.feedback_response_seen = step
            feedback_response = True
        if mismatch:
            token = int(token)
            self.pending = {key: value for key, value in self.pending.items()
                            if step - value["last"] <= budgets["pending_ttl_steps"]}
            entry = self.pending.get(token)
            if entry is None:
                if len(self.pending) < budgets["pending_entries"]:
                    entry = dict(sightings=0, errors=[], last=step, first=step)
                    self.pending[token] = entry
                else:
                    entry = None
            if entry is not None:
                if run_start:
                    entry["sightings"] += 1
                entry["errors"].append(float(nll))
                entry["last"] = step
                can_admit = False
                if self.policy == "recurrence":
                    can_admit = entry["sightings"] >= 2
                else:
                    progress = self.plan["learning_progress"]
                    unresolved = True
                    if entry["sightings"] >= progress["sightings"]:
                        window = self.observation_history[-progress["density_window"]:]
                        density = sum(value == token for value in window) / max(1, len(window))
                        if len(entry["errors"]) >= 2 and density >= progress["min_window_density"]:
                            early = float(np.mean(entry["errors"][:2]))
                            late = float(np.mean(entry["errors"][-2:]))
                            if (early - late >= progress["min_nll_improvement"]
                                    and late <= progress["max_recent_nll"]):
                                can_admit = True
                if can_admit and len(self.permanent) < budgets["permanent_prototypes"]:
                    self.permanent.add(token)
                    self.pending.pop(token, None)
                    admitted = True
                    unresolved = False
        recognized = bool(token in self.permanent and not admitted)
        active = bool(self.response_buffer)
        row = dict(step=step, token=int(token), feedback=bool(feedback),
                   effective_feedback=external_feedback, nll=float(nll),
                   mismatch=bool(mismatch), admitted=bool(admitted),
                   unresolved=bool(unresolved), recognized=bool(recognized),
                   immediate_attention=bool(immediate_attention),
                   feedback_response=bool(feedback_response),
                   response_active=bool(active),
                   response_buffer_size=len(self.response_buffer),
                   permanent=list(sorted(self.permanent)),
                   pending=list(sorted(self.pending)))
        self.previous_token = int(token)
        return row


def run_stream(seed, condition, policy, plan, training):
    tokens, feedback = scenario(seed, condition, plan)
    model = make_predictor("online_order1", training, plan["_settings"])
    actor = ImportantPolicy(policy, plan)
    rows = []
    for step, (token, bit) in enumerate(zip(tokens, feedback)):
        result = model.observe(token)
        row = actor.observe(step, token, result["nll"], bit)
        rows.append(dict(seed=seed, condition=condition, policy=policy, **row))
    return rows


def summarize_rows(rows):
    seed, condition, policy = rows[0]["seed"], rows[0]["condition"], rows[0]["policy"]
    novel = [row for row in rows if row["token"] == NOVEL_TOKEN]
    mismatches = [row for row in novel if row["mismatch"]]
    admitted = [row for row in rows if row["admitted"]]
    first_admission = admitted[0]["step"] if admitted else None
    later = [row for row in novel if first_admission is not None and row["step"] > first_admission]
    recognized_later = [row for row in later if row["recognized"]]
    unresolved_mismatches = [row for row in mismatches if row["unresolved"]]
    feedback_steps = [row["step"] for row in rows if row["feedback"]]
    response_steps = [row["step"] for row in rows if row["feedback_response"]]
    immediate = [row for row in rows if row["immediate_attention"]]
    permanent_admissions = len(admitted)
    false_admissions = 0
    if condition != "recurring_useful":
        false_admissions = permanent_admissions
    return dict(seed=seed, condition=condition, policy=policy,
        novel_observations=len(novel), mismatch_observations=len(mismatches),
        permanent_admissions=permanent_admissions,
        false_admissions=false_admissions,
        unresolved_coverage=(len(unresolved_mismatches) / len(mismatches) if mismatches else None),
        repeat_recognition_rate=(len(recognized_later) / len(later) if later else None),
        recognition_risk=((len(recognized_later) / len(later))
                          if later and condition != "recurring_useful" else 0.0),
        post_admission_novel_observations=len(later),
        immediate_attention_observations=len(immediate),
        feedback_response_count=sum(row["feedback_response"] for row in rows),
        feedback_response_latency=(None if not feedback_steps or not response_steps
                                   else response_steps[0] - feedback_steps[0] + 1),
        immediate_without_memory=(bool(response_steps) and permanent_admissions == 0),
        final_permanent=list(rows[-1]["permanent"]))


def _estimate(values):
    values = np.array([value for value in values if value is not None], dtype=float)
    if not len(values):
        return None
    draws = np.random.default_rng(731).integers(0, len(values), (10000, len(values)))
    return dict(mean=float(values.mean()), paired_seeds=len(values),
        bootstrap_95=np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist())


def analysis(summaries):
    seeds = sorted({row["seed"] for row in summaries})
    indexed = {(row["condition"], row["policy"], row["seed"]): row for row in summaries}
    expected = {(condition, policy, seed) for condition in CONDITIONS
                for policy in POLICIES for seed in seeds}
    if len(indexed) != len(summaries) or set(indexed) != expected:
        raise ValueError("incomplete importance policy matrix")
    metrics = ("permanent_admissions", "false_admissions", "unresolved_coverage",
               "repeat_recognition_rate", "recognition_risk",
               "immediate_attention_observations", "feedback_response_count",
               "feedback_response_latency", "immediate_without_memory")
    report = dict(schema="chuff.importance-policy-report.v1",
        uncertainty="Paired seed bootstrap over evaluation seeds, 10,000 draws; conditional on synthetic schedules",
        conditions={})
    for condition in CONDITIONS:
        item = {}
        for policy in POLICIES:
            runs = [indexed[condition, policy, seed] for seed in seeds]
            item[policy] = {metric: _estimate([run[metric] for run in runs]) for metric in metrics}
        report["conditions"][condition] = item
    return report


def markdown(report):
    lines = ["# Recurrence, learning-progress and one-off importance policies", "",
             "Token simulation; external feedback is read only by learning_progress_importance.", "",
             "| Condition | Policy | Permanent admissions | False admissions | Repeat recognition | Unresolved coverage | Feedback response count | Feedback latency | Immediate attention |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(value):
        return "—" if value is None else f"{value['mean']:.2f}"
    for condition, item in report["conditions"].items():
        for policy in POLICIES:
            m = item[policy]
            lines.append(f"| {condition} | {policy} | {fmt(m['permanent_admissions'])} | "
                f"{fmt(m['false_admissions'])} | {fmt(m['repeat_recognition_rate'])} | "
                f"{fmt(m['unresolved_coverage'])} | {fmt(m['feedback_response_count'])} | "
                f"{fmt(m['feedback_response_latency'])} | {fmt(m['immediate_attention_observations'])} |")
    lines.extend(["", report["uncertainty"], ""])
    return "\n".join(lines)


def build(plan_path, output):
    plan = json.loads(Path(plan_path).read_text())
    if plan != protocol():
        raise ValueError("protocol differs from runner")
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[4]
    manifest = dict(schema="chuff.importance-policy-archive.v1", source_sha256={},
        input_sha256={}, output_sha256={}, seeds=plan["evaluation_seeds"],
        conditions=list(CONDITIONS), policies=list(POLICIES))
    for name in SOURCES:
        content = (root / name).read_bytes()
        destination = output / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        manifest["source_sha256"][name] = digest(content)
    destination = output / "input/protocol.json"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(Path(plan_path).read_bytes())
    manifest["input_sha256"]["input/protocol.json"] = digest(destination.read_bytes())
    monitor = _monitor_plan()
    training = build_training(monitor)
    internal = dict(plan, _settings=monitor["settings"])
    summaries = []
    with gzip.open(output / "observations.jsonl.gz", "wt", encoding="utf-8") as stream:
        for condition in plan["conditions"]:
            for policy in plan["policies"]:
                for seed in plan["evaluation_seeds"]:
                    rows = run_stream(seed, condition, policy, internal, training)
                    summaries.append(summarize_rows(rows))
                    for row in rows:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                    print(f"{condition}/{policy} seed={seed}", flush=True)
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
    assert manifest["schema"] == "chuff.importance-policy-archive.v1"
    for name, expected in manifest["source_sha256"].items():
        assert digest((folder / "source" / name).read_bytes()) == expected, name
    for group in ("input_sha256", "output_sha256"):
        for name, expected in manifest[group].items():
            assert digest((folder / name).read_bytes()) == expected, name
    summaries = load("summary.json")
    assert len(summaries) == (len(manifest["conditions"]) * len(manifest["policies"])
                              * len(manifest["seeds"]))
    report = analysis(summaries)
    assert report == load("report.json")
    assert markdown(report) == (folder / "report.md").read_text()
    groups = defaultdict(list)
    with gzip.open(folder / "observations.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    for row in rows:
        groups[(row["condition"], row["policy"], row["seed"])].append(row)
    for summary in summaries:
        recomputed = summarize_rows(groups[summary["condition"], summary["policy"], summary["seed"]])
        assert recomputed == summary
    print(f"{len(rows)} observations: hashes, summaries, row-derived metrics and paired report verified")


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
