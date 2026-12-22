"""Temporal and action-conditioned prediction versus dream interpolation.

Token-level simulation only. Actions are owned calls; their partner responses
arrive after a fixed delay and overwrite the exogenous token on the due step.
The temporal predictor schema uses only its own past observations/actions.
The legacy dream/mood implementation is untouched.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from chuff_mpu.dream import surprise_score


SCHEMA = "chuff.temporal-action-predictor.v1"
CONDITIONS = ("stable", "response_change", "nuisance")
PREDICTORS = ("dream_interpolation", "temporal_passive", "temporal_action")
STEPS = 96
CHANGE_STEP = 48
DELAY = 2
MEMORY_BUDGET = 32
SOURCE_FILES = (
    "python/src/chuff_mpu/temporal_action_prediction.py",
    "python/src/chuff_mpu/dream.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


@dataclass(frozen=True)
class TemporalConfig:
    tokens: int = 3
    delay: int = DELAY
    update_rate: float = .20
    prior_floor: float = .02
    memory_budget: int = MEMORY_BUDGET


def _smoothed_row(tokens, prior_floor):
    return np.full(tokens, prior_floor / tokens, dtype=float) + (1 - prior_floor) / tokens


class DreamInterpolationPredictor:
    """Bounded random-pair interpolation of stored one-hot observations."""

    mode = "dream_interpolation"

    def __init__(self, seed, config):
        self.config = config
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 901]))
        self.store = []
        self.tokens = config.tokens

    def _predict(self):
        if len(self.store) < 2:
            return np.full(self.tokens, 1 / self.tokens)
        first, second = self.rng.choice(len(self.store), size=2, replace=False)
        weight = float(self.rng.uniform(.25, .75))
        return weight * self.store[int(first)] + (1 - weight) * self.store[int(second)]

    def observe(self, token, action=None):
        prediction = self._predict()
        p = np.maximum(prediction, self.config.prior_floor / self.tokens)
        p = p / p.sum()
        loss = float(-np.log(max(p[token], 1e-12)))
        onehot = np.eye(self.tokens)[token]
        brier = float(np.sum((p - onehot) ** 2))
        cosine = float(surprise_score(onehot, p))
        self.store.append(onehot.copy())
        if len(self.store) > self.config.memory_budget:
            self.store.pop(0)
        return dict(probabilities=p.tolist(), nll=loss, brier=brier,
                    cosine_surprise=cosine, prediction=prediction.tolist(),
                    action_used=False)


class TemporalPredictor:
    """Bounded temporal transition tables, optionally conditioned on own actions."""

    def __init__(self, mode, seed, config):
        if mode not in ("temporal_passive", "temporal_action"):
            raise ValueError("unknown temporal mode")
        self.mode = mode
        self.config = config
        self.tokens = config.tokens
        self.exogenous = np.tile(_smoothed_row(self.tokens, config.prior_floor),
                                 (self.tokens, 1))
        self.response = np.tile(_smoothed_row(self.tokens, config.prior_floor),
                                (self.tokens, 1))
        self.last_exogenous = None
        self.action_history = []
        self.steps = 0

    def _row(self, table, index):
        p = np.maximum(table[index], 1e-12)
        return p / p.sum()

    def _update(self, table, index, token):
        rate = self.config.update_rate
        row = (1 - rate) * table[index]
        row[token] += rate
        row /= row.sum()
        table[index] = row

    def observe(self, token, action=None):
        response_due = None
        if self.mode == "temporal_action" and len(self.action_history) >= self.config.delay:
            response_due = self.action_history[-self.config.delay]
        if self.mode == "temporal_action" and response_due is not None:
            probabilities = self._row(self.response, response_due)
            source = "response"
        else:
            index = 0 if self.last_exogenous is None else self.last_exogenous
            probabilities = self._row(self.exogenous, index)
            source = "exogenous"
        p = np.maximum(probabilities, 1e-12)
        p = p / p.sum()
        loss = float(-np.log(max(p[token], 1e-12)))
        onehot = np.eye(self.tokens)[token]
        brier = float(np.sum((p - onehot) ** 2))
        cosine = float(surprise_score(onehot, p))
        if self.mode == "temporal_passive":
            if self.last_exogenous is not None:
                self._update(self.exogenous, self.last_exogenous, token)
            self.last_exogenous = token
        elif source == "response":
            self._update(self.response, response_due, token)
        else:
            if self.last_exogenous is not None:
                self._update(self.exogenous, self.last_exogenous, token)
            self.last_exogenous = token
        self.action_history.append(action)
        if len(self.action_history) > self.config.delay:
            self.action_history.pop(0)
        self.steps += 1
        return dict(probabilities=p.tolist(), nll=loss, brier=brier,
                    cosine_surprise=cosine, prediction=probabilities.tolist(),
                    action_used=bool(response_due is not None),
                    source=source)


def simulate(seed, condition, plan=None):
    """Generate deterministic exogenous tokens, actions and observed tokens."""
    plan = plan or protocol()
    rng = np.random.default_rng(np.random.SeedSequence([seed, 902]))
    response_rule = {0: 1, 1: 2, 2: 0}
    changed_rule = {0: 2, 1: 0, 2: 1}
    tokens = []
    exogenous = []
    previous = 0
    noise = .05
    for step in range(plan["steps"]):
        if condition == "response_change" and step >= plan["change_step"]:
            rule = changed_rule
        else:
            rule = response_rule
        if condition == "nuisance" and step >= plan["change_step"]:
            noise = .35
        if step == 0:
            token = 0
        else:
            if rng.random() < noise:
                token = int(rng.integers(0, plan["tokens"]))
            else:
                token = (previous + 1) % plan["tokens"]
        exogenous.append(token)
        previous = token
        action_at_step = plan["actions"][step]
        due_action = None
        if step >= plan["delay"]:
            source = plan["actions"][step - plan["delay"]]
            if source is not None:
                due_action = source
        observed = rule[due_action] if due_action is not None else token
        tokens.append(dict(step=step, exogenous=token, observation=observed,
                           action=action_at_step, due_action=due_action,
                           response_rule=({str(key): value for key, value in rule.items()}
                                          if due_action is not None else None)))
    return tokens


def action_schedule(steps, delay):
    actions = [None] * steps
    index = 0
    for step in range(1, steps - delay, 4):
        actions[step] = index % 3
        index += 1
    return actions


def protocol():
    actions = action_schedule(STEPS, DELAY)
    return dict(schema="chuff.temporal-action-protocol.v1",
        task="ch-6w4.3.1.5", conditions=list(CONDITIONS), predictors=list(PREDICTORS),
        development_seeds=[5100, 5101], evaluation_seeds=list(range(5200, 5210)),
        steps=STEPS, tokens=3, change_step=CHANGE_STEP, delay=DELAY,
        actions=actions, action_note="Owned calls at steps 1,5,9,... cycling 0,1,2; response due after delay2; action at step t does not affect step t observation",
        rules=dict(stable={"0": 1, "1": 2, "2": 0}, changed={"0": 2, "1": 0, "2": 1}),
        noise_probabilities=dict(stable=.05, response_change=.05, nuisance_before=.05, nuisance_after=.35),
        predictor_config=asdict(TemporalConfig()),
        memory_budget_records=dict(dream_interpolation="up to 32 stored 3-vector one-hot observations",
                                   temporal_passive="exogenous 3x3 transition table = 9 cells plus last token",
                                   temporal_action="exogenous 3x3 + response 3x3 tables = 18 cells plus delay-2 action history"),
        metrics=dict(prequential="mean NLL and Brier; cosine surprise",
                     learning_progress="mean NLL steps 8-23 minus mean NLL steps 24-47 (positive = improvement before change)",
                     nuisance_sensitivity="mean NLL steps 56-95 minus mean NLL steps 24-47"),
        scope="Synthetic token/action diagnostic only; no audio, semantic relevance, mood/dream default change or causal claim",
        limitations=["Token observations and action schedules are synthetic",
                     "Partner response overwrites exogenous token when due",
                     "Equal record budgets are explicit representation counts, not total RAM",
                     "No semantic importance or physical audio validation"])


def run_stream(seed, condition, plan):
    stream = simulate(seed, condition, plan)
    actors = {}
    for predictor in plan["predictors"]:
        if predictor == "dream_interpolation":
            actors[predictor] = DreamInterpolationPredictor(seed, TemporalConfig(
                tokens=plan["tokens"], delay=plan["delay"]))
        else:
            actors[predictor] = TemporalPredictor(predictor, seed, TemporalConfig(
                tokens=plan["tokens"], delay=plan["delay"]))
    for item in stream:
        predictions = {}
        for name, actor in actors.items():
            result = actor.observe(item["observation"], item["action"])
            predictions[name] = result
        yield dict(item, seed=seed, condition=condition, predictions=predictions)


def summarize(rows, plan):
    steps = plan["steps"]
    change = plan["change_step"]
    summary = dict(seed=rows[0]["seed"], condition=rows[0]["condition"], predictors={})
    for mode in plan["predictors"]:
        selected = [row["predictions"][mode] for row in rows]
        nll = [item["nll"] for item in selected]
        brier = [item["brier"] for item in selected]
        cos = [item["cosine_surprise"] for item in selected]
        early = float(np.mean(nll[8:24]))
        late = float(np.mean(nll[24:change]))
        after = float(np.mean(nll[change + 8:steps]))
        response_steps = [index for index, row in enumerate(rows)
                          if row["predictions"][mode].get("action_used")]
        summary["predictors"][mode] = dict(
            nll=float(np.mean(nll)), brier=float(np.mean(brier)),
            cosine_surprise=float(np.mean(cos)),
            learning_progress=early - late, early_nll=early, late_nll=late,
            after_nll=after, nuisance_sensitivity=after - late,
            before_change_nll=float(np.mean(nll[8:change])),
            response_nll=float(np.mean([nll[i] for i in response_steps])) if response_steps else None,
            response_steps=len(response_steps), memory_budget=plan["memory_budget_records"][mode])
    return summary


def _estimate(values, draws):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None
    return dict(mean=float(values.mean()),
                bootstrap_95=np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist())


def aggregate(summaries, plan):
    seeds = plan["evaluation_seeds"]
    indexed = {(row["condition"], row["seed"]): row for row in summaries}
    expected = {(condition, seed) for condition in plan["conditions"] for seed in seeds}
    if len(indexed) != len(summaries) or set(indexed) != expected:
        raise ValueError("incomplete action-prediction matrix")
    draws = np.random.default_rng(plan["bootstrap_seed"] if "bootstrap_seed" in plan else 1803).integers(
        0, len(seeds), (10000, len(seeds)))
    result = dict(schema="chuff.temporal-action-report.v1",
                  uncertainty="Paired seed bootstrap over 10 evaluation seeds, conditional on synthetic schedules")
    conditions = {}
    for condition in plan["conditions"]:
        runs = [indexed[condition, seed] for seed in seeds]
        item = {}
        for mode in plan["predictors"]:
            metrics = {}
            for metric in ("nll", "brier", "cosine_surprise", "learning_progress",
                           "early_nll", "late_nll", "before_change_nll", "after_nll",
                           "nuisance_sensitivity"):
                metrics[metric] = _estimate([run["predictors"][mode][metric] for run in runs], draws)
            item[mode] = dict(metrics=metrics,
                response_nll=_estimate([run["predictors"][mode]["response_nll"] for run in runs
                                        if run["predictors"][mode]["response_nll"] is not None], draws))
        contrasts = {}
        for other in ("dream_interpolation", "temporal_passive"):
            contrasts["temporal_action_minus_" + other] = {
                metric: _estimate([run["predictors"]["temporal_action"][metric]
                                   - run["predictors"][other][metric] for run in runs], draws)
                for metric in ("nll", "brier", "learning_progress", "nuisance_sensitivity")}
        item["contrasts"] = contrasts
        conditions[condition] = item
    result["conditions"] = conditions
    return result


def markdown(report):
    lines = ["# Temporal and action-conditioned prediction versus dream interpolation", "",
             "Synthetic token-only simulation; no legacy dream/mood defaults changed.", "",
             "| Condition | Predictor | Mean NLL | Brier | Learning progress | Nuisance delta |",
             "|---|---|---:|---:|---:|---:|"]
    for condition, item in report["conditions"].items():
        for mode in PREDICTORS:
            m = item[mode]["metrics"]
            lines.append(f"| {condition} | {mode} | {m['nll']['mean']:.3f} | {m['brier']['mean']:.3f} | "
                         f"{m['learning_progress']['mean']:.3f} | {m['nuisance_sensitivity']['mean']:.3f} |")
    lines.extend(["", report["uncertainty"], ""])
    return "\n".join(lines)


def build(plan_path, output):
    plan = json.loads(Path(plan_path).read_text())
    if plan != protocol():
        raise ValueError("protocol differs from runner")
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[3]
    manifest = dict(schema="chuff.temporal-action-archive.v1", source_sha256={},
                    input_sha256={}, output_sha256={}, seeds=plan["evaluation_seeds"],
                    conditions=plan["conditions"], predictors=plan["predictors"],
                    memory_budget_records=plan["memory_budget_records"])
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
            for seed in plan["evaluation_seeds"]:
                rows = list(run_stream(seed, condition, plan))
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


def digest(content):
    return hashlib.sha256(content).hexdigest()


def audit(folder):
    folder = Path(folder)
    load = lambda name: json.loads((folder / name).read_text())
    manifest = load("manifest.json")
    assert manifest["schema"] == "chuff.temporal-action-archive.v1"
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
            for seed in plan["evaluation_seeds"]:
                rows = []
                for expected in run_stream(seed, condition, plan):
                    row = next(source)
                    assert row == expected
                    rows.append(row)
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
    print(f"{len(summaries)} streams and {len(summaries)*plan['steps']} observations exactly replayed; hashes and report verified")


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
