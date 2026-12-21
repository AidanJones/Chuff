"""Development-only context-inference pilot with explicit token observations."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from chuff_mpu.context_prediction import ALPHABET, MODES, TokenPredictor, fit


CASES = ("unchanged", "known_context", "new_symbol", "unsupported_rule", "stochastic", "one_off")
PATTERNS = dict(A=(0, 1, 2), B=(0, 2, 1), new_symbol=(0, 1, 3), unsupported_rule=(0, 1, 2, 0, 2, 1))
SOURCE_FILES = ("python/src/chuff_mpu/context_prediction.py", "python/src/chuff_mpu/sim/context_experiment.py",
                "python/src/chuff_mpu/sim/audit_context.py", "python/pyproject.toml", "python/uv.lock")


def digest(content):
    return hashlib.sha256(content).hexdigest()


def protocol():
    return dict(schema="chuff.context-token-protocol.v1", phase="development-only",
        scope="Token prediction; no waveform recognition, memory-admission, semantic-importance or causal-discovery claim",
        cases=list(CASES), noise_probabilities=[0., .02], phase_length=96, score_start=2,
        training_seeds=[3100, 3101], training_length=6000, training_noise=.02,
        development_seeds=list(range(3300, 3310)), reserved_seeds=list(range(3400, 3430)),
        namespace=811, alphabet=ALPHABET, settings=dict(context_window=8, context_confidence=.9,
            update_rate=.15, probability_floor=.001, bank2_prior=[.5, .5], bank3_prior=[.49, .49, .02]),
        context_confirmation_windows=3,
        recovery=dict(window=12, consecutive_windows=2, excess_nll=.1),
        bootstrap=dict(seed=1803, draws=10000),
        limitations=["Reserved symbol slot is preallocated, not open-ended class creation",
            "Unexplained is a model-relative rejection state, not a diagnosis of stochasticity or structural novelty",
            "Order-two table uses 64 probability cells versus 16 for order one; not an equal-memory comparison",
            "Noisy view corrupts token observations; it is not acoustic noise or an audio frontend",
            "New seeds do not make an observed rule family held out"])


def noisy_tokens(latent, seed, probability, namespace):
    rng = np.random.default_rng(np.random.SeedSequence([seed, namespace, 1]))
    corrupted = rng.random(len(latent)) < probability
    alternatives = rng.integers(0, 3, len(latent))
    return np.where(corrupted, alternatives, latent).astype(int), corrupted


def training_data(plan):
    sequences = []
    for name, seed in zip(("A", "B"), plan["training_seeds"]):
        pattern = PATTERNS[name]
        latent = np.array([pattern[t % len(pattern)] for t in range(plan["training_length"])])
        values, _ = noisy_tokens(latent, seed, plan["training_noise"], plan["namespace"])
        sequences.append(values.tolist())
    floor = plan["settings"]["probability_floor"]
    return dict(A=fit(sequences[0], 1, floor), B=fit(sequences[1], 1, floor),
                order2=fit(sequences[0], 2, floor), seen=sorted(set(sequences[0]+sequences[1])))


def scenario(seed, case, noise, plan):
    length = plan["phase_length"]
    latent = np.resize(np.array(PATTERNS["A"]), 3*length)
    if case in ("known_context", "new_symbol", "unsupported_rule"):
        name = "B" if case == "known_context" else case
        latent[length:2*length] = np.resize(np.array(PATTERNS[name]), length)
    elif case == "stochastic":
        rng = np.random.default_rng(np.random.SeedSequence([seed, plan["namespace"], 0]))
        latent[length:2*length] = rng.integers(0, 3, length)
    elif case == "one_off":
        latent[length+length//2] = 3
    elif case != "unchanged":
        raise ValueError("unknown scenario")
    observed, corrupted = noisy_tokens(latent, seed, noise, plan["namespace"])
    return latent, observed, corrupted


def run_stream(seed, case, noise, plan, training):
    latent, observed, corrupted = scenario(seed, case, noise, plan)
    actors = {mode: TokenPredictor(mode, training, plan["settings"]) for mode in MODES}
    for step, token in enumerate(observed):
        yield dict(seed=seed, case=case, noise=noise, step=step, phase=step//plan["phase_length"],
            latent_token=int(latent[step]), token=int(token), corruption_draw=bool(corrupted[step]),
            observation_changed=bool(token != latent[step]),
            predictions={mode: model.observe(int(token)) for mode, model in actors.items()})


def recovery_delay(losses, reference, plan):
    window = plan["recovery"]["window"]
    consecutive = plan["recovery"]["consecutive_windows"]
    span = window*consecutive
    threshold = reference+plan["recovery"]["excess_nll"]
    for stop in range(span, len(losses)+1):
        if all(np.mean(losses[stop-span+i*window:stop-span+(i+1)*window]) <= threshold for i in range(consecutive)):
            return stop  # Evidence available after this many post-change observations.
    return None


def context_delay(labels, target, run):
    consecutive = 0
    for index, label in enumerate(labels):
        consecutive = consecutive+1 if label == target else 0
        if consecutive == run:
            return index+1
    return None


def summarize(rows, plan):
    result = {}
    for mode in MODES:
        phases = []
        for phase in range(3):
            selected = [r["predictions"][mode] for r in rows if r["phase"] == phase and r["step"] >= plan["score_start"]]
            phases.append(dict(nll=float(np.mean([r["nll"] for r in selected])),
                entropy=float(np.mean([r["entropy"] for r in selected])),
                contexts=dict(Counter(r["context"] or "not_applicable" for r in selected)), windows=len(selected)))
        change = rows[0]["case"] not in ("unchanged", "one_off")
        delays, confirmations = {}, {}
        for phase in (1, 2):
            losses = [r["predictions"][mode]["nll"] for r in rows if r["phase"] == phase]
            delays[str(phase)] = recovery_delay(losses, phases[0]["nll"], plan) if change else None
            target = "B" if phase == 1 and rows[0]["case"] == "known_context" else "A" if phase == 2 and change else None
            labels = [r["predictions"][mode]["context"] for r in rows if r["phase"] == phase]
            applicable = mode.startswith("bank") and target is not None
            confirmations[str(phase)] = dict(target=target if applicable else None,
                observations=context_delay(labels, target, plan["context_confirmation_windows"]) if applicable else None)
        result[mode] = dict(phases=phases, recovery_observations=delays,
            known_context_confirmation=confirmations,
            first_seen_steps=[r["step"] for r in rows if r["predictions"][mode]["first_seen"]],
            return_minus_initial_nll=phases[2]["nll"]-phases[0]["nll"])
    return dict(seed=rows[0]["seed"], case=rows[0]["case"], noise=rows[0]["noise"], modes=result)


def aggregate(summaries, plan):
    seeds = plan["development_seeds"]
    indexed = {(r["case"], r["noise"], r["seed"]): r for r in summaries}
    expected = {(case, noise, seed) for case in plan["cases"] for noise in plan["noise_probabilities"] for seed in seeds}
    if len(indexed) != len(summaries) or set(indexed) != expected:
        raise ValueError("incomplete or duplicate pilot matrix")
    draws = np.random.default_rng(plan["bootstrap"]["seed"]).integers(0, len(seeds), (plan["bootstrap"]["draws"], len(seeds)))
    def estimate(values):
        values = np.asarray(values, dtype=float)
        return dict(mean=float(values.mean()), bootstrap_95=np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist())
    reports = []
    for noise in plan["noise_probabilities"]:
        for case in plan["cases"]:
            streams = [indexed[case, noise, seed] for seed in seeds]
            modes = {}
            for mode in MODES:
                items = [r["modes"][mode] for r in streams]
                phases = []
                for phase in range(3):
                    phase_items = [r["phases"][phase] for r in items]
                    phases.append(dict(nll=estimate([r["nll"] for r in phase_items]),
                        entropy=estimate([r["entropy"] for r in phase_items]),
                        unexplained_fraction=estimate([r["contexts"].get("unexplained", 0)/r["windows"] for r in phase_items]),
                        uncertain_fraction=estimate([r["contexts"].get("uncertain", 0)/r["windows"] for r in phase_items])))
                recovery, confirmations = {}, {}
                for phase in ("1", "2"):
                    values = [r["recovery_observations"][phase] for r in items]
                    defined = [v for v in values if v is not None]
                    recovery[phase] = dict(per_seed=values, resolved=len(defined), total=len(values),
                        median_resolved=float(np.median(defined)) if defined else None,
                        applicable=case not in ("unchanged", "one_off"))
                    values = [r["known_context_confirmation"][phase]["observations"] for r in items]
                    defined = [v for v in values if v is not None]
                    confirmations[phase] = dict(per_seed=values, resolved=len(defined), total=len(values),
                        median_resolved=float(np.median(defined)) if defined else None,
                        target=items[0]["known_context_confirmation"][phase]["target"])
                modes[mode] = dict(phases=phases, recovery=recovery, known_context_confirmation=confirmations,
                    return_minus_initial_nll=estimate([r["return_minus_initial_nll"] for r in items]))
            difference = [r["modes"]["online_order2"]["phases"][1]["nll"]-r["modes"]["online_order1"]["phases"][1]["nll"] for r in streams]
            reports.append(dict(case=case, noise=noise, modes=modes, order2_minus_order1_middle_nll=estimate(difference)))
    return dict(schema="chuff.context-token-report.v1", phase=plan["phase"], conditions=reports,
        uncertainty="Paired seed bootstrap, conditional on fixed token rules; clean deterministic conditions can have degenerate intervals",
        recovery="First confirmation from two consecutive 12-observation windows within initial mean NLL + 0.1; null means censored, or inapplicable as flagged")


def markdown(report):
    lines = ["# Context-inference token pilot", "", "Development observations only. Lower prequential NLL is better; no audio or semantic relevance is tested.", "",
        "| Case | Corruption probability | Frozen | Online order 1 | Online order 2 | Two-model bank | Bank with unexplained | Unexplained middle % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["conditions"]:
        scores = [f"{row['modes'][mode]['phases'][1]['nll']['mean']:.3f}" for mode in MODES]
        unexplained = row["modes"]["bank3"]["phases"][1]["unexplained_fraction"]["mean"]
        lines.append(f"| {row['case']} | {row['noise']:.2f} | "+" | ".join(scores)+f" | {100*unexplained:.1f} |")
    return "\n".join(lines+["", report["uncertainty"], "", report["recovery"], ""])


def build(plan_path, output):
    plan = json.loads(plan_path.read_text())
    if plan != protocol():
        raise ValueError("protocol differs from this development runner; version changes explicitly")
    training = training_data(plan)
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[4]
    manifest = dict(schema="chuff.context-token-archive.v1", phase=plan["phase"], source_sha256={}, input_sha256={}, output_sha256={},
        dependencies=dict(python=platform.python_version(), numpy=np.__version__), streams=0, observations=0, predictions=0,
        storage_cells=dict(frozen=16, online_order1=16, online_order2=64, bank2=32, bank3=48),
        context_window_loglikelihood_cells=dict(bank2=16, bank3=24))
    for name in SOURCE_FILES:
        content = (root/name).read_bytes()
        destination = output/"source"/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        manifest["source_sha256"][name] = digest(content)
    destination = output/"input/protocol.json"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(plan_path.read_bytes())
    manifest["input_sha256"]["input/protocol.json"] = digest(destination.read_bytes())
    summaries = []
    with gzip.open(output/"observations.jsonl.gz", "wt", encoding="utf-8") as stream:
        for noise in plan["noise_probabilities"]:
            for case in plan["cases"]:
                for seed in plan["development_seeds"]:
                    rows = list(run_stream(seed, case, noise, plan, training))
                    for row in rows:
                        stream.write(json.dumps(row, allow_nan=False)+"\n")
                    summaries.append(summarize(rows, plan))
                    manifest["streams"] += 1
                    manifest["observations"] += len(rows)
                    manifest["predictions"] += len(rows)*len(MODES)
                print(f"{case} corruption={noise}: {len(plan['development_seeds'])} streams", flush=True)
    report = aggregate(summaries, plan)
    for name, value in (("summary.json", summaries), ("report.json", report)):
        (output/name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    (output/"report.md").write_text(markdown(report), encoding="utf-8")
    for name in ("observations.jsonl.gz", "summary.json", "report.json", "report.md"):
        manifest["output_sha256"][name] = digest((output/name).read_bytes())
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.protocol, args.output)


if __name__ == "__main__":
    main()
