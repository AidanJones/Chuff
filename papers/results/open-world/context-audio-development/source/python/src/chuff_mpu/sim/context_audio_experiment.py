"""Matched context-change audio scenes comparing waveform tokens with ideal tokens.

Only the mixture waveform reaches `WaveformTokenFrontend.observe()`. Evaluator
tokens, regime labels, phase boundaries, clean stems and probes are kept out of
the waveform learner and used only for scoring or counterfactual evaluation.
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
import platform

import numpy as np

from chuff_mpu.context_audio import (WaveformTokenConfig, WaveformTokenFrontend,
                                     fit_templates)
from chuff_mpu.context_prediction import ALPHABET, row_index
from chuff_mpu.context_replication import build_training, make_predictor
from chuff_mpu.sim.context_audio_scene import (
    CASES, CHANGE_STEP, PHASE_LENGTH, SOURCE_LABELS, SOURCE_SHIFT_RANGE, TOKEN_BY_LABEL,
    WARMUP, ContextAudioScene, token_program)
from chuff_mpu.sim.context_replication_experiment import context_delay, recovery_delay
from chuff_mpu.sim.scene import SceneConfig


AUDIO_MODES = ("frozen", "online_order1", "online_order2", "bank2", "bank3", "iid_seen")
ARMS = ("oracle", "waveform")
KINDS = ("positive", "control")
SOURCE_FILES = (
    "python/src/chuff_mpu/context_audio.py",
    "python/src/chuff_mpu/context_prediction.py",
    "python/src/chuff_mpu/context_replication.py",
    "python/src/chuff_mpu/sim/context_audio_scene.py",
    "python/src/chuff_mpu/sim/context_audio_experiment.py",
    "python/src/chuff_mpu/sim/context_replication_experiment.py",
    "python/src/chuff_mpu/sim/scene.py",
    "python/src/chuff_mpu/sim/challenge_scene.py",
    "python/src/chuff_mpu/sim/varied_scene.py",
    "python/src/chuff_mpu/sim/audit_context_audio.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def protocol():
    return dict(
        schema="chuff.context-audio-protocol.v1",
        phase="development-only matched context-change audio",
        scope=("Paired complete audio scenes and oracle-token diagnostics; waveform learners "
               "receive mixture audio only; no semantic relevance, memory admission or causal claim"),
        cases=list(CASES),
        kinds=list(KINDS),
        source_labels=list(SOURCE_LABELS),
        patterns=dict(A=[0, 1, 2], B=[0, 2, 1], unsupported_rule=[0, 1, 2, 0, 2, 1]),
        warmup=WARMUP, phase_length=PHASE_LENGTH, change_step=CHANGE_STEP,
        score_start=2,
        training_seeds=[3100, 3101], training_length=6000, training_noise=.02,
        namespace=811,
        alphabet=ALPHABET,
        settings=dict(context_window=8, context_confidence=.9, update_rate=.15,
                      probability_floor=.001, bank2_prior=[.5, .5], bank3_prior=[.49, .49, .02]),
        modes=list(AUDIO_MODES),
        predictor_resources={
            "frozen": dict(probability_cells=16, training_observations=6000),
            "online_order1": dict(probability_cells=16, training_observations=6000),
            "online_order2": dict(probability_cells=64, training_observations=6000),
            "bank2": dict(probability_cells=32, training_observations=12000),
            "bank3": dict(probability_cells=48, training_observations=12000),
            "iid_seen": dict(probability_cells=4, training_observations=0),
        },
        context_window_loglikelihood_cells=dict(bank2=16, bank3=24),
        audio=dict(sample_rate=16000, duration_s=1.0, snr_db=0.0,
                   snr_reference="input active interval before room/microphone channel",
                   source_variation="per-stream held-out identity profile plus occurrence jitter",
                   background="reference coloured hum/drift before change; varied colour/fan/level after",
                   channel="reference room/microphone before change; independent room/microphone after",
                   source_change="source pitch shifted outside training identity range plus harmonic change",
                   source_shift_range=list(SOURCE_SHIFT_RANGE),
                   control="matched no-target background-only stream for every case and seed"),
        training=dict(source_seeds=list(range(3200, 3208)),
                      environment_base=150000,
                      identity_set="train", identity_count=8),
        evaluation=dict(seeds=list(range(3500, 3510)),
                        environment_base=200000,
                        identity_set="evaluation", identity_count=6),
        frontend=asdict(WaveformTokenConfig()),
        bootstrap=dict(seed=1803, draws=10000),
        recovery=dict(window=12, consecutive_windows=2, excess_nll=.1),
        context_confirmation_windows=3,
        uncertainty=("Seed bootstrap conditional on fixed procedural source synthesis; audio noise "
                     "and channel vary by environment seed; paired differences use identical seeds"),
        limitations=[
            "Procedural sources are designed audio stimuli, not recorded natural calls or calibrated room acoustics",
            "Training/evaluation source identities are disjoint profiles, but categories remain the same designed three classes",
            "Waveform tokens use a fixed template frontend; abstentions leave the context predictor unchanged",
            "Unexplained/uncertain are model-relative labels; no semantic importance or open-ended discovery is tested",
            "Development seeds are observed design evidence, not a frozen reserved evaluation",
            "Energy/token accuracy does not establish causal source attribution; source-deletion probes are evaluator-only",
        ],
    )


def _event_index(step, plan):
    return step - plan["warmup"]


def scene_settings(plan, kind):
    return SceneConfig(rounds=plan["warmup"] + 3 * plan["phase_length"],
                       duration_s=1.0, warmup=plan["warmup"], collect_stems=True,
                       snr_db=plan["audio"]["snr_db"], background_change=False,
                       nuisance_probability=0.0,
                       event_probability=1.0 if kind == "positive" else 0.0)


def evaluation_identity_index(plan, seed):
    start = plan["evaluation"]["seeds"][0]
    return (seed - start) % plan["evaluation"]["identity_count"]


def make_scene(plan, seed, case, kind, *, phase="evaluation"):
    if phase == "evaluation":
        environment_seed = plan["evaluation"]["environment_base"] + seed
        profile_set = plan["evaluation"]["identity_set"]
        identity_index = evaluation_identity_index(plan, seed)
    else:
        raise ValueError("scene maker handles evaluation streams")
    return ContextAudioScene(seed, scene_settings(plan, kind), environment_seed=environment_seed,
                             case=case, namespace=plan["namespace"], control=kind == "control",
                             profile_set=profile_set, identity_index=identity_index,
                             warmup=plan["warmup"], phase_length=plan["phase_length"])


def train_templates(plan):
    """Fit waveform templates from mixture-only training streams with labels used only for fitting."""
    config = WaveformTokenConfig(**plan["frontend"])
    vectors = {0: [], 1: [], 2: []}
    for index, seed in enumerate(plan["training"]["source_seeds"]):
        identity_index = index % plan["training"]["identity_count"]
        environment_seed = plan["training"]["environment_base"] + index
        scene = ContextAudioScene(
            seed, scene_settings(plan, "positive"), environment_seed=environment_seed,
            case="unchanged", namespace=plan["namespace"], control=False,
            profile_set=plan["training"]["identity_set"], identity_index=identity_index,
            warmup=plan["warmup"], phase_length=plan["phase_length"])
        frontend = WaveformTokenFrontend(config)
        for frame in scene:
            observation = frontend.observe(frame.audio)
            if frame.label is not None and observation.embedding is not None:
                vectors[TOKEN_BY_LABEL[frame.label]].append(observation.embedding)
    templates = fit_templates(vectors)
    stats = {str(token): len(items) for token, items in vectors.items()}
    similarity = {}
    for token in range(3):
        values = np.asarray(vectors[token]) @ templates[token]
        similarity[str(token)] = dict(mean=float(values.mean()), min=float(values.min()),
                                      max=float(values.max()))
    return templates, dict(counts=stats, training_similarity=similarity)


def _probabilities(model):
    if model.mode == "iid_seen":
        return np.asarray(model.probabilities, dtype=float).copy()
    if model.mode.startswith("bank"):
        if not model.history:
            return np.full(ALPHABET, 1 / ALPHABET)
        return model.weights @ model.bank[:, model.history[-1], :]
    if len(model.history) < model.order:
        return np.full(ALPHABET, 1 / ALPHABET)
    return model.table[row_index(model.history, model.order)].copy()


def _context_state(model):
    if not model.mode.startswith("bank"):
        return None, None
    index = int(model.weights.argmax())
    label = ("A", "B", "unexplained")[index] if model.weights[index] >= model.settings["context_confidence"] else "uncertain"
    return label, model.weights.tolist()


def _prediction_record(probabilities, truth, context, posterior):
    p = np.asarray(probabilities, dtype=float)
    onehot = np.zeros(len(p))
    onehot[int(truth)] = 1.0
    nll = float(-np.log(p[int(truth)]))
    entropy = float(-np.sum(p * np.log(p)))
    return dict(probabilities=p.tolist(), nll=nll, entropy=entropy,
                brier=float(np.sum((p - onehot) ** 2)),
                nll_minus_entropy=nll - entropy, context=context, posterior=posterior)


def run_stream(plan, training, seed, case, kind, templates=None):
    """Yield one row per scene window; only mixture audio reaches the frontend."""
    if templates is None:
        templates, _ = train_templates(plan)
    config = WaveformTokenConfig(**plan["frontend"])
    scene = make_scene(plan, seed, case, kind)
    frontend = WaveformTokenFrontend(config, templates=templates)
    predictors = {arm: {mode: make_predictor(mode, training, plan["settings"]) for mode in plan["modes"]}
                  for arm in ARMS}
    for step, frame in enumerate(scene):
        recombined = frame.background_audio + frame.source_audio
        counterfactual_sum = frame.without_current_source_audio + frame.current_source_audio
        scale = max(float(np.max(np.abs(frame.audio))), 1e-6)
        error = max(float(np.max(np.abs(frame.audio - recombined))),
                    float(np.max(np.abs(frame.audio - counterfactual_sum))))
        if error > 2e-6 * scale + 1e-8:
            raise ValueError("linear component recombination failed")
        phase = scene.phase(step)
        truth = None if frame.label is None else TOKEN_BY_LABEL[frame.label]
        if frame.label is not None and frame.source_parameters is not None:
            if int(frame.source_parameters["token"]) != truth:
                raise ValueError("source parameter token differs from frame truth")
        probe = None
        if kind == "positive" and truth is not None:
            if frame.without_current_source_audio is None:
                raise ValueError("source-deletion probe requires counterfactual waveform")
            probe_observation = deepcopy(frontend).observe(frame.without_current_source_audio)
            probe = dict(status=probe_observation.status, token=probe_observation.token,
                         similarity=probe_observation.similarity, salience=probe_observation.salience,
                         false_token=bool(probe_observation.status == "token"))
        observation = frontend.observe(frame.audio)
        row = dict(
            seed=seed, case=case, kind=kind, step=step, phase=phase,
            event_index=None if phase < 0 else _event_index(step, plan),
            truth_token=truth, truth_label=frame.label, control=kind == "control",
            active_snr_db_before_channel=frame.active_snr_db,
            post_channel_background_snr_db=frame.post_channel_background_snr_db,
            post_channel_residual_snr_db=frame.post_channel_residual_snr_db,
            background_changed=bool(scene.case in ("background_change", "joint_change") and step == scene.change_step),
            channel_changed=bool(scene.case in ("channel_change", "joint_change") and step == scene.change_step),
            source_changed=bool(scene.case in ("source_change", "joint_change") and step == scene.change_step),
            source_parameters=frame.source_parameters,
            waveform=dict(status=observation.status, token=observation.token,
                          salience=observation.salience, similarity=observation.similarity,
                          scores=observation.scores, posterior=observation.posterior),
            probe=probe, component_error=error, predictions={})
        if kind == "positive" and truth is not None and phase >= 0:
            observed_waveform_token = observation.token if observation.status == "token" else None
            for arm in ARMS:
                arm_tokens = truth if arm == "oracle" else observed_waveform_token
                predictions = {}
                for mode, model in predictors[arm].items():
                    if arm == "oracle":
                        result = model.observe(truth)
                        predictions[mode] = _prediction_record(
                            result["probabilities"], truth, result["context"], result["posterior"])
                        predictions[mode]["observed_token"] = truth
                    else:
                        probabilities = _probabilities(model)
                        if arm_tokens is None:
                            context, posterior = _context_state(model)
                        else:
                            result = model.observe(arm_tokens)
                            context, posterior = result["context"], result["posterior"]
                        record = _prediction_record(probabilities, truth, context, posterior)
                        record["observed_token"] = arm_tokens
                        predictions[mode] = record
                row["predictions"][arm] = predictions
        yield row


def summarize(rows, plan):
    case, kind, seed = rows[0]["case"], rows[0]["kind"], rows[0]["seed"]
    scored = [row for row in rows if row["phase"] >= 0 and row["event_index"] is not None
              and row["event_index"] >= plan["score_start"]]
    event_rows = [row for row in rows if row["phase"] >= 0]
    result = dict(seed=seed, case=case, kind=kind, phases={}, arms={}, waveform={}, probe={})
    phase_of_step = lambda row: row["phase"]
    # Waveform-only observation diagnostics.
    for phase in range(3):
        items = [row for row in event_rows if phase_of_step(row) == phase]
        status_counts = Counter(row["waveform"]["status"] for row in items)
        confusion = [[0] * 3 for _ in range(3)]
        correct = wrong = emitted = 0
        if kind == "positive":
            for row in items:
                truth = row["truth_token"]
                obs = row["waveform"]
                if obs["status"] == "token":
                    emitted += 1
                    confusion[truth][obs["token"]] += 1
                    if obs["token"] == truth:
                        correct += 1
                    else:
                        wrong += 1
        result["waveform"][str(phase)] = dict(
            frames=len(items), status_counts=dict(status_counts), emitted=emitted,
            correct=correct, wrong=wrong, abstained=len(items) - emitted,
            emission_rate=emitted / len(items) if items else None,
            correct_rate=correct / len(items) if items else None,
            wrong_rate=wrong / len(items) if items else None,
            abstention_rate=(len(items) - emitted) / len(items) if items else None,
            conditional_accuracy=correct / emitted if emitted else None,
            confusion=confusion,
            mean_salience=float(np.mean([row["waveform"]["salience"] for row in items])) if items else None)
        probes = [row["probe"] for row in items if row["probe"] is not None]
        result["probe"][str(phase)] = dict(
            frames=len(probes),
            false_tokens=sum(bool(p["false_token"]) for p in probes),
            emission_rate=(sum(bool(p["false_token"]) for p in probes) / len(probes)) if probes else None,
            false_token_rate=(sum(bool(p["false_token"]) for p in probes) / len(probes)) if probes else None,
            status_counts=dict(Counter(p["status"] for p in probes)))
    if kind == "control":
        return result
    # Context-predictor diagnostics per arm and mode.
    for arm in ARMS:
        arm_result = {}
        for mode in plan["modes"]:
            phases = []
            for phase in range(3):
                selected = [row["predictions"][arm][mode] for row in scored if row["phase"] == phase]
                contexts = Counter(r["context"] or "not_applicable" for r in selected)
                phases.append(dict(
                    nll=float(np.mean([r["nll"] for r in selected])) if selected else None,
                    entropy=float(np.mean([r["entropy"] for r in selected])) if selected else None,
                    brier=float(np.mean([r["brier"] for r in selected])) if selected else None,
                    nll_minus_entropy=float(np.mean([r["nll_minus_entropy"] for r in selected])) if selected else None,
                    uncertain_fraction=(contexts.get("uncertain", 0) / len(selected)) if selected else None,
                    unexplained_fraction=(contexts.get("unexplained", 0) / len(selected)) if selected else None,
                    windows=len(selected)))
            change = case != "unchanged"
            recovery, confirmations = {}, {}
            for phase in (1, 2):
                losses = [row["predictions"][arm][mode]["nll"] for row in event_rows if row["phase"] == phase]
                recovery[str(phase)] = recovery_delay(losses, phases[0]["nll"], plan) if change else None
                target = "B" if phase == 1 and case in ("known_context", "joint_change") else (
                    "A" if phase == 2 and change else None)
                labels = [row["predictions"][arm][mode]["context"] for row in event_rows
                          if row["phase"] == phase]
                applicable = mode.startswith("bank") and target is not None
                confirmations[str(phase)] = dict(
                    target=target if applicable else None,
                    observations=context_delay(labels, target, plan["context_confirmation_windows"]) if applicable else None)
            arm_result[mode] = dict(
                phases=phases, recovery_observations=recovery,
                known_context_confirmation=confirmations,
                return_minus_initial_nll=(phases[2]["nll"] - phases[0]["nll"]
                                           if phases[0]["nll"] is not None and phases[2]["nll"] is not None else None))
        result["arms"][arm] = arm_result
    return result


def _estimate(values, draws):
    values = np.asarray(values, dtype=float)
    return dict(mean=float(values.mean()),
                bootstrap_95=np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist())


def aggregate(summaries, plan):
    seeds = plan["evaluation"]["seeds"]
    indexed = {(row["case"], row["kind"], row["seed"]): row for row in summaries}
    expected = {(case, kind, seed) for case in plan["cases"] for kind in plan["kinds"] for seed in seeds}
    if len(indexed) != len(summaries) or set(indexed) != expected:
        raise ValueError("incomplete or duplicate context-audio matrix")
    draws = np.random.default_rng(plan["bootstrap"]["seed"]).integers(
        0, len(seeds), (plan["bootstrap"]["draws"], len(seeds)))
    report = dict(schema="chuff.context-audio-report.v1", phase=plan["phase"],
                  uncertainty=plan["uncertainty"], conditions=[])
    for case in plan["cases"]:
        positive = [indexed[case, "positive", seed] for seed in seeds]
        control = [indexed[case, "control", seed] for seed in seeds]
        condition = dict(case=case, modes={}, waveform={}, probe={}, control={})
        for phase in range(3):
            wf = [row["waveform"][str(phase)] for row in positive]
            pr = [row["probe"][str(phase)] for row in positive]
            control_wf = [row["waveform"][str(phase)] for row in control]
            condition["waveform"][str(phase)] = dict(
                frames=sum(item["frames"] for item in wf),
                status_counts={status: sum(item["status_counts"].get(status, 0) for item in wf)
                               for status in ("token", "uncertain", "background", "unstructured", "calibrating")},
                correct=sum(item["correct"] for item in wf), wrong=sum(item["wrong"] for item in wf),
                emitted=sum(item["emitted"] for item in wf), abstained=sum(item["abstained"] for item in wf),
                emission_rate=_estimate([item["emission_rate"] for item in wf], draws),
                correct_rate=_estimate([item["correct_rate"] for item in wf], draws),
                wrong_rate=_estimate([item["wrong_rate"] for item in wf], draws),
                abstention_rate=_estimate([item["abstention_rate"] for item in wf], draws),
                conditional_accuracy=_estimate(
                    [item["conditional_accuracy"] for item in wf if item["conditional_accuracy"] is not None],
                    draws) if any(item["conditional_accuracy"] is not None for item in wf) else None,
                mean_salience=_estimate([item["mean_salience"] for item in wf], draws))
            condition["probe"][str(phase)] = dict(
                frames=sum(item["frames"] for item in pr),
                false_tokens=sum(item["false_tokens"] for item in pr),
                emission_rate=_estimate([item["emission_rate"] for item in pr], draws)
                if all(item["emission_rate"] is not None for item in pr) else None)
            condition["control"][str(phase)] = dict(
                frames=sum(item["frames"] for item in control_wf),
                false_tokens=sum(item["emitted"] for item in control_wf),
                emission_rate=_estimate([item["emission_rate"] for item in control_wf], draws))
        for mode in plan["modes"]:
            mode_result = {}
            for arm in ARMS:
                phases = []
                for phase in range(3):
                    items = [row["arms"][arm][mode]["phases"][phase] for row in positive]
                    phases.append(dict(
                        nll=_estimate([item["nll"] for item in items], draws),
                        entropy=_estimate([item["entropy"] for item in items], draws),
                        brier=_estimate([item["brier"] for item in items], draws),
                        nll_minus_entropy=_estimate([item["nll_minus_entropy"] for item in items], draws),
                        uncertain_fraction=_estimate([item["uncertain_fraction"] for item in items], draws),
                        unexplained_fraction=_estimate([item["unexplained_fraction"] for item in items], draws)))
                recovery, confirmations = {}, {}
                for phase in ("1", "2"):
                    values = [row["arms"][arm][mode]["recovery_observations"][phase] for row in positive]
                    defined = [value for value in values if value is not None]
                    recovery[phase] = dict(per_seed=values, resolved=len(defined), total=len(values),
                        median_resolved=float(np.median(defined)) if defined else None,
                        applicable=case != "unchanged")
                    confirm = [row["arms"][arm][mode]["known_context_confirmation"][phase] for row in positive]
                    values = [item["observations"] for item in confirm]
                    defined = [value for value in values if value is not None]
                    confirmations[phase] = dict(per_seed=values, resolved=len(defined), total=len(values),
                        median_resolved=float(np.median(defined)) if defined else None,
                        target=confirm[0]["target"], applicable=confirm[0]["target"] is not None)
                mode_result[arm] = dict(
                    phases=phases, recovery=recovery, known_context_confirmation=confirmations,
                    return_minus_initial_nll=_estimate(
                        [row["arms"][arm][mode]["return_minus_initial_nll"] for row in positive], draws))
            differences = []
            for phase in range(3):
                values = [row["arms"]["waveform"][mode]["phases"][phase]["nll"]
                          - row["arms"]["oracle"][mode]["phases"][phase]["nll"] for row in positive]
                differences.append(_estimate(values, draws))
            mode_result["waveform_minus_oracle_phase_nll"] = differences
            condition["modes"][mode] = mode_result
        report["conditions"].append(condition)
    return report


def markdown(report):
    lines = ["# Matched context-change audio and token diagnostics", "",
             "Development observations only. Waveform learners receive mixture audio only; oracle tokens are evaluator-only.", "",
             "## Middle-phase mean prequential NLL", "",
             "| Case | Arm | " + " | ".join(AUDIO_MODES) + " |",
             "|---|---|" + "|".join(["---:"] * len(AUDIO_MODES)) + "|"]
    for condition in report["conditions"]:
        for arm in ARMS:
            scores = [f"{condition['modes'][mode][arm]['phases'][1]['nll']['mean']:.3f}"
                      for mode in AUDIO_MODES]
            lines.append(f"| {condition['case']} | {arm} | " + " | ".join(scores) + " |")
    lines.extend(["", "## Waveform-only token perception", "",
                  "| Case | Phase | Emitted | Correct | Wrong | Abstain | Cond. accuracy | Probe false-token | No-target false-token |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for condition in report["conditions"]:
        for phase in range(3):
            wf = condition["waveform"][str(phase)]
            probe = condition["probe"][str(phase)]
            control = condition["control"][str(phase)]
            conditional = wf["conditional_accuracy"]["mean"] if wf["conditional_accuracy"] else None
            lines.append("| {case} | {phase} | {emit:.3f} | {correct:.3f} | {wrong:.3f} | {absn:.3f} | {cond} | {probe} | {control} |".format(
                case=condition["case"], phase=phase,
                emit=wf["emission_rate"]["mean"], correct=wf["correct_rate"]["mean"],
                wrong=wf["wrong_rate"]["mean"], absn=wf["abstention_rate"]["mean"],
                cond="—" if conditional is None else f"{conditional:.3f}",
                probe="—" if probe["emission_rate"] is None else f"{probe['emission_rate']['mean']:.3f}",
                control=f"{control['emission_rate']['mean']:.3f}"))
    lines.extend(["", report["uncertainty"], "",
                  "Oracle arm consumes evaluator true source tokens; waveform arm consumes only frontend-decoded tokens and leaves predictor state unchanged on abstention. Probe false-token is the rate a waveform-only observer still marks a token after evaluator removal of the current source; no-target control is a matched background-only stream."])
    return "\n".join(lines)


def build(plan_path, output):
    plan = json.loads(plan_path.read_text())
    if plan != protocol():
        raise ValueError("protocol differs from this development runner; version changes explicitly")
    training = build_training(plan)
    templates, training_stats = train_templates(plan)
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[4]
    manifest = dict(
        schema="chuff.context-audio-archive.v1", phase=plan["phase"],
        source_sha256={}, input_sha256={}, output_sha256={}, examples={},
        dependencies=dict(python=platform.python_version(), numpy=np.__version__),
        streams=0, observations=0, event_observations=0, predictions=0,
        modes=list(plan["modes"]), arms=list(ARMS),
        predictor_resources=plan["predictor_resources"],
        context_window_loglikelihood_cells=plan["context_window_loglikelihood_cells"],
        frontend=plan["frontend"], templates_sha256=digest(templates.astype("<f8").tobytes()))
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
    (output / "templates.json").write_text(json.dumps(
        dict(templates=templates.tolist(), training=training_stats), indent=2), encoding="utf-8")
    summaries = []
    with gzip.open(output / "observations.jsonl.gz", "wt", encoding="utf-8") as stream:
        for case in plan["cases"]:
            for kind in plan["kinds"]:
                suite = case + "/" + kind
                for seed in plan["evaluation"]["seeds"]:
                    rows = list(run_stream(plan, training, seed, case, kind, templates=templates))
                    example = None
                    if seed == plan["evaluation"]["seeds"][0]:
                        chosen = next((r for r in rows if r["truth_token"] is not None), rows[-1])
                        example = output / "examples" / (suite.replace("/", "-") + ".npz")
                        example.parent.mkdir(parents=True, exist_ok=True)
                        # Re-render deterministically to save the chosen complete episode.
                        replay = list(make_scene(plan, seed, case, kind))
                        target = replay[chosen["step"]]
                        info = dict(step=chosen["step"], truth_token=chosen["truth_token"],
                                    truth_label=chosen["truth_label"], phase=chosen["phase"],
                                    source_parameters=chosen["source_parameters"],
                                    active_snr_db_before_channel=chosen["active_snr_db_before_channel"])
                        np.savez_compressed(
                            example, mixture=target.audio, background=target.background_audio,
                            all_sources=target.source_audio, current_source=target.current_source_audio,
                            without_current=target.without_current_source_audio,
                            metadata=np.array(json.dumps(info)))
                        manifest["examples"][example.relative_to(output).as_posix()] = digest(example.read_bytes())
                    for row in rows:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                        manifest["observations"] += 1
                        if row["truth_token"] is not None and row["phase"] >= 0:
                            manifest["event_observations"] += 1
                            manifest["predictions"] += len(plan["modes"]) * len(ARMS)
                    summary = summarize(rows, plan)
                    summary.update(scene=asdict(scene_settings(plan, kind)),
                                   environment=make_scene(plan, seed, case, kind).parameters,
                                   max_component_error=max(row["component_error"] for row in rows))
                    summaries.append(summary)
                    manifest["streams"] += 1
                    print(f"{suite} seed={seed}", flush=True)
    outputs = dict(summary=summaries, report=aggregate(summaries, plan))
    (output / "summary.json").write_text(json.dumps(outputs["summary"], indent=2), encoding="utf-8")
    (output / "report.json").write_text(json.dumps(outputs["report"], indent=2), encoding="utf-8")
    outputs_text = markdown(outputs["report"])
    (output / "report.md").write_text(outputs_text, encoding="utf-8")
    manifest["output_sha256"] = {
        name: digest((output / name).read_bytes())
        for name in ("observations.jsonl.gz", "templates.json", "summary.json", "report.json", "report.md")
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
