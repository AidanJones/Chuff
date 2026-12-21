"""Offline exact replay of the matched context-change audio archive."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import platform

import numpy as np

from chuff_mpu.context_replication import build_training
from chuff_mpu.sim.context_audio_experiment import (
    ARMS, aggregate, digest, make_scene, markdown, protocol, run_stream, scene_settings,
    summarize, train_templates)



def audit(folder):
    folder = Path(folder)
    load = lambda name: json.loads((folder / name).read_text())
    manifest = load("manifest.json")
    assert manifest["schema"] == "chuff.context-audio-archive.v1"
    root = Path(__file__).resolve().parents[4]
    for name, expected in manifest["source_sha256"].items():
        assert digest((folder / "source" / name).read_bytes()) == expected, name
        if name.endswith(".py"):
            assert digest((root / name).read_bytes()) == expected, "Run the matching source snapshot: " + name
    for group in ("input_sha256", "output_sha256"):
        for name, expected in manifest[group].items():
            assert digest((folder / name).read_bytes()) == expected, name
    dependencies = manifest["dependencies"]
    assert dependencies == dict(python=platform.python_version(), numpy=np.__version__)
    plan = load("input/protocol.json")
    assert plan == protocol()
    assert set(plan["training"]["source_seeds"]).isdisjoint(plan["evaluation"]["seeds"])
    assert plan["training"]["identity_set"] != plan["evaluation"]["identity_set"]
    for case in ("unchanged", "background_change", "channel_change", "source_change"):
        assert [token for token in _program_tokens(plan, case, plan["evaluation"]["seeds"][0])] == [
            token for token in _program_tokens(plan, "unchanged", plan["evaluation"]["seeds"][0])]
    training = build_training(plan)
    templates, training_stats = train_templates(plan)
    archived_templates = load("templates.json")
    np.testing.assert_allclose(np.asarray(archived_templates["templates"]), templates)
    assert archived_templates["training"] == training_stats
    assert manifest["templates_sha256"] == digest(templates.astype("<f8").tobytes())
    summaries = []
    streams = observations = event_observations = predictions = 0
    with gzip.open(folder / "observations.jsonl.gz", "rt", encoding="utf-8") as source:
        for case in plan["cases"]:
            for kind in plan["kinds"]:
                for seed in plan["evaluation"]["seeds"]:
                    actual = []
                    for expected in run_stream(plan, training, seed, case, kind, templates=templates):
                        line = next(source, None)
                        assert line is not None, "missing observation"
                        row = json.loads(line)
                        assert row == expected, (case, kind, seed, expected["step"])
                        actual.append(row)
                        observations += 1
                        if row["truth_token"] is not None and row["phase"] >= 0:
                            event_observations += 1
                            predictions += len(plan["modes"]) * len(ARMS)
                    summary = summarize(actual, plan)
                    summary.update(
                        scene=asdict(scene_settings(plan, kind)),
                        environment=make_scene(plan, seed, case, kind).parameters,
                        max_component_error=max(row["component_error"] for row in actual))
                    summaries.append(summary)
                    streams += 1
        assert next(source, None) is None, "extra observation"
    assert summaries == load("summary.json")
    report = aggregate(summaries, plan)
    assert report == load("report.json")
    assert markdown(report) == (folder / "report.md").read_text()
    assert (streams, observations, event_observations, predictions) == (
        manifest["streams"], manifest["observations"], manifest["event_observations"],
        manifest["predictions"])
    assert manifest["modes"] == list(plan["modes"])
    assert manifest["arms"] == list(ARMS)
    assert manifest["predictor_resources"] == plan["predictor_resources"]
    assert manifest["frontend"] == plan["frontend"]
    expected_examples = {"examples/" + case + "-" + kind + ".npz"
                         for case in plan["cases"] for kind in plan["kinds"]}
    assert set(manifest["examples"]) == expected_examples
    for name, expected in manifest["examples"].items():
        path = folder / name
        assert digest(path.read_bytes()) == expected
        with np.load(path, allow_pickle=False) as data:
            mixture = data["mixture"]
            np.testing.assert_allclose(mixture, data["background"] + data["all_sources"], atol=1e-7, rtol=3e-6)
            np.testing.assert_allclose(mixture, data["current_source"] + data["without_current"], atol=1e-7, rtol=3e-6)
    print(f"{streams} streams, {observations} observations ({event_observations} scored event windows) "
          f"and {predictions} prequential predictions exactly replayed; templates, hashes, examples and reports verified")


def _program_tokens(plan, case, seed):
    from chuff_mpu.sim.context_audio_scene import TOKEN_BY_LABEL, token_program
    program = token_program(case, seed, plan["namespace"], False, plan["warmup"], plan["phase_length"])
    return [None if label is None else TOKEN_BY_LABEL[label] for label in program]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    audit(args.folder)


if __name__ == "__main__":
    main()
