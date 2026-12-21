"""Offline exact replay of the frozen context replication archive."""

import argparse
import gzip
import json
from pathlib import Path
import platform

import numpy as np

from chuff_mpu.context_replication import MODES, build_training
from chuff_mpu.sim.context_replication_experiment import (
    aggregate, digest, markdown, parameter_sensitivity, protocol, run_stream, summarize,
    threshold_sensitivity, _case_order)


def audit(folder):
    load = lambda name: json.loads((Path(folder) / name).read_text())
    manifest = load("manifest.json")
    assert manifest["schema"] == "chuff.context-token-replication-archive.v1"
    assert manifest["phase"] == "reserved-seed replication"
    root = Path(__file__).resolve().parents[4]
    for name, expected in manifest["source_sha256"].items():
        assert digest((Path(folder) / "source" / name).read_bytes()) == expected, name
        if name.endswith(".py"):
            assert digest((root / name).read_bytes()) == expected, "Run the matching source snapshot: " + name
    for group in ("input_sha256", "output_sha256"):
        for name, expected in manifest[group].items():
            assert digest((Path(folder) / name).read_bytes()) == expected, name
    assert manifest["dependencies"] == dict(python=platform.python_version(), numpy=np.__version__)
    plan = load("input/protocol.json")
    assert plan == protocol()
    assert not set(plan["reserved_seeds"]) & set(range(3300, 3310))
    assert set(plan["reserved_seeds"]) <= set(range(3400, 3430))
    training = build_training(plan)
    summaries = []
    observations, predictions, streams = 0, 0, 0
    with gzip.open(Path(folder) / "observations.jsonl.gz", "rt", encoding="utf-8") as source:
        for noise in plan["noise_probabilities"]:
            for case in _case_order(plan):
                for seed in plan["reserved_seeds"]:
                    actual = []
                    for expected in run_stream(seed, case, noise, plan, training):
                        line = next(source, None)
                        assert line is not None, "missing observation"
                        row = json.loads(line)
                        assert row == expected, (case, noise, seed, expected["step"])
                        assert set(row["predictions"]) == set(plan["modes"])
                        actual.append(row)
                    summaries.append(summarize(actual, plan))
                    observations += len(actual)
                    predictions += len(actual) * len(plan["modes"])
                    streams += 1
        assert next(source, None) is None, "extra observation"
    assert summaries == load("summary.json")
    report = aggregate(summaries, plan)
    assert report == load("report.json")
    assert markdown(report) == (Path(folder) / "report.md").read_text()
    with gzip.open(Path(folder) / "observations.jsonl.gz", "rt", encoding="utf-8") as handle:
        thresholds = threshold_sensitivity((json.loads(line) for line in handle), plan)
    assert thresholds == load("threshold_sensitivity.json")
    assert parameter_sensitivity(plan, training) == load("sensitivity.json")
    assert (streams, observations, predictions) == (
        manifest["streams"], manifest["observations"], manifest["predictions"])
    assert manifest["modes"] == list(MODES)
    assert manifest["predictor_resources"] == plan["predictor_resources"]
    assert manifest["context_window_loglikelihood_cells"] == plan["context_window_loglikelihood_cells"]
    print(f"{streams} streams, {observations} observations and {predictions} prequential predictions "
          "exactly replayed; hashes, summaries, threshold/sensitivity grids and seed intervals verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    audit(args.folder)


if __name__ == "__main__":
    main()
