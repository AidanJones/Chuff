"""Offline exact replay of the token pilot, plus hashes and matrix coverage."""

import argparse
import gzip
import json
from pathlib import Path
import platform

import numpy as np

from chuff_mpu.context_prediction import MODES
from chuff_mpu.sim.context_experiment import aggregate, digest, markdown, protocol, run_stream, summarize, training_data


def audit(folder):
    load = lambda name: json.loads((folder/name).read_text())
    manifest = load("manifest.json")
    assert manifest["schema"] == "chuff.context-token-archive.v1"
    assert manifest["phase"] == "development-only"
    root = Path(__file__).resolve().parents[4]
    for name, expected in manifest["source_sha256"].items():
        assert digest((folder/"source"/name).read_bytes()) == expected, name
        if name.endswith(".py"):
            assert digest((root/name).read_bytes()) == expected, "Run the matching source snapshot: "+name
    for group in ("input_sha256", "output_sha256"):
        for name, expected in manifest[group].items():
            assert digest((folder/name).read_bytes()) == expected, name
    assert manifest["dependencies"] == dict(python=platform.python_version(), numpy=np.__version__)
    plan = load("input/protocol.json")
    assert plan == protocol()
    assert not set(plan["development_seeds"]) & set(plan["reserved_seeds"])
    training = training_data(plan)
    summaries = []
    observations, predictions, streams = 0, 0, 0
    with gzip.open(folder/"observations.jsonl.gz", "rt", encoding="utf-8") as source:
        for noise in plan["noise_probabilities"]:
            for case in plan["cases"]:
                for seed in plan["development_seeds"]:
                    actual = []
                    for expected in run_stream(seed, case, noise, plan, training):
                        line = next(source, None)
                        assert line is not None, "missing observation"
                        row = json.loads(line)
                        assert row == expected, (case, noise, seed, expected["step"])
                        assert set(row["predictions"]) == set(MODES)
                        actual.append(row)
                    summaries.append(summarize(actual, plan))
                    observations += len(actual)
                    predictions += len(actual)*len(MODES)
                    streams += 1
        assert next(source, None) is None, "extra observation"
    assert summaries == load("summary.json")
    report = aggregate(summaries, plan)
    assert report == load("report.json")
    assert markdown(report) == (folder/"report.md").read_text()
    assert (streams, observations, predictions) == (manifest["streams"], manifest["observations"], manifest["predictions"])
    assert manifest["storage_cells"] == dict(frozen=16, online_order1=16, online_order2=64, bank2=32, bank3=48)
    assert manifest["context_window_loglikelihood_cells"] == dict(bank2=16, bank3=24)
    print(f"{streams} streams, {observations} observations and {predictions} prequential predictions exactly replayed; hashes, summaries, context states and seed intervals verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    audit(args.folder)


if __name__ == "__main__":
    main()
