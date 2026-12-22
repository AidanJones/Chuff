"""Offline exact replay of the selective context-expansion archive."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import platform

import numpy as np

from chuff_mpu.context_expansion import MODES
from chuff_mpu.context_replication import build_training
from chuff_mpu.sim.context_expansion_experiment import (
    CASES, UNSEEN_FAMILIES, aggregate, digest, markdown, protocol, run_stream,
    sensitivity, summarize)


def audit(folder):
    folder = Path(folder)
    load = lambda name: json.loads((folder / name).read_text())
    manifest = load("manifest.json")
    assert manifest["schema"] == "chuff.context-expansion-archive.v1"
    root = Path(__file__).resolve().parents[4]
    for name, expected in manifest["source_sha256"].items():
        assert digest((folder / "source" / name).read_bytes()) == expected, name
        if name.endswith(".py"):
            assert digest((root / name).read_bytes()) == expected, "Run the matching source snapshot: " + name
    for group in ("input_sha256", "output_sha256"):
        for name, expected in manifest[group].items():
            assert digest((folder / name).read_bytes()) == expected, name
    assert manifest["dependencies"] == dict(python=platform.python_version(), numpy=np.__version__)
    plan = load("input/protocol.json")
    assert plan == protocol()
    assert plan["development_seeds"] and plan["reserved_seeds"]
    assert not set(plan["development_seeds"]) & set(plan["reserved_seeds"])
    for case in ("unchanged", "known_context", "rapid_known_switch", "unsupported_rule", "stochastic",
                 "new_symbol", "one_off") + tuple(UNSEEN_FAMILIES):
        assert case in plan["cases"]
    training = build_training(plan)
    summaries = []
    streams = observations = predictions = 0
    with gzip.open(folder / "observations.jsonl.gz", "rt", encoding="utf-8") as source:
        for partition in ("development", "reserved"):
            for case in plan["cases"]:
                for seed in plan[partition + "_seeds"]:
                    actual = []
                    for expected in run_stream(seed, case, plan, training):
                        line = next(source, None)
                        assert line is not None, "missing observation"
                        row = json.loads(line)
                        assert row == expected, (partition, case, seed, expected["step"])
                        assert set(row["predictions"]) == set(plan["modes"])
                        actual.append(row)
                        observations += 1
                        predictions += len(plan["modes"])
                    summary = summarize(actual, plan)
                    summary["partition"] = partition
                    summaries.append(summary)
                    streams += 1
        assert next(source, None) is None, "extra observation"
    assert summaries == load("summary.json")
    report = aggregate(summaries, plan)
    assert report == load("report.json")
    assert markdown(report) == (folder / "report.md").read_text()
    assert sensitivity(plan, training) == load("sensitivity.json")
    assert (streams, observations, predictions) == (
        manifest["streams"], manifest["observations"], manifest["predictions"])
    assert manifest["modes"] == list(MODES)
    assert manifest["predictor_resources"] == plan["predictor_resources"]
    assert manifest["expansion"] == plan["expansion"]
    assert manifest["context_window_loglikelihood_cells"] == plan["context_window_loglikelihood_cells"]
    print(f"{streams} streams, {observations} observations and {predictions} prequential predictions "
          "exactly replayed; hashes, summaries, sensitivity grids and partition intervals verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    audit(args.folder)


if __name__ == "__main__":
    main()
