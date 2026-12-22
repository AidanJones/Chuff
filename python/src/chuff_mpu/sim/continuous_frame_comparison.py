"""Compare continuous-frame windows against frozen clip-API observations."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from chuff_mpu.adaptive_gain import AdaptiveGainForegroundLearner
from chuff_mpu.band_attention import BandAttentionConfig, BandForegroundLearner
from chuff_mpu.continuous_frame_windows import (ContinuousFrameWindowAdapter,
                                                 FrameWindowSettings)
from chuff_mpu.sim.recorded_catalog import digest
from chuff_mpu.sim.recorded_scene import BACKGROUNDS, FOREGROUNDS, RecordedScene, load_audio
from chuff_mpu.sim.scene import SceneConfig


SEEDS = [4500, 4501]
KINDS = ("positive", "control")
MODES = ("quiet_band", "adaptive_gain")
SOURCE_FILES = (
    "python/src/chuff_mpu/continuous_frame_windows.py",
    "python/src/chuff_mpu/streaming_stft.py",
    "python/src/chuff_mpu/sim/continuous_frame_comparison.py",
    "python/pyproject.toml",
    "python/uv.lock",
)


def protocol():
    return dict(schema="chuff.continuous-frame-comparison-protocol.v1",
        task="ch-6w4.7.3",
        catalog="papers/data/esc10-active-support-evaluation/catalog.json",
        seeds=list(SEEDS), kinds=list(KINDS), modes=list(MODES),
        chunk_sizes=[16000, 137],
        scope="Exact behavior/latency comparison of adapter-fed frozen clip learners against direct clip API on the same source-disjoint fold3 mixtures",
        limitations=["Adapter delegates unchanged complete windows to clip observe(); it does not alter clip learners or claim better identity"]
    )


def observations_equal(left, right):
    for field in ("status", "salience", "novelty", "prototype_id", "region_start_s", "region_stop_s"):
        a, b = getattr(left, field), getattr(right, field)
        if isinstance(a, float) or isinstance(b, float):
            if a is None or b is None:
                if a != b:
                    return False
            elif abs(a - b) > 1e-12 * max(1., abs(a), abs(b)):
                return False
        elif a != b:
            return False
    a, b = left.embedding, right.embedding
    if (a is None) != (b is None):
        return False
    if a is not None and not np.array_equal(a, b):
        return False
    return True


def run_stream(seed, kind, audio, foregrounds, backgrounds, chunk_sizes):
    settings = SceneConfig(duration_s=5, rounds=42, warmup=2, nuisance_probability=0,
        background_change=False, collect_stems=True, snr_reference="post_residual", snr_db=-6)
    base = RecordedScene(seed, settings, environment_seed=200000 + seed, audio=audio,
        foregrounds=foregrounds, backgrounds=backgrounds, modulation=False, control=kind == "control")
    frames = list(base)
    samples = np.concatenate([frame.audio for frame in frames]).astype(np.float64)
    result = dict(seed=seed, kind=kind, windows=len(samples)//16000, modes={})
    for mode in MODES:
        direct = BandForegroundLearner(BandAttentionConfig()) if mode == "quiet_band" else AdaptiveGainForegroundLearner()
        clip_obs = []
        for index in range(len(samples)//16000):
            clip_obs.append(direct.observe(samples[index*16000:(index+1)*16000]))
        direct_post = dict(memory_size=direct.memory_size,
            counts=Counter(o.status for o in clip_obs))
        adapter_results = {}
        for chunk in chunk_sizes:
            learner = BandForegroundLearner(BandAttentionConfig()) if mode == "quiet_band" else AdaptiveGainForegroundLearner()
            settings_window = FrameWindowSettings(sample_rate=16000, n_fft=512, hop=160, window_samples=16000)
            adapter = ContinuousFrameWindowAdapter(learner, settings_window)
            produced = []
            latencies = []
            for start in range(0, len(samples), chunk):
                emitted = adapter.push(samples[start:start+chunk])
                for item in emitted:
                    end_window = (len(produced) + 1) * 16000
                    produced.append(item)
                    latencies.append((end_window, adapter.input_samples))
            finish = adapter.finish()
            equal = len(produced) == len(clip_obs) and all(observations_equal(a, b) for a, b in zip(produced, clip_obs))
            if not equal:
                raise AssertionError("adapter observation differs from clip API")
            adapter_results[str(chunk)] = dict(
                windows=len(produced), equal_to_clip_api=equal,
                max_latency_samples=max(end-emitted_at for emitted_at, end in latencies) if latencies else 0,
                mean_latency_samples=float(np.mean([end-emitted_at for emitted_at, end in latencies])) if latencies else None,
                finish=finish,
                memory_size=learner.memory_size,
                counts=dict(Counter(o.status for o in produced)))
        result["modes"][mode] = dict(clip_api=direct_post,
            adapter=adapter_results,
            clip_api_counts={key: int(value) for key, value in direct_post["counts"].items()})
    return result


def build(protocol_path, catalog_path, cache, output):
    plan = json.loads(Path(protocol_path).read_text())
    if plan != protocol():
        raise ValueError("protocol differs from runner")
    catalog = json.loads((Path(catalog_path) / "catalog.json").read_text())
    audio = load_audio(catalog["clips"], Path(cache))
    by_category = {clip["category"]: clip["filename"] for clip in catalog["clips"]}
    foregrounds = tuple(by_category[name] for name in FOREGROUNDS)
    backgrounds = tuple(by_category[name] for name in BACKGROUNDS)
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema="chuff.continuous-frame-comparison-archive.v1", source_sha256={},
                    input_sha256={}, output_sha256={}, seeds=plan["seeds"], kinds=plan["kinds"],
                    modes=plan["modes"], chunk_sizes=plan["chunk_sizes"])
    repo = Path(__file__).resolve().parents[4]
    for name in SOURCE_FILES:
        content = (repo / name).read_bytes()
        dest = output / "source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        manifest["source_sha256"][name] = digest(content)
    for name, source in {"protocol.json": Path(protocol_path), "catalog.json": Path(catalog_path) / "catalog.json",
                         "LICENSE": Path(catalog_path) / "upstream/LICENSE"}.items():
        content = source.read_bytes()
        dest = output / "input" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        manifest["input_sha256"]["input/" + name] = digest(content)
    results = [run_stream(seed, kind, audio, foregrounds, backgrounds, plan["chunk_sizes"])
               for kind in plan["kinds"] for seed in plan["seeds"]]
    (output / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    manifest["output_sha256"]["summary.json"] = digest((output / "summary.json").read_bytes())
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def audit(folder):
    folder = Path(folder)
    load = lambda name: json.loads((folder / name).read_text())
    manifest = load("manifest.json")
    assert manifest["schema"] == "chuff.continuous-frame-comparison-archive.v1"
    for name, expected in manifest["source_sha256"].items():
        assert digest((folder / "source" / name).read_bytes()) == expected, name
    for group in ("input_sha256", "output_sha256"):
        for name, expected in manifest[group].items():
            assert digest((folder / name).read_bytes()) == expected, name
    summary = load("summary.json")
    assert len(summary) == len(manifest["seeds"]) * len(manifest["kinds"])
    for row in summary:
        for mode in manifest["modes"]:
            item = row["modes"][mode]
            for chunk in manifest["chunk_sizes"]:
                run = item["adapter"][str(chunk)]
                assert run["equal_to_clip_api"] and run["windows"] == row["windows"]
                assert run["counts"] == item["clip_api_counts"]
                assert run["memory_size"] == item["clip_api"]["memory_size"]
    print("continuous-frame window adapter equals frozen clip API across seeds/kinds/chunks; latency and counts verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "audit"))
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("../data/cache"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        build(args.protocol, args.catalog, args.cache, args.output)
    else:
        audit(args.folder)


if __name__ == "__main__":
    main()
