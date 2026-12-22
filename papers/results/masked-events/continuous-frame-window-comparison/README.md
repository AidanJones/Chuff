# Continuous-frame window adapter versus frozen clip API

Behavior comparison for `ch-6w4.7.3` on the source-disjoint fold-3 recorded
split (seeds 4500–4501, positive and no-target control streams; 210 gap-free
one-second windows per stream) with quiet-band and adaptive-gain clip
learners. Full 5-second recordings are pushed through the opt-in
`ContinuousFrameWindowAdapter` in 16,000-sample and 137-sample chunks and
compared against direct frozen clip-API calls on the same 1-second windows.
The adapter delegates each completed sample-aligned window unchanged to the
underlying clip learner, so observations (status, salience, novelty,
prototype ID, region timing, embedding, memory size) are exactly identical
in every comparison; counts and background/identity behavior therefore match
as well. Decision latency is zero samples when windows arrive exactly at
16,000-sample chunks, and at most 136 samples (mean 67.4) with 137-sample
chunks, with no padded tail and all 210 windows completed.

`input/protocol.json` preserves the comparison; `summary.json` holds paired
results and latency. From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.continuous_frame_comparison audit --folder ../papers/results/masked-events/continuous-frame-window-comparison
```

The auditor verifies source/input/output hashes, complete stream matrix,
exact equality to the clip API, counts and memory sizes for every mode and
chunk pattern. No existing clip learner, method hash or archived comparison
is changed; no claim of improved identity is made.
