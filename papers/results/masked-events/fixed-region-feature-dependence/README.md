# Fixed-region versus full-reselection feature dependence

Observed-data diagnostic for `ch-6w4.10.8.3` on the four primary recorded
configurations (`quiet160-f0-l3.5-b1.5`, `pcen160-f1-l2.5-b1.15`,
`mcra128-f0-l3.5-b1.5`, `adaptive_gain`) across the same 60 evaluation streams
(ten seeds, four positive suites, two controls), 50,400 actual decisions and
11,628 candidate-observation probe windows. Original endpoints and full-
reselection records are retained unchanged; fixed-region extraction is an
additional evaluator-only view.

At each archived candidate observation the evaluator copies the prior learner
state and recomputes the selected feature at the **actual** observation's region
mask on the intervention waveform (bed or current-episode removed), bypassing
region detection and never calling `_remember`. Preprocessing/noise-estimator
updates on the intervention clip follow the same clone-before-observation state
boundary as the full-reselection probe. Each record stores both masks and
hashes, vector hashes/norms, cosine distances, match flags, absence/zero flags
and state-boundary text; vector bundles contain fixed and all masks.

Target-window changed-audio candidate births, bed role (`actual_matches_stored`
requires the actual feature to match its stored vector; absent/zero features are
counted separately):

| Mode | Full-reselection match / eligible | Fixed-region match / eligible | Both | Full only | Fixed only | Neither |
|---|---:|---:|---:|---:|---:|---:|
| Quiet160 raw | 152/853 | 193/853 | 140 | 12 | 53 | 648 |
| PCEN selected raw | 531/1434 | 592/1434 | 512 | 19 | 80 | 823 |
| MCRA raw diagnostic | 165/535 | 184/535 | 158 | 7 | 26 | 344 |
| Adaptive-gain anchor | 109/950 | 221/950 | 108 | 1 | 113 | 728 |

Fixed-region matches include features that fail when the detector reselects a
different region (reported as `full_only`, usually small) and features that
match only at the original region mask (`fixed_only`). They are feature-pipeline
diagnostics, not semantic relevance or causal proof. Gap-without-tail and pure-
control windows reproduce identical full and fixed matches (no region change).
Zero detected features occur only in PCEN (60/1434 target births) and Quiet160
(6/853); no feature was absent on either role in this replay.

Replay float differences are recorded, not hidden: 397/11,628 probe waveform
hashes, 34 probe metadata rows and 92 actual decision numeric rows differ
slightly from the archived run. The archive keeps the original rows/endpoints
and recomputes fixed-region packet comparisons against the archived original
stored/actual vectors, so both views share the same feature frame; the auditor
verifies hashes, masks, packets, original views and reports.

From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.fixed_region_dependence replay --root ../papers/results/masked-events --output ../papers/results/masked-events/fixed-region-feature-dependence
uv run --no-sync python -m chuff_mpu.sim.fixed_region_dependence audit --folder ../papers/results/masked-events/fixed-region-feature-dependence
```

The original ten-configuration full-reselection archive remains at
`../published-feature-dependence/` and is not replaced.
