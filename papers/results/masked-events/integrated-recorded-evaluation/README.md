# Integrated foreground learner on recorded benchmark and robustness suites

Fresh-seed evaluation for `ch-6w4.11.2` of the opt-in
`IntegratedBandForegroundLearner` (`chuff.foreground.integrated-band.v1`).
It combines sustained-band tracking and floor safeguards from
`sustained_attention.py`, bounded aligned/multi-exemplar matching from
`aligned_foreground.py`, and a mixture-only admission-evidence gate checking
only candidate embedding structure (finite nonnegative unit vector, band
entropy ≥.15, peak-band fraction ≤.985, temporal cosine ≤.9995). No labels,
clean stems, probes or oracle parameters enter matching/gating. Defaults and
all prior archives are unchanged. Explicit budgets remain capacity 32
prototypes/32 candidates, 40-tick candidate TTL, up to 4 bank vectors per
prototype, plus the sustained floor/carry budgets in `IntegratedConfig`.

Fresh seeds: development 8400–8401, evaluation 8500–8504.
Five evaluation suites, 35 streams and 36,468 decisions:
- `benchmark/recorded/-6/positive`: full all-10-clip extended evaluation
  development split in stationary recorded ESC-10 background grains.
- `robustness/changed/-6/positive`, `robustness/stationary_hum/-6/control`,
  `robustness/nuisance/-6/control`, `robustness/overlap/-6/positive`: the
  selected four-clip robustness scenes (same source-group-disjoint extended
  split and fold-disjoint ESC-10 backgrounds as the prior benchmark).
Baselines (`quiet_band`, `sustained`, `pcen`, `mcra`, `aligned_multi`) are
archived implementations rerun on identical fresh streams; contrasts are
paired seed bootstrap integrated-minus-baseline. Source groups are disjoint
across development/evaluation, but these source recordings were observed in
prior studies; this is a fresh online-seed evaluation of a new opt-in learner,
not an unseen natural-room set.

From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.integrated_recorded_experiment audit --folder ../papers/results/masked-events/integrated-recorded-evaluation
```

Five-seed evaluation means:

| Suite | Mode | Episode detected | Localized repeat identity | Wrong identity | Background attention | Background admissions | Nuisance attention | Nuisance admissions | Duplicate admissions |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| benchmark/recorded | quiet_band | .887 | .200 | .336 | .561 | .2 | — | — | 5.4 |
| benchmark/recorded | sustained | .920 | .220 | .355 | .728 | .4 | — | — | 6.8 |
| benchmark/recorded | pcen | .260 | .000 | .001 | .017 | .2 | — | — | 0.0 |
| benchmark/recorded | mcra | .820 | .240 | .282 | .528 | .6 | — | — | 6.8 |
| benchmark/recorded | aligned_multi | .887 | .180 | .440 | .561 | .2 | — | — | 2.4 |
| benchmark/recorded | integrated | .920 | .180 | .406 | .728 | .4 | — | — | 3.8 |
| robustness/changed | quiet_band | .967 | .250 | .132 | .822 | .8 | — | — | 6.0 |
| robustness/changed | integrated | .967 | .300 | .214 | .800 | .0 | — | — | 3.0 |
| robustness/nuisance | quiet_band | — | — | — | .621 | 4.6 | .975 | 0.0 | 3.6 |
| robustness/nuisance | integrated | — | — | — | .675 | 3.8 | .900 | .4 | 3.2 |
| robustness/overlap | quiet_band | .933 | .250 | .056 | .500 | .8 | — | — | 4.6 |
| robustness/overlap | integrated | .900 | .250 | .016 | .533 | .0 | — | — | 3.0 |
| robustness/stationary_hum | quiet_band | — | — | — | .856 | 6.0 | — | — | 5.0 |
| robustness/stationary_hum | integrated | — | — | — | .869 | 4.0 | — | — | 3.0 |

Integrated paired contrasts (95% bootstrap intervals, selected):
- benchmark: vs quiet-band wrong identity +.069 [.044,.093], background
  attention +.167 [.117,.217], duplicate admissions −1.6 [−3.4,0], localized
  repeat identity −.02 [−.12,.06], episode detection +.033 [−.033,.1];
  vs sustained duplicate admissions −3.0 [−4.8,−1.2], deletion repeat
  identity −.06 [−.10,−.02], wrong identity +.051 [.026,.084];
  vs aligned_multi duplicate admissions +1.4 [.2,2.4], wrong identity −.034
  [−.123,.04], background attention +.167.
- changed: vs quiet-band localized repeat identity +.05 [0,.15], background
  admissions −.8 [−1.0,−.4], duplicates −3.0 [−4.0,−2.2], wrong identity
  +.082 [0,.188]; vs sustained duplicates −1.8 [−2.4,−1.2], background
  admissions −.2 [−.6,0].
- nuisance: vs quiet-band background admissions −.8 [−1.4,−.2], nuisance
  attention −.075 [−.175,0], nuisance admissions +.4 [0,.8], background
  attention +.054 [.027,.078]; vs sustained background admissions −1.8
  [−3.0,−.8], duplicates −1.8 [−3.0,−.8].
- overlap: vs quiet-band background admissions −.8 [−1.4,−.2], wrong
  identity −.039 [−.072,−.006], duplicates −1.6 [−2.4,−.6], localized
  repeat identity 0.0; vs aligned_multi localized repeat identity −.05
  [−.15,0], duplicates +.6 [0,1.4].
- stationary_hum: vs quiet-band background admissions −2.0 [−2.8,−1.2],
  duplicates −2.0 [−2.8,−1.2], background attention +.014 [−.005,.035].

The evidence gate was checked on mean 5.4 promotion events/stream with .52
rejections/stream; integrated held prototypes mean 4.56 vs 6.28 sustained.
The integration reduces duplicate/background admissions and improves some
changed/overlap wrong-identity endpoints, but does **not** solve recorded
foreground identity, wrong merges or stationary background admissions
(4.0/stream remains) and can trade localized repeat identity/detection for
admissions. PCEN remains much quieter on background but misses foreground
recall. Evidence-gated structure is archived in raw rows (`band_entropy`,
`peak_band_fraction`, `temporal_cosine`, source probes) and `summary.json`
(`diagnostics`); no threshold was fitted on evaluation. Procedural channel,
room/microphone/background rendering; no field or semantic claim.
