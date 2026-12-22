# MCRA onset-to-repeat drift diagnostic

Observed-data diagnostic for `ch-6w4.7.4`; no learner or archive above was
modified. Inputs are the frozen published evaluation (`published-evaluation`),
its provenance admissions (`published-provenance/admissions.json`) and the
feature-dependence probes (`published-feature-dependence`), linked by hashes.
The report traces MCRA noise/minimum/presence state estimates, detected regions
and feature distances across episode repetitions on two observed seeds
(2900–2901, both MCRA configurations and all six recorded/modulated
positive/control suites), while deriving corpus-wide episode, provenance and
feature-distance summaries from the existing inputs.

From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.mcra_drift audit --root ../papers/results/masked-events --folder ../papers/results/masked-events/mcra-drift-diagnostic --cache ../data/cache
```

`report.json` contains per-mode episode counts/rates, occurrence breakdowns,
region durations, admissions by transition/context, candidate-stage feature
distances to stored vectors, and internal state-trace summaries by episode
occurrence and background/control. `state-trace.jsonl.gz` contains selected
row-level noise/presence/smooth-over-noise and feature statistics.

Key observations:

- MCRA raw detection is 96.5% of episodes, but strict repeat identity is only
  4.5% (raw) and 2.25% (relative), with 12.25%/10.25% repeat identity under
  admission-time labels and 81.5%/69.5% wrong repeat identity. Background
  attention is 58.7% of background windows.
- Across 454 (raw) and 714 (relative) admissions, 269/444 are
  background-to-background, and 323/496 births occur in no-tail gaps. Stored
  feature hashes are unchanged between birth and admission, but every
  admission observation differs from the stored vector; mean distance to
  stored grows from ~0 at birth to .089/.105 at confirmation and .102/.130 at
  later candidate observations (maximum .180 near the match radius).
- In the selected state trace, per-window noise estimate changes average
  ~3.7 dB and presence averages .48; `smooth/noise` is only ~3.7 dB even in
  detected windows (5.3 dB on first episode occurrence, 4.0 dB on repeats).
  Feature norms stay 1 (normalized embeddings), so global feature norm is not
  the failure; the evidence points to long-source noise absorption/region
  representation instability and admission provenance rather than a single
  initialization/norm bug.

These are observed-data diagnostics conditional on five fixed foreground
recordings and one mixer seed per stream; no revised method or held-out claim
is made. Any revised MCRA treatment needs a fresh frozen source split.
