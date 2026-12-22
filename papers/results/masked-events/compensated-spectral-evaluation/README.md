# Compensated-background rare admission diagnosis

Observed-data diagnosis and fresh-split check for `ch-6w4.10.4.2.4`. The
frozen `guarded-transition-evaluation` archive had one no-target prototype on
seed 2409, `spectral_fast/control`, admission step 62. The diagnostic
reproduces that timing/evidence (gain_cv .60, compensation enabled, guarded
shadow candidate) and records the fixed spectral-template mismatch around it
(~2.6–3.2 dB). Quiet-band candidate attention is also present but does not
admit; all compensated fixed/adaptive/guarded variants admit the same
background prototype. This is a single observed seed and is not used for
tuning.

Fresh frozen evaluation on seeds 4400–4404 covers `stationary`,
`stationary_fast` and `spectral_fast` positives/controls with four
independently defined baselines: unnormalized quiet-band shared-noise,
fixed spectral-gain template, adaptive-gain selector and provisional-v3
guard (30 streams, 14,400 decisions). `input/protocol.json` fixes the design;
`observed-seed2409-diagnostic.json` stores reproduction and mismatch trace;
`observations.jsonl.gz`, `summary.json` and `analysis.json` store fresh rows,
episode metrics and paired summaries.

From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.compensated_spectral_diagnostic --audit ../papers/results/masked-events/compensated-spectral-evaluation
```

The auditor verifies source/input/output hashes, the complete paired matrix,
phase/class summaries, seed2409 timing evidence and analysis. On the fresh
split no compensated method admitted a background prototype in
`spectral_fast/control` (rare-event rate zero on five seeds); stationary
controls had zero false admissions for spectral/adaptive/provisional while
quiet-band had no admissions but attention; spectral_fast positive identity
was .542 for all compensated methods with zero source-deletion identity and
quiet-band .033. Stationary positive localized identity was .659 for
quiet-band/adaptive/provisional and .445 fixed-spectral; stationary_fast
positive identity .507 spectral, .508 adaptive, .527 provisional, quiet-band
.244 with .160 deletion identity; adaptive had .2 false admissions on
stationary_fast positives vs 0 provisional/fixed/quiet. This does not claim
absence of rare compensated admissions; it documents the observed failure
mechanism and a fresh matched check.
