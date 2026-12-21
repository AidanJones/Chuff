# Frozen context-inference replication archive

This archive contains 540 streams (30 reserved seeds 3400–3429 × 9 cases × 2
corruption views), 155,520 token observations and 1,399,680 prequential
predictions across 9 predictors. Explicit categorical token observations only;
no audio, admission policy, semantic relevance or causal-discovery result is
evaluated. The development pilot archive (`../context-token-development`) is
untouched and remains separately auditable.

`input/protocol.json` preserves the frozen protocol written before reserved
seeds were opened. It fixes the pilot settings, three pre-specified unseen
rule families (`unseen_period4` = 0,1,2,1; `unseen_balanced_order2` = a
de Bruijn sequence over 0,1,2; `unseen_order3` = 0,1,1,1), matched-budget
controls (`frozen_order2`, `mixed_order1`, `mixed_order2`), the `iid_seen`
null predictor, false-switch and matched-history-probe definitions, and
parameter/confidence sensitivity grids. `observations.jsonl.gz` contains the
predictions preceding each update, posterior/context labels, evaluator-only
latent/phase/corruption metadata and phase-2 matched-history probe scores.
`summary.json`, `report.json` and `report.md` hold per-stream, aggregated and
readable summaries; `threshold_sensitivity.json` and `sensitivity.json` hold
the pre-specified diagnostics.

The manifest hashes the executed predictor, runner, auditor, unmodified pilot
sources, project metadata, lockfile, protocol and outputs. From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.audit_context_replication ../papers/results/open-world/context-token-replication
```

The auditor regenerates every latent/input stream and every prequential
prediction, the matched-history probe outputs, summaries, bootstrap intervals,
threshold and parameter sensitivity files, and verifies all hashes. It checks
the local Python/NumPy versions recorded in the manifest.

Interpretation cautions:

- Clean deterministic trajectories are identical across seeds; degenerate
  seed-bootstrap intervals are repeated deterministic demonstrations, not
  generalisation estimates. Reserved seeds are new seeds of observed families,
  not new mechanisms; the three unseen rule families were designed in the
  protocol, not discovered.
- `mixed_order2` (64 cells, trained on both A and B) beats both context banks
  on known-context NLL; probability-cell counts and training observations are
  explicit representation comparisons, not total RAM.
- On stochastic IID symbols 0,1,2 the fixed `iid_seen` predictor is near the
  optimal NLL `log(3)` and beats every adaptive predictor. The initial-NLL
  recovery criterion is inappropriate for stochastic optimality; `middle_minus_optimal`
  and `recovery_optimal` are reported separately.
- Explicit `unexplained` is a model-relative rejection state, not a diagnosis
  of randomness or structural novelty. Confidence threshold choices change
  false-switch and uncertain occupancy; see `threshold_sensitivity.json`.
- Matched-history probe deltas isolate parameter/belief retention from boundary
  history; `return_minus_initial_nll` is retained only for continuity.
