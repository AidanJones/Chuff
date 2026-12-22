# Selective temporal-model expansion archive

This archive contains 440 streams (11 cases × 10 development seeds 3600–3609
and 30 reserved seeds 3700–3729): 126,720 token observations and 1,393,920
prequential predictions across 11 predictors. The development seeds were
observed during design; the reserved seeds were frozen before evaluation
and were not used to choose the primary settings. No audio perception,
memory admission, semantic relevance or causal-discovery claim is evaluated.

`input/protocol.json` preserves the frozen protocol. It fixes the three-phase
96-token schedules, seven observed/control series (`unchanged`, `known_context`,
`rapid_known_switch`, `unsupported_rule`, `stochastic`, `new_symbol`,
`one_off`) and four pre-specified unseen rule families (`unseen_period4`,
`unseen_balanced_order2`, `unseen_order3`, `unseen_period5`). It also fixes the
known-rule switching bank, the IID-seen-symbol null, the selective expansion
policy (selection window 32, complexity penalty 0.06 nats per probability cell
per decision window, switch margin 1.5, sustained evidence 12 steps), the
pre-specified penalty/sustain/margin sensitivity grids, predictor resource
counts, and the manifest/source/protocol hashes.

`observations.jsonl.gz` contains every row-level prediction and selective
state/transition record; `summary.json` contains per-stream summaries;
`report.json` and `report.md` contain partition-separated aggregate results
and selective expansion events; `sensitivity.json` contains the reserved-seed
penalty/sustain/margin diagnostics. `source/` preserves the executed code and
unmodified token-predictor dependencies.

From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.audit_context_expansion ../papers/results/open-world/context-selective-expansion
```

The auditor regenerates every scenario, predictor record, summary, aggregate
report, markdown table and sensitivity grid and verifies hashes, counts and
development/reserved partition intervals.

Interpretation cautions:

- Development results are not held-out evidence. Deterministic clean
  trajectories are identical across seeds, so their bootstrap intervals are
  degenerate repeated demonstrations, not generalisation estimates.
- `rapid_known_switch` is a hidden Markov switching process over the known A/B
  rules with hazard 0.15; `unsupported_rule` is a deterministic order-2 cycle
  alternation, a learnable higher-order pattern rather than random switching.
- The selective policy has delayed adaptation and pays a complexity cost for
  order-1/order-2 expansion; it is not an optimal Bayesian selector.
- At the primary settings one of 30 reserved stochastic streams produced a
  false middle expansion (and return expansion); higher penalty/sustain/margin
  settings in the pre-specified grid remove it while preserving true
  expansions, but primary settings are not retuned.
- Probability-cell and training-observation counts are explicit
  representation/budget comparisons, not total RAM or compute.
- No deployed learner defaults, admission rules or audio-feature studies
  change as a result.
