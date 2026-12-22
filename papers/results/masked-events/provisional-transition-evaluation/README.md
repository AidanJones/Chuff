# Provisional first-window / broadband admission guard evaluation

Frozen evaluation of `ch-6w4.10.4.2.2.4` on fresh seeds 4200–4209,
`stationary`, `stationary_fast`, `stationary_slow`, `shallow` and
`spectral_fast` positive/no-target controls (100 streams, 12,000 windows and
36,000 actual learner decisions across adaptive, guarded-v2 and provisional
v3 actors). Development used observed seeds 2400–2409; the primary policy was
fixed before evaluation seeds were opened.

The provisional actor (`chuff_mpu.provisional_gain`) keeps the guarded
shadow-support admission rule but adds two waveform-only protections:
1. a single raw-mode gain-CV excursion at or above .30 immediately activates
   uncertainty, so a changed first window cannot admit an unconfirmed
   background prototype;
2. when ordinary 2/3 moderate uncertainty activates, the activation window is
   deferred only for broadband candidates (normalized band entropy >= .75),
   protecting recurring complex rustle sources whose own bursts raise CV.

All actors receive only mixture audio. Evaluator rows retain per-step gain
CV, uncertainty, abrupt/deferred flags, shadow status, admissions, memory
size, source-deletion probes and class labels only for scoring. Derived
analysis reports first-changed-window admissions, settled false admissions,
class coverage, matched/censored admission occurrences, retention of
pre-change admitted IDs, source-deletion metrics and paired seed intervals.

From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.provisional_transition_experiment --audit ../papers/results/masked-events/provisional-transition-evaluation
```

The auditor verifies source/input/output hashes, the complete paired matrix,
SNR/phase invariants, provisional guard invariants, phase/diagnostic summaries,
memory retention and seed estimates. `input/protocol.json` preserves the
frozen policy and seeds; `observations.jsonl.gz`, `summary.json` and
`analysis.json` hold row-level and aggregate evidence. No live learner default
changes.
