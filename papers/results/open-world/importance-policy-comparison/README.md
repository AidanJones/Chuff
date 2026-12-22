# Recurrence, learning-progress and one-off importance policies

Token simulation for `ch-6w4.3` on fresh evaluation seeds 7500–7509 (150
streams = 5 conditions × 3 policies × 10 seeds, 128 steps each, 19,200
observations). Conditions: unchanged known cycle; recurring useful novel
symbols (8 blocks of four token-3 observations; supplied external feedback one
step after each block onset); recurring nuisance (blocks of stochastic 0/3
symbols); random distractors (IID uniform over four symbols in steps 48–79);
and one one-off token-3 foreground at step 48 with supplied feedback at step
49. Only one novel symbol (3) is available in the four-symbol alphabet.

All policies share equal explicit budgets: 4 permanent prototypes (three
known symbols plus one slot), 8 pending entries, 16-step pending TTL, 4
one-off response-buffer entries and a 3-step response TTL. Online order-1
prediction error is computed before each token update. `recurrence` admits a
novel symbol after two separated run-start sightings; `learning_progress`
emits an unresolved state on mismatch and requires three sightings, last-8
density ≥.45, ≥.25 nat improvement over first/last two errors and recent
mean NLL ≤.6; `learning_progress_importance` uses the same permanent-admission
rule and additionally reads the supplied feedback bit to maintain a bounded
short-term response and report immediate feedback response without directly
admitting permanent memory. Recurrence and learning-progress rows record the
feedback bit for evaluation but their policies never read it.

From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.importance_policy_experiment audit --folder ../papers/results/open-world/importance-policy-comparison
```

Results (mean per seed): `recurrence` admits recurring useful (1.00, repeat
recognition 1.00) but also admits recurring nuisance and random distractors
(1.00 false admission each); it has no unresolved output and no feedback
response. `learning_progress` admits recurring useful (1.00, repeat 1.00) and
has 0.00 false admissions on nuisance, random distractors and one-off
foregrounds, with 100% unresolved coverage on nuisance/random/one-off
mismatches (0.92 on useful because recognition follows admission). The
importance extension preserves those permanent-memory outcomes (useful 1.00,
one-off 0.00) while adding 8.0 bounded feedback responses on recurring useful
blocks and 1.0 response on the one-off foreground at latency 1.0 step (0.00
feedback responses for the two mixture-only baselines). Immediate attention
is reported separately from permanent memory and repeat recognition.

This is a synthetic token/event comparison: recurring nuisance is operational
stochastic unpredictability, not semantic nuisance annotation, and feedback
is the only supplied relevance signal. No audio, deployed learner or semantic
relevance claim is made.
