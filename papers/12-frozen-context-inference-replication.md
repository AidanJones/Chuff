# Frozen context-inference replication on reserved seeds and unseen rules

**Status:** Frozen protocol executed and exactly replayed offline.
Thirty reserved seeds (3400–3429), nine token cases and two corruption views
produce 540 streams, 155,520 observations and 1,399,680 prequential
predictions across nine predictors. The archive reproduces every input,
prediction, summary, interval and sensitivity entry. This remains categorical
token prediction only: no audio, waveform perception, memory admission,
semantic relevance or causal discovery is tested.

The protocol was frozen before the reserved seeds were opened; no parameter
was selected or retuned on them. The development pilot and its archive remain
unchanged and are still reported as development evidence in
[paper 11](11-context-inference-and-model-mismatch.md). These reserved seeds
are new seeds of already observed rule families, not new mechanisms. The
three unseen rule families were pre-specified in the frozen protocol; they
are designed tests of mismatch, not rules discovered from data.

## Motivation and relation to the development pilot

Paper 11 tested a fixed context bank and online order-1/order-2 predictors on
explicit symbols. It showed that context inference recovers a pretrained rule
faster than online parameter updates, that order-2 adapts better to one
balanced unsupported rule than order-1, and that the direction reverses on
stochastic symbols. It also identified cautions that the frozen replication
had to address before opening reserved seeds:

- `return_minus_initial_nll` mixes parameter/belief retention with boundary
  history differences; even an immutable predictor can show a nonzero
  return-minus-initial increase.
- Stochastic IID symbols 0,1,2 have irreducible optimal NLL `log(3)`, so
  failing to regain a near-zero deterministic NLL is not adaptation failure.
- The banks were not compared with fixed predictors given the same training
  data or with a simple seen-symbol IID null.
- "Uncertain" and explicit "unexplained" context labels must be reported
  separately, with common-threshold sensitivity rather than a single hard
  threshold.

The frozen experiment retains the pilot task, parameters and observed-family
definitions, and adds matched-history cloned-state probes, a pre-specified
threshold grid, a standalone IID-seen predictor, matched-memory/training-budget
fixed predictors, calibration metrics and three new rule families.

## Frozen protocol and predictors

Each stream has three 96-observation phases with cyclic rule A (`0,1,2`) in
initial and return phases. The middle phase uses one of six observed cases or
three unseen families:

| Family | Case | Middle observations | Purpose |
|---|---|---|---|
| Observed | `unchanged` | A throughout | Null transition and false-rejection control |
| Observed | `known_context` | B (`0,2,1`) | Adapt using a pretrained alternative, then return to A |
| Observed | `new_symbol` | `0,1,3` | Observation novelty in a reserved unseen symbol slot |
| Observed | `unsupported_rule` | `0,1,2,0,2,1` | Balanced higher-order rule absent from the banks |
| Observed | `stochastic` | IID uniform 0,1,2 | Unpredictability without a new symbol |
| Observed | `one_off` | A, with one symbol 3 at step 144 | Isolated unfamiliar observation |
| Unseen | `unseen_period4` | `0,1,2,1` | Pre-specified period-4 rule over seen symbols |
| Unseen | `unseen_balanced_order2` | `0,0,1,0,2,1,1,2,2` | Pre-specified de Bruijn order-2 rule over seen symbols |
| Unseen | `unseen_order3` | `0,1,1,1` | Pre-specified order-3 rule over seen symbols |

Each latent sequence has a clean view and a 0.02 categorical-corruption view
that replaces a symbol with a uniform 0,1,2 draw. A replacement may equal the
original symbol, so the observed change rate is lower than 0.02. Scenarios,
latent tokens, phase boundaries and corruption flags are evaluator-only.

Settings are fixed from the pilot protocol: alphabet 4, context window 8,
confidence threshold 0.9, online update rate 0.15, probability floor 0.001,
Bank 2 prior 0.5/0.5 and Bank 3 prior 0.49/0.49/0.02. Training uses seeds
3100/3101 and 6,000 noisy observations per A or B table.

| Predictor | Adaptation | Probability cells | Training observations |
|---|---|---:|---:|
| `frozen` | Order-1 A table fixed | 16 | 6,000 |
| `online_order1` | Update previous-symbol row | 16 | 6,000 |
| `online_order2` | Update previous-two-symbol row | 64 | 6,000 |
| `frozen_order2` | Fixed order-2 table trained on A only | 64 | 6,000 |
| `mixed_order1` | Fixed order-1 table trained on A and B | 16 | 12,000 |
| `mixed_order2` | Fixed order-2 table trained on A and B | 64 | 12,000 |
| `bank2` | Infer weights over fixed A and B tables | 32 | 12,000 |
| `bank3` | Infer weights over A, B and fixed uniform four-symbol component | 48 | 12,000 |
| `iid_seen` | Fixed uniform over training symbols 0,1,2 plus floor | 4 | 0 |

The banks add 16 or 24 context-window log-likelihood cells plus priors,
beliefs and bookkeeping. The cell counts and training-observation counts are
explicit representation/budget comparisons, not total RAM measurements. The
`mixed_*` and bank predictors see B in training, while online predictors see
only A training data; their differences are therefore prior-information
comparisons as well as inference/adaptation comparisons. The `iid_seen`
predictor is a null model with the optimal stochastic distribution but no
temporal learning.

Every predictor exposes only `observe(token)`, scores probabilities formed
before the current observation, then updates. No predictor receives a case
name, phase index or evaluator label.

## Scores, intervals and probes

The primary score is prequential mean negative log probability in nats, lower
is better. The first two observations of each phase are excluded from phase
scores so both history lengths have input; phase transitions retain actual
history with no oracle reset. Reports also include predictive entropy, Brier
score, `nll_minus_entropy` (positive when realized loss exceeds model entropy,
negative when predictions are underconfident) and confident-context occupancy.

Known-context confirmation requires three consecutive confident labels of the
middle rule after the A-to-B change and of A after the return. Recovery
requires two consecutive 12-observation windows within initial mean NLL plus
0.1. The stochastic case additionally reports recovery relative to the
irreducible `log(3)` optimum and `middle_minus_optimal`; a deterministic
near-zero recovery criterion is not interpreted as necessary there.

At the first return-phase step, each predictor is compared with a deep copy of
its end-of-initial-phase state whose token history is replaced by the actual
current history. Both copies then observe the return stream in lockstep. The
matched-history delta (`actual phase-2 NLL - clone phase-2 NLL`) isolates
parameter/belief retention from boundary-history effects; `return_minus_initial_nll`
is retained only for continuity with paper 11.

All intervals use 10,000 paired seed-bootstrap draws (seed 1803), conditional
on fixed training tables and designed rules. Clean deterministic trajectories
are identical across seeds, so their zero-width bootstrap intervals are
repeated deterministic demonstrations rather than estimates of generalization
to new mechanisms. No multiplicity correction is applied.

## Observed families: reserved seeds

Mean middle-phase NLL in the uncorrupted view:

| Case | frozen | online_order1 | online_order2 | frozen_order2 | mixed_order1 | mixed_order2 | bank2 | bank3 | iid_seen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| unchanged | 0.030 | 0.020 | 0.020 | 0.018 | 0.708 | 0.031 | 0.030 | 0.030 | 1.100 |
| known_context | 4.218 | 0.424 | 0.411 | 3.335 | 0.709 | 0.075 | 0.215 | 0.206 | 1.100 |
| new_symbol | 2.626 | 0.222 | 0.290 | 3.061 | 2.920 | 3.063 | 2.626 | 1.460 | 3.036 |
| unsupported_rule | 2.103 | 0.922 | 0.412 | 2.040 | 0.709 | 1.409 | 1.633 | 1.423 | 1.100 |
| stochastic | 2.851 | 1.429 | 1.511 | 2.174 | 1.915 | 2.506 | 2.697 | 1.574 | 1.100 |
| one_off | 0.112 | 0.096 | 0.110 | 0.114 | 0.778 | 0.127 | 0.112 | 0.112 | 1.160 |

With 0.02 observation corruption:

| Case | frozen | online_order1 | online_order2 | frozen_order2 | mixed_order1 | mixed_order2 | bank2 | bank3 | iid_seen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| unchanged | 0.164 | 0.182 | 0.132 | 0.119 | 0.766 | 0.175 | 0.164 | 0.167 | 1.100 |
| known_context | 4.158 | 0.510 | 0.523 | 3.283 | 0.760 | 0.205 | 0.332 | 0.325 | 1.100 |
| new_symbol | 2.651 | 0.379 | 0.418 | 2.995 | 2.901 | 3.032 | 2.659 | 1.476 | 2.985 |
| unsupported_rule | 2.148 | 0.965 | 0.527 | 2.053 | 0.763 | 1.474 | 1.689 | 1.447 | 1.100 |
| stochastic | 2.863 | 1.399 | 1.497 | 2.174 | 1.916 | 2.517 | 2.703 | 1.567 | 1.100 |
| one_off | 0.241 | 0.254 | 0.216 | 0.209 | 0.834 | 0.263 | 0.241 | 0.244 | 1.160 |

The observed deterministic cases replicate paper 11's development pattern,
as expected for deterministic trajectories with fixed training tables.
On clean `known_context`, Bank 3 reaches NLL 0.206 versus 0.411/0.424 for
online order-2/order-1 and 4.218 for frozen. Bank 2 and Bank 3 confirm the B
label after 8 and 9 observations and recover the loss criterion after 29 and
30; online order-1/order-2 recover after 63 and 64 observations. With
corruption, confirmation remains 8/9 and bank recovery 29/29 versus 50/55 for
online order-1/order-2.

The matched-budget fixed predictors show that pretrained context inference is
not the only way to exploit the same A/B training information. On clean
`known_context`, `mixed_order2` (64 cells trained on A and B) reaches NLL
0.075, better than both banks (0.215/0.206), while `mixed_order1` (16 cells)
is 0.709. With corruption `mixed_order2` is 0.205 versus 0.325/0.332 for the
banks. Yet `mixed_order2` fails on `new_symbol` (3.063 clean) and remains
far behind online order-2 on `unsupported_rule` (1.409 versus 0.412). A
fixed richer table cannot select a context it was not trained on.

## Novelty, mismatch, stochasticity and occupancy

Bank 3's explicit rejection state and ordinary uncertainty remain distinct.
On clean `new_symbol`, Bank 3 uses its broad unexplained component for 91.67%
of middle observations and is uncertain for 3.12%, keeping NLL at 1.460;
Bank 2 has no unexplained component, is confident in A for the novel symbol
case and has NLL 2.626. Online order-1/order-2 learn the new transitions and
reach 0.222/0.290. Thus rejection is not accommodation of the new symbol.

On clean `unsupported_rule`, online order-2 improves over online order-1 by
0.510 nats (0.412 versus 0.922; deterministic zero-width paired interval).
With corruption the paired difference is −0.438 nats [−0.462, −0.410].
Bank 3 is uncertain for 93.75% of clean middle observations and explicitly
unexplained for 0%; its NLL is 1.423, close to the broad four-symbol
component's `log(4) ≈ 1.386`. Bank 2 is uncertain for 30.21% and has NLL
1.633. On `stochastic`, the direction reverses: online order-2 is worse than
order-1 by +0.082 nats [+0.067, +0.097] clean and +0.097 [+0.081, +0.113]
with corruption. The standalone `iid_seen` predictor attains NLL 1.100
(optimal `log(3) = 1.0986`, difference +0.001) and beats every adaptive
predictor. Relative to the optimal reference, online order-1 recovers in
27/30 seeds (median 54 observations), online order-2 in 17/30 (median 77),
and Bank 3 in 0/30; `iid_seen` trivially meets the optimal-window criterion
at 24 observations in all seeds.

On stochastic middle observations, Bank 3's clean occupancy is 79.44%
unexplained and 13.61% uncertain (with corruption 80.3% unexplained and
13.5% uncertain), versus 93.75% uncertain and 0% unexplained on the clean
balanced unsupported rule. A single "rejected" count would conflate diffuse
belief with confident use of the broad component.

## Pre-specified unseen rule families

Middle-phase mean NLL for the three unseen families, reported separately from
new seeds of observed families:

| Case | Corruption | frozen | online_order1 | online_order2 | frozen_order2 | mixed_order1 | mixed_order2 | bank2 | bank3 | iid_seen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| unseen_period4 | 0.00 | 2.051 | 0.578 | 0.316 | 2.199 | 0.709 | 2.112 | 0.858 | 1.324 | 1.100 |
| unseen_balanced_order2 | 0.00 | 2.849 | 1.525 | 0.711 | 2.647 | 1.852 | 2.054 | 3.702 | 1.463 | 1.100 |
| unseen_order3 | 0.00 | 3.073 | 0.700 | 0.652 | 2.534 | 2.490 | 3.294 | 2.548 | 1.448 | 1.100 |
| unseen_period4 | 0.02 | 2.083 | 0.650 | 0.422 | 2.200 | 0.764 | 2.147 | 0.997 | 1.351 | 1.100 |
| unseen_balanced_order2 | 0.02 | 2.855 | 1.481 | 0.820 | 2.625 | 1.847 | 2.064 | 3.552 | 1.494 | 1.100 |
| unseen_order3 | 0.02 | 3.048 | 0.739 | 0.712 | 2.514 | 2.457 | 3.258 | 2.558 | 1.448 | 1.100 |

Online order-2 improves over order-1 on `unseen_period4` by −0.261 nats
clean and −0.228 [−0.244, −0.213] with corruption, and on
`unseen_balanced_order2` by −0.814 clean and −0.661 [−0.697, −0.624] with
corruption. The improvement on `unseen_order3` is small (−0.048 clean;
−0.027 [−0.040, −0.013] noisy): the order-2 context table already predicts
most transitions of `0,1,1,1`, so an order-3 label does not imply a large
order-2 deficit on this short cycle. Even on the two families where order-2
helps most, its NLL remains far from the deterministic floor. On clean
`unseen_period4`, online order-2 reaches the deterministic recovery criterion
in 30/30 seeds (median 69 observations), but the other unseen families rarely
or never meet it (with corruption, `unseen_balanced_order2` 7/30 for
order-2, median 87; `unseen_order3` 0/30). No fixed-context bank meets the
recovery criterion on any unseen family.

Bank 3 does not learn any of the unseen families. On clean `unseen_period4`
it is 92.71% uncertain and 0% unexplained with NLL 1.324; on
`unseen_balanced_order2` it is 94.79% unexplained and 1.04% uncertain with
NLL 1.463; on `unseen_order3` it is 93.75% unexplained with NLL 1.448.
Bank 2 is 91.67% uncertain on `unseen_period4` and `unseen_order3`, but only
32.29% uncertain on `unseen_balanced_order2` (NLL 3.702) while being
confidently wrong for much of the middle phase. The higher NLL of Bank 3
relative to online order-2 on all three unseen families is an explicit
limitation of a fixed candidate bank, not evidence of structural model
revision. Conversely, online order-2's gains are parameter adaptation within
its existing table family, not discovery of a new model class.

## False switches and threshold sensitivity

At the primary confidence threshold 0.9, Bank 2's clean middle false-switch
rate is 4.2% on `known_context`, 100% on `new_symbol`, 69.8% on
`unsupported_rule`, 83.4% on `stochastic`, 67.7% on
`unseen_balanced_order2`, and 8.3% on `unseen_period4`/`unseen_order3`.
Bank 3's corresponding rates are much lower where its broad component is
active: 3.1% `known_context`, 5.2% `new_symbol`, 6.2% `unsupported_rule`,
6.9% `stochastic`, 4.2% `unseen_balanced_order2`, 7.3% `unseen_period4` and
4.2% `unseen_order3`. For `known_context`, the small nonzero rate reflects
the first observations after the A-to-B change before the posterior
confirms B; phases are scored from the start without an oracle reset.

The pre-specified threshold grid (0.6–0.99) changes the balance between
confident labels, uncertainty and explicit unexplained state. For Bank 3 on
clean `unsupported_rule`, lowering the threshold to 0.6–0.7 produces 30.2%
unexplained occupancy, 0% uncertain and a 69.8% false-switch rate; threshold
0.8 gives 30.2% unexplained, 33.3% uncertain and 36.5% false switch; at
0.9–0.99 it becomes 93.8% uncertain, 0% unexplained and 6.2% false switch.
On `new_symbol`, threshold 0.6 gives 93.8% unexplained and 5.2% false
switch, while 0.99 gives 61.5% unexplained and 33.3% uncertain with the same
5.2% false switch. No threshold is uniformly best, and the primary 0.9
setting was not changed after seeing these results.

## Parameter sensitivity and matched-history retention

The pre-specified parameter grid varied context window (4, 16) and online
update rate (0.05, 0.3), with primary settings unchanged. For Bank 3 clean
`known_context`, window 4 gives NLL 0.127 (16 gives 0.359) versus 0.206 at
window 8; on clean `stochastic`, window 16 gives 1.533 (4 gives 1.778)
versus 1.574; on clean `unseen_period4`, window 4 gives 0.908 versus 1.324.
Longer windows increase unexplained occupancy on several unseen/stochastic
cases (for example Bank 3 `unseen_period4` unexplained rises to 84.4% at
window 16), while shorter windows can make the bank more uncertain. For
online predictors, raising update rate from 0.05 to 0.3 reduces clean
`known_context` NLL from 0.898 to 0.285 (order-1) and 0.889 to 0.266
(order-2), and lowers clean `unsupported_rule` order-2 from 0.780 to 0.257
(order-1 rises from 0.974 to 1.010), but worsens `stochastic` from 1.474 to
1.570 and 1.559 to 1.609 respectively. Faster adaptation trades improvement
on learnable shifts against overreaction on random input. Full grids are in
the archive.

The matched-history probe separates stale belief/parameters from boundary
history on clean `known_context`:

| Predictor | `return_minus_initial_nll` | Matched-history probe delta | Probe phase-2 NLL |
|---|---:|---:|---:|
| frozen | 0.043 | 0.000 | 0.073 |
| online_order1 | 0.383 | 0.322 | 0.083 |
| online_order2 | 0.060 | 0.015 | 0.065 |
| bank2 | 0.182 | 0.139 | 0.073 |
| bank3 | 0.174 | 0.132 | 0.073 |
| mixed_order2 | 0.045 | 0.000 | 0.076 |

For the immutable `frozen` predictor, the 0.043 return-minus-initial gap is
entirely boundary history (probe delta 0). For Bank 3, 0.132 of its 0.174
gap is retained stale context belief after matching token history; the
remaining ~0.042 is boundary history. Online order-1's larger 0.322 probe
delta reflects overwritten A parameters after middle B. With corruption the
same ordering holds (for example Bank 3 probe delta 0.127 and online order-1
0.271 on `known_context`). The probe confirms that aggregate return deltas
are not pure forgetting.

## Calibration and summary of evidence

Brier scores and `nll_minus_entropy` are saved per phase. On clean
`unchanged`, Bank 3 has Brier 0.001 and `nll_minus_entropy` −0.130, whereas
on clean `unsupported_rule` its Brier is 0.755 and `nll_minus_entropy`
+0.585; on `new_symbol` Brier 0.758 and `nll_minus_entropy` +0.139; on
`stochastic` Brier 0.833 and +0.379; on `unseen_balanced_order2` Brier 0.780
and +0.148. The broad component and fixed tables remain miscalibrated on
regimes outside their assumption, even when their explicit unexplained or
uncertain labels are informative. Online order-2 has lower Brier and NLL than
Bank 3 on the unseen deterministic families, but its calibration is also
imperfect on stochastic input.

Taken together, the reserved-seed replication supports four narrow claims:

1. Fixed context inference recovers a pretrained alternative quickly and
   replicates across new seeds of an observed family, reducing NLL compared
   with online parameter updates; but a matched-budget fixed order-2 table
   trained on the same A/B data can beat the banks on that same case.
2. A richer online temporal representation (order-2) helps on one balanced
   unsupported rule and on two designed unseen rule families, while hurting on
   stochastic symbols. The benefit is representation/adaptation trade-off,
   not a universal complexity ranking.
3. Explicit unexplained state and ordinary uncertainty are distinct outcomes
   whose occupancy and false-switch rate depend on threshold and window; a
   fixed context bank rejects many unfamiliar regimes without learning them.
4. Matched-history probes separate stale belief/parameter retention from
   boundary histories; the stochastic optimum `log(3)` and the standalone
   `iid_seen` null prevent misreading stochastic predictability as failure to
   regain deterministic NLL.

## Limits and next experiments

These are explicit-symbol diagnostics, not audio results. The reserved symbol
slot is preallocated; no model creates a new symbol or widens its alphabet.
The three unseen rule families were specified by the experimenter, not
discovered, and all use the existing alphabet. Bank `unexplained` is a
model-relative rejection state, not proof of randomness or structural
novelty. Probability-cell counts and training-observation counts are
representation contrasts, not total memory or compute. The 30 reserved seeds
are new seeds of observed rule families; clean deterministic trajectories
repeat across seeds, so their bootstrap intervals have zero width. No
multiplicity correction is applied to the sensitivity grids.

No learner policy, admission rule, waveform feature extractor or original
Chuff default changes as a result. Beads `ch-6w4.3.1.2` is completed.

The remaining programme tasks stay separate: `ch-6w4.3.1.3` renders matched
paired audio to compare perception with inference failure;
`ch-6w4.3.1.4` defines bounded unexplained-state behaviour and separates
attention from permanent admission; `ch-6w4.3.1.5` compares
temporal/action-conditioned prediction with dream interpolation;
`ch-6w4.3.1.6` evaluates budgeted information-seeking probes; and
`ch-6w4.3.1.7` tests selective expansion to richer temporal hypotheses when
fixed contexts remain inadequate. Mixture-only admission evidence remains
`ch-6w4.10.9`. Physical audio and self-echo validation retain their existing
dependencies in `HUMAN_TODO.md`.

## Evidence and reproduction

The frozen protocol is
[`data/context-token-replication-protocol.json`](data/context-token-replication-protocol.json);
its archive is
[`results/open-world/context-token-replication/`](results/open-world/context-token-replication/README.md),
which preserves the executed source, unmodified pilot sources, protocol,
manifest hashes, raw observations, per-stream summary, report, threshold
sensitivity and parameter sensitivity. From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.audit_context_replication ../papers/results/open-world/context-token-replication
```

The auditor replays all 540 streams and 1,399,680 predictions, recomputes
summaries, bootstrap intervals and sensitivity grids, and verifies hashes and
recorded Python 3.11.16 / NumPy 2.4.6 versions. All 221 software tests pass.
The development archive remains at
[`results/open-world/context-token-development/`](results/open-world/context-token-development/README.md)
and is not relabelled as held-out evidence.

References are inherited from [paper 11](11-context-inference-and-model-mismatch.md):

1. Kejriwal et al. (2024). *Challenges, evaluation and opportunities for
   open-world learning*. Nature Machine Intelligence 6, 580–588.
   [Publisher/DOI](https://doi.org/10.1038/s42256-024-00852-4).
2. Cruz et al. (2025). *Open issues in open world learning*. AI Magazine
   46(2), e70001. [Primary article](https://doi.org/10.1002/aaai.70001).
3. Rakelly et al. (2019). *Efficient Off-Policy Meta-Reinforcement Learning
   via Probabilistic Context Variables*. ICML, PMLR 97, 5331–5340.
   [Primary publication](https://proceedings.mlr.press/v97/rakelly19a.html).
4. Kumar et al. (2021). *RMA: Rapid Motor Adaptation for Legged Robots*.
   RSS. [Primary manuscript](https://arxiv.org/abs/2107.04034).

Codex assisted with design, implementation, execution, auditing and drafting.
Aidan Jones retains responsibility for interpretation. This is an exploratory
engineering report, not a peer-reviewed paper.
