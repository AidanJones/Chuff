# Context inference and model mismatch before audio perception

**Status:** Initial development pilot executed and exactly replayed offline.
Across 120 streams, five predictors produce 172,800 prequential predictions
from 34,560 observed symbols. A fixed context bank adapts to a previously
learned rule; a richer temporal predictor handles an unsupported regularity
better than a first-order predictor. Neither result establishes audio
recognition, semantic relevance or discovery of new causal mechanisms.

## Motivation and hypotheses

[Paper 10](10-selected-features-and-background-reproducibility.md) found that
background could reproduce some stored acoustic-feature matches. The user's
subsequent notes suggested a broader distinction: an unfamiliar observation
and an incorrect model of the observation-generating process can require
different responses. A changed room, unfamiliar source, changed temporal
rule and unpredictable distractor should not automatically become equivalent
long-term memories.

Open-world learning separates detecting, characterising and adapting to
novelty [1, 2]. Context inference offers a limited adaptation mechanism:
changing belief over existing explanations can change predictions without
changing their parameters. PEARL studies probabilistic task inference in
meta-RL [3]; RMA studies learned adaptation for legged control [4]. The
simple predictor bank here reproduces neither algorithm and tests no
action-conditioned control.

The initial questions are:

- Does inference over pretrained contexts recover a known rule faster than
  one predictor whose transition parameters must change?
- Does additional temporal history help on a regularity absent from the
  context bank, without providing the same benefit on random observations?
- Do an explicit unexplained state and ordinary uncertainty behave
  differently, and can either identify the cause of a mismatch?

These are development questions. Verification fixtures and one inspected
development trajectory were already observed before the full batch. No
parameter search or post-batch threshold adjustment was performed, but this
is not a blinded or preregistered study. The broader research design and
task mapping are in
[`shared/open_world_audio_adaptation.md`](../shared/open_world_audio_adaptation.md).

## Observation task and controls

We deliberately remove audio perception first. Inputs are categorical
observations with known symbol identity, plus a separate corruption view.
They are oracle inputs for this diagnostic, not features available to a
waveform-only learner. There is no microphone, rendered acoustics, action,
importance feedback or permanent-memory admission in this experiment.

Each stream has three 96-observation phases. The initial and final phases
use cyclic rule A: `0,1,2`. The middle phase varies:

| Case | Middle observations | Purpose |
|---|---|---|
| Unchanged | A throughout | Null transition and false-rejection control |
| Known context | Rule B: `0,2,1` | Adapt using a pretrained alternative, then return to A |
| New symbol | `0,1,3` | Observation novelty in a reserved, previously unseen symbol slot |
| Unsupported rule | `0,1,2,0,2,1` | Same symbol marginals as A/B, but different temporal dependencies |
| Stochastic | IID uniform symbols 0,1,2 | Unpredictability without an unfamiliar symbol |
| One-off | A, with one symbol 3 at step 144 | Transient unfamiliar observation without a persistent regime change |

The unsupported sequence can also be described as rapid alternation of
known cycles. Its novelty is relative to this bank's fixed-context window
assumption, not proof of a new physical law. It is deterministic given two
previous symbols; a first-order predictor cannot express that dependency.
The fourth symbol occupies a preallocated slot: no model expands its
alphabet or discovers a new variable.

Two observation views share identical latent sequences: no corruption, or
a 0.02 probability of replacement with a uniformly selected symbol 0,1,2.
A replacement can equal the original symbol, so the actual changed-input
rate is lower than 0.02. Corruption draws and actual changes are saved
separately. This is categorical observation corruption, not acoustic SNR.
Latent stochastic draws and observation corruption use independent RNGs.

The saved protocol specifies training seeds 3100/3101, development seeds
3300–3309 and reserved seeds 3400–3429, with a separate RNG namespace.
Only development seeds were executed. Reserving new seeds does not make
these already observed rule families unseen mechanisms.

## Predictors and information boundaries

Known A and B transition tables each use 6,000 noisy training observations,
unit pseudocounts and a probability floor of 0.001. Symbol 3 is never
observed in training. The online models receive A training only; the banks
also receive B training. Their advantage on B therefore includes additional
prior knowledge and is not a fair equal-training-budget superiority claim.

| Predictor | Adaptation | Stored probability cells |
|---|---|---:|
| Frozen | A first-order table remains fixed | 16 |
| Online order 1 | Update the previous-symbol row after each observation | 16 |
| Online order 2 | Update the previous-two-symbol row | 64 |
| Bank 2 | Infer weights over fixed A and B tables | 32 |
| Bank 3 | Infer weights over A, B and a fixed uniform four-symbol component | 48 |

Online updates use rate 0.15 with the probability floor reapplied. The banks
recompute a sliding-window posterior from eight transition likelihoods.
Bank 2 has prior weights 0.5/0.5; Bank 3 has 0.49/0.49/0.02. A posterior
of at least 0.9 selects a component; otherwise the output is **uncertain**.
Selecting Bank 3's uniform component is called **unexplained**. That
component does not learn a new rule. Its name is not a diagnosis of noise.

Bank evidence histories add 16 or 24 likelihood cells, plus priors, weights,
token history and bookkeeping. The table counts are not total RAM usage.
Order 2 has four times the probability cells of order 1. These are explicit
representation comparisons; a matched-memory comparison remains future work.

Each predictor exposes only `observe(token)`. It returns probabilities
formed **before** processing the current token, then records its score and
updates state. Bank context labels/posteriors are reported after that
observation. Scenario names, phase boundaries, latent tokens and corruption
flags stay in the evaluator. A separate first-seen-symbol flag tests
observation novelty; it is not a relevance judgement.

## Scores and audit

The primary score is mean negative log probability of the next observed
symbol, in nats. Lower is better. The first two observations are excluded
from all methods' phase-zero scores so both history lengths have input.
New phases retain actual prior history; there is no oracle reset at a
boundary. Entropy, component/uncertain occupancy and first-seen steps are
saved alongside scores.

Known-context confirmation requires three consecutive confident B labels
after the A-to-B change, or A labels after a return. Separately, the loss
recovery criterion requires two consecutive 12-observation windows, each
within initial mean NLL plus 0.1. Its earliest possible confirmation is
24 observations. Unresolved cases remain null with explicit counts.

The recovery criterion asks whether initial predictability returns, not
whether a predictor has adapted optimally to stochastic data. IID symbols
0,1,2 have irreducible optimal NLL `log(3)`, approximately 1.099; they cannot
recover a near-zero deterministic score. The broad uniform four-symbol
component has NLL `log(4)`, approximately 1.386, on every observation.
Neither is evidence of semantic importance.

The archive includes row-level probabilities, exact executed source,
protocol, summaries, dependencies and hashes. The offline auditor regenerates
every latent/input stream and every prequential prediction, then recomputes
phase metrics and bootstrap intervals. This verifies exact deterministic
replay; it is not an independently implemented predictor. Tests also detect
altered predictions after their file hash is recomputed.

## Initial development results

Mean middle-phase NLL in the uncorrupted observation view is:

| Case | Frozen | Online 1 | Online 2 | Bank 2 | Bank 3 |
|---|---:|---:|---:|---:|---:|
| Unchanged | 0.030 | 0.020 | 0.020 | 0.030 | 0.030 |
| Known context | 4.218 | 0.424 | 0.411 | 0.215 | 0.206 |
| New symbol | 2.626 | 0.222 | 0.290 | 2.626 | 1.460 |
| Unsupported rule | 2.103 | 0.922 | 0.412 | 1.633 | 1.423 |
| Stochastic | 2.759 | 1.421 | 1.507 | 2.586 | 1.576 |
| One-off | 0.112 | 0.096 | 0.110 | 0.112 | 0.112 |

On known B, Bank 2 confirms the B label after eight observations and Bank 3
after nine. Their loss-recovery confirmations take 29 and 30 observations,
versus 63 and 64 for Online 1/2; the frozen predictor never meets the
criterion in the middle phase. These are distinct evidence requirements,
not interchangeable “detection times.” The noisy view gives mean middle
NLL 0.328/0.316 for the banks and 0.514/0.525 for the online predictors.

The banks do not solve the genuinely untrained symbol pattern. Online 1
learns its transitions; Bank 3 instead uses its broad unexplained component
for 91.7% of clean middle observations and retains mean NLL 1.460. Rejection
is not accommodation. All methods can flag a first encounter with symbol 3,
but no method in this pilot decides whether it deserves long-term memory.

For the balanced unsupported rule, Online 2 reduces clean middle NLL from
Online 1's 0.922 to 0.412. With corruption, the difference is −0.438 nats,
with a paired seed-bootstrap 95% interval [−0.473, −0.399]. On stochastic
input, the direction reverses: Online 2 is worse by +0.086 nats
[+0.069, +0.103] in the clean observation view and +0.102
[+0.082, +0.121] with corruption. A larger temporal representation helps on
this regularity while adding estimation/adaptation cost on random input.
It does not demonstrate an optimal complexity-selection policy.

Bank 3's clean unsupported-rule output is **uncertain for 93.75%** of middle
observations and explicitly unexplained for **0%**. On stochastic input,
unexplained occupancy is **76.7%**. With corruption those unexplained
occupancies are 5.5% and 75.3%. A single rejection count would conceal the
important distinction between diffuse belief and confident use of the
broad component. These outcomes depend on the window, priors, candidate
families and threshold; none is an automatic diagnosis of structural change.

Return scores also require care. After known B, clean return NLL is 0.073
for Frozen, 0.405 for Online 1, 0.080 for Online 2 and 0.205 for Bank 3.
Even Frozen has a return-minus-initial increase of 0.043, despite unchanged
parameters, because boundary histories differ. Bank 3's 0.174 increase
includes stale context belief. These aggregate deltas are not pure forgetting
measurements. Matched-history retention probes are tracked for the next study.

The report uses 10,000 paired seed-bootstrap draws conditional on fixed
training tables and designed rule families, without multiplicity correction.
Clean nonstochastic trajectories are identical across development seeds;
their degenerate intervals represent repeated deterministic demonstrations,
not precise estimates of generalisation to other worlds. Full noisy results,
censored recovery cases and per-seed values remain in the archive.

## Next experiments and project implications

The first measured result supports separating context inference, parameter
updates and representation choice. It does not justify changing Chuff's
live admission policy. Existing microphone learners, dream interpolation,
core memory and frozen acoustic studies remain unchanged.

Beads `ch-6w4.3.1.2` owns frozen replication, unseen rule families,
matched-history retention, confidence sensitivity, a standalone IID null
predictor and budget-matched comparisons; its executed archive and results
are reported in [paper 12](12-frozen-context-inference-replication.md). `ch-6w4.3.1.7` investigates when
to propose a richer temporal model rather than persist with an inadequate
bank or overfit random input. Those choices must be frozen before opening
reserved seeds.

`ch-6w4.3.1.3` subsequently bridged to paired audio with independently varied
background, channel and source identity, comparing waveform-only features with
this oracle-token diagnostic (paper 13). Unresolved-state admission
(`ch-6w4.3.1.4`) with mixture-only evidence (`ch-6w4.10.9`) and
temporal/action prediction, budgeted probe calls and importance/one-off
separation (`ch-6w4.3.1.5`/`.6`, `ch-6w4.3`) were subsequently completed in
paper 15; one-off responses remain scored separately from permanent memory.
Physical audio and self-echo work remains the open bench dependency in
`HUMAN_TODO.md` (ch-6w4.5).

No additional human input was needed for this pilot. Physical audio and
self-echo validation retain the dependencies in `HUMAN_TODO.md`.

## Evidence and references

The [protocol](data/context-token-protocol.json) and
[development archive](results/open-world/context-token-development/README.md)
provide exact replay commands. Python 3.11.15 and NumPy 2.4.6 were used.
All 169 software tests pass; the original grader remains a separate check
of legacy functionality, not a score for this research question.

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
