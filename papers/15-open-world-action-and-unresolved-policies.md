# Action-conditioned prediction and unresolved-state policies

**Status:** Token/simulation continuation of
[paper 13](13-matched-context-change-audio.md) and
[paper 14](14-selective-temporal-model-expansion.md). Separate schemas and
archives; legacy dream/mood defaults and audio learners are untouched. All
five `ch-6w4.3.1` children and this `ch-6w4.3` comparison are complete; the
only remaining item in the parent epic is the physical bench task
`ch-6w4.5` documented in `HUMAN_TODO.md`.

## Temporal and action-conditioned prediction (ch-6w4.3.1.5)

The legacy dream predictor interpolates two randomly sampled stored vectors
and has no temporal or action history (`dream.predict_next`). A separate
token/action simulation compared it with bounded temporal transition models
on three conditions: stable partner response (`action -> token`), response
rule change at step 48, and increased exogenous noise after step 48. Exogenous
tokens followed a cyclic process; owned calls at steps 1,5,9,... cycled
actions 0,1,2 and produced delayed partner responses two steps later,
overwriting the exogenous token. Evaluation used seeds 5200–5209 (30 streams,
2,880 observations).

All predictors kept explicit bounded records (dream: up to 32 stored
one-hot vectors; temporal: 9 or 18 probability cells plus delay-2 action
history). Stable mean NLL was .767 for `temporal_action`, 1.130 for
`temporal_passive` and 2.511 for `dream_interpolation`; Brier was .481/.661/
.995. Action conditioning reduced NLL by .363 nats over passive temporal
prediction in the stable condition and by .211/.259 under response/nuisance
change. Learning progress (early minus late pre-change NLL) was .189 for
temporal action, .150 passive and .339 dream; nuisance deltas were .160
(action, increased exogenous noise), .084 (response rule change) and -.106
(stable). The dream baseline has no action history and its apparent early
error reduction is not mechanism adaptation. This is synthetic token
prediction only: it does not infer semantic relevance or change the legacy
dream/mood contract. Evidence:
`results/open-world/temporal-action-prediction/`.

## Information-seeking probe calls (ch-6w4.3.1.6)

A separate token/action benchmark compared passive listening, random probes
and hypothesis-directed calls under identical exogenous schedules, a shared
12-call budget and .05 nat call cost. User-owned calls at declared
opportunities can create a self-echo one step later and a partner response
three steps later; the observation likelihood models both channels separately
and the agent never sees the latent rule/echo mode. Conditions were stable,
partner-rule change at step 48 and echo-mode change at step 48; seeds
5500–5509 (90 streams, 96 steps each).

Passive listening gained 0 bits and adapted in 0/10 seeds; random probes used
11.8 calls, achieved 1.90 bits pre-change information gain (1.84 total), and
resolved partner/echo changes in 8/10 (median 15.5 steps) and 2/10 (median
34.5); hypothesis-directed calls used 11.6 calls, gained 1.83 bits pre-change
(1.79 total), and resolved partner/echo changes in 8/10 (median 8) and 3/10
(median 18). Echo-source observations averaged 6.4 with .38 echo-mode
accuracy for hypothesis-directed versus 5.2 with .29 for random; task costs
were 100.2/98.4/105.5 for hypothesis/random/passive in partner change and
92.1/93.1/105.5 in echo change. The probe benefit is simulation-only; no
semantic-relevance or physical microphone/echo-cancellation claim is made.
Evidence: `results/open-world/information-seeking-probes/`.

## Bounded unresolved state versus two-sighting admission (ch-6w4.3.1.4)

A token simulation on seeds 5700–5709 compared the current two-sighting rule
with a bounded unresolved-state policy under equal four-slot permanent/eight-
slot pending/four-step budgets. Conditions were unchanged, transient surprise,
sustained mismatch, irreducible IID noise and useful one-off with explicit
external feedback. The bounded policy emits an explicit unresolved state on
mismatch, requires sustained density and prediction-error improvement for
permanent admission, and separates immediate feedback response from memory.
It achieved 100% abstention coverage on transient/noise/one-off cases with no
false admissions and one-step response latency, admitted the sustained new
class after six observations, and reduced irreducible-noise false admissions
from 1.00/stream (two-sighting) to 0.00 with recognition risk .721 to .000;
feedback response latency was one step in both policies. This links the
mixture-only diagnostic in ch-6w4.10.9 to admission behaviour without
claiming semantic relevance; feedback is the only relevance signal. Evidence:
`results/open-world/unresolved-state-policy/`.

## Recurrence, learning-progress and one-off importance policies (ch-6w4.3)

A token-only comparison on seeds 7500–7509 (150 streams, 128 steps) matched
equal explicit budgets across three policies: recurrence (two separated
run-start sightings), learning-progress admission (three sightings, last-8
density ≥.45, ≥.25 nat improvement and recent NLL ≤.6) and the same
learning-progress rule plus a bounded one-off response fed by explicit
external feedback. Conditions were unchanged known symbols, recurring useful
novel blocks, recurring stochastic nuisance blocks, random distractors in a
middle phase, and a single one-off foreground with feedback one step later.
Recurrence admitted useful symbols with repeat recognition 1.00 but also
falsely admitted recurring nuisance and random-distractor symbols (1.00 false
admission per stream each), and gave no feedback response. Learning progress
kept useful admission and repeat recognition at 1.00 while giving 0.00 false
admissions on nuisance, random distractors and one-off foregrounds, with
unresolved coverage 1.00 on those mismatches (0.92 on useful because
recognition follows admission). Adding the importance response left permanent
memories unchanged (useful 1.00, one-off 0.00) and produced 8.0 bounded
feedback responses for recurring useful blocks and 1.0 for the one-off event
at latency 1.0; the mixture-only baselines never read the feedback bit.
Recurring nuisance is operational stochastic unpredictability rather than a
semantic nuisance label, and no audio or human-relevance claim follows.
Evidence: `results/open-world/importance-policy-comparison/`.

## References

References are inherited from
[paper 11](11-context-inference-and-model-mismatch.md) and
[paper 14](14-selective-temporal-model-expansion.md). This is an exploratory
engineering report, not a peer-reviewed paper.
