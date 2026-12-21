# Matched context-change audio: isolating perception from inference failures

**Status:** Development-only paired audio diagnostics executed and exactly
replayed offline. Across 160 streams (8 cases × 10 development seeds ×
positive/no-target control), 16,000 one-second windows and 7,680 post-warmup
event windows produce 92,160 prequential predictor records under oracle-token
and waveform-only observation arms. Waveform learners receive mixture audio
only. The archive regenerates every source template, scene window, waveform
decision, probe and summary.

This bridges the explicit-token diagnostics of
[paper 11](11-context-inference-and-model-mismatch.md) and
[paper 12](12-frozen-context-inference-replication.md) to complete audio.
It does not test waveform recognition of real recordings, semantic relevance,
permanent memory admission or causal discovery. Its question is narrower:
when a waveform-only actor must predict a temporal source rule, which failures
come from perceiving the source token and which come from context inference?

## Motivation and design question

Paper 12 showed that a fixed context bank recovers a pretrained source-order
rule faster than online parameter updates, while an explicit `unexplained`
state mostly rejects unfamiliar rules without learning them. Those results
used oracle symbols, so a listener could not distinguish a context-inference
failure from an upstream failure to identify the sound category.

The bridge therefore renders identical source schedules under four kinds of
change, crossing them with temporal-rule changes:

- **Background change:** a persistent change in background colour, hum/fan
  content and level at the middle-phase boundary.
- **Channel/reverberation change:** an independent room impulse response and
  microphone band-pass at the middle-phase boundary.
- **Source-identity change:** the same source category sequence rendered with
  shifted pitch and changed harmonic/decay parameters outside the training
  identity range, starting at the middle phase.
- **Temporal-rule change:** the middle phase switches from cyclic A `0,1,2` to
  pretrained B `0,2,1` (known context), an unsupported balanced rule, or IID
  stochastic symbols.

A fifth combined condition (`joint_change`) applies the temporal-rule change
together with all nuisance changes. Every condition has a matched no-target
control stream (background only). The same scene schedule and environment RNG
seed are paired across nuisance conditions, so before the change boundary the
audio is bit-identical; after it, only the declared factors differ.

## Paired scene protocol

Each post-warmup one-second window contains one complete procedural source
episode after four background-only warmup windows. The three source categories
are `chime` (double decaying tone pair), `rise` (rising chirp) and `fall`
(falling chirp). They are explicitly synthetic diagnostic stimuli, not
recorded calls. Each phase has 32 tokens: initial A, a middle rule, and return
A. Consequently each positive stream has 4 + 3 × 32 = 100 windows; no-target
controls have the same windows but no source events.

The scene has independent RNG streams for schedule, source occurrence,
background and channel. A per-stream source-identity profile sets pitch,
harmonic, decay and duration. Training identities use profile indices from a
separate `train` namespace (8 profiles, 8 training scenes); evaluation seeds
3500–3509 use a disjoint `evaluation` namespace (6 profiles). Source-change
and joint-change scenes multiply pitch by a seed/environment-derived factor
in 1.22–1.34 or its reciprocal (0.75–0.82), outside the training identity
pitch range, and alter harmonic/decay/duration parameters from step 36 on.

The audio chain is a continuous overlap-add room impulse response followed by
a persistent microphone band-pass filter. Reference background is coloured
noise with hum and slow drift; changed background switches to a different
colouring, fan tone, modulation and level jump. Changed channel switches to
an independently generated room impulse response and microphone pass-band
while preserving continuous state and linear stem accounting. Input source
active-interval SNR is 0 dB before the room/microphone channel. Every stream
uses `collect_stems=True`; evaluator checks require mixture = background +
all sources and mixture = current source + without-current-source to within
floating-point error.

The eight cases are:

| Case | Middle token rule | Change at step 36 |
|---|---|---|
| `unchanged` | A | None |
| `known_context` | B (`0,2,1`) | Temporal rule only |
| `unsupported_rule` | `0,1,2,0,2,1` | Temporal rule only |
| `stochastic` | IID uniform 0,1,2 | Temporal rule only |
| `background_change` | A | Background nuisance only |
| `channel_change` | A | Room/microphone nuisance only |
| `source_change` | A | Source-identity nuisance only |
| `joint_change` | B | All three nuisances plus temporal rule |

## Waveform-only frontend and observation boundary

A single fixed waveform frontend consumes only a mono 16 kHz mixture clip.
It computes a 512-point STFT (160-sample hop, 32 mel bands), estimates a
within-clip low-quantile floor, updates a persistent exponential background
estimate (`rate 0.15`, subtraction factor 2), gates active band excess
(`ratio ≥ 0.8`, duration ≥ 0.06 s, span ≤ 0.75 s, spectral flatness ≤ 0.35),
and forms a 96-dimensional embedding from three equal temporal segments of
square-root-normalized band excess. During the first four windows it reports
`calibrating` and does not emit tokens.

Source templates are three normalized class centroids fitted before
evaluation from mixture-only training streams (8 training seeds/environments
and disjoint training identity profiles; no clean stems). At evaluation the
frontend computes cosine similarity against templates; it emits a token only
when the best similarity is at least 0.55, with a softmax posterior
(`temperature 0.10`), otherwise it reports `uncertain`, `background` or
`unstructured`. Tokens, regime names, phase indices, source parameters and
clean stems never enter `observe()`.

The same six context predictors from paper 12 are run in two paired arms:

- **Oracle arm:** consumes evaluator true source tokens as its observed token
  (the idealized token diagnostic of papers 11–12).
- **Waveform arm:** consumes only the token emitted by the waveform frontend
  on the mixture. When the frontend abstains, the predictor receives no
  observation and keeps its prior state.

Predictions are scored prequentially against the true source token before the
current observation updates the predictor; the first two event windows of
phase 0 are excluded from summary scores, matching the token pilot. Context
bank confirmation requires three consecutive confident labels; recovery
requires two consecutive 12-observation windows within initial mean NLL plus
0.1. All intervals use paired seed bootstrap over 10 seeds (10,000 draws,
seed 1803), conditional on fixed procedural synthesis.

Two evaluator-only controls are recorded:

1. **Matched no-target controls:** for every case and seed, a background-only
   stream with the same nuisance changes. Waveform token emissions are false
   positives; all 0 of 7,680 post-warmup control windows emit a token in this
   development run.
2. **Source-deletion probes:** before each positive event, a deep copy of the
   frontend state observes the counterfactual waveform with the entire current
   source episode removed (background and prior room tails retained). Only
   the actual mixture advances the learner. All 7,680 positive-window probes
   report `background` and emit no token in this run; zero observed emissions
   do not establish zero risk for other signals.

## Reference and temporal-rule results

Mean middle-phase prequential NLL in positive streams:

| Case | Arm | frozen | online_order1 | online_order2 | bank2 | bank3 | iid_seen |
|---|---|---:|---:|---:|---:|---:|---:|
| unchanged | oracle | 0.159 | 0.196 | 0.228 | 0.159 | 0.159 | 1.100 |
| unchanged | waveform | 0.172 | 0.215 | 0.240 | 0.172 | 0.172 | 1.100 |
| known_context | oracle | 4.264 | 1.108 | 1.084 | 0.577 | 0.555 | 1.100 |
| known_context | waveform | 4.237 | 1.097 | 1.095 | 0.591 | 0.569 | 1.100 |
| unsupported_rule | oracle | 2.142 | 1.210 | 1.079 | 1.793 | 1.590 | 1.100 |
| unsupported_rule | waveform | 2.142 | 1.209 | 1.073 | 1.797 | 1.585 | 1.100 |
| stochastic | oracle | 2.661 | 1.768 | 1.820 | 2.690 | 1.762 | 1.100 |
| stochastic | waveform | 2.674 | 1.750 | 1.805 | 2.702 | 1.745 | 1.100 |
| background_change | oracle | 0.159 | 0.196 | 0.228 | 0.159 | 0.159 | 1.100 |
| background_change | waveform | 0.590 | 0.580 | 0.626 | 0.590 | 0.590 | 1.100 |
| channel_change | oracle | 0.159 | 0.196 | 0.228 | 0.159 | 0.159 | 1.100 |
| channel_change | waveform | 0.198 | 0.254 | 0.271 | 0.198 | 0.198 | 1.100 |
| source_change | oracle | 0.159 | 0.196 | 0.228 | 0.159 | 0.159 | 1.100 |
| source_change | waveform | 2.386 | 2.100 | 1.723 | 2.150 | 1.667 | 1.100 |
| joint_change | oracle | 4.264 | 1.108 | 1.084 | 0.577 | 0.555 | 1.100 |
| joint_change | waveform | 3.000 | 2.352 | 1.873 | 2.402 | 1.911 | 1.100 |

Waveform-only token perception by phase (rate per scored event window across
seeds; conditional accuracy is correct/emitted):

| Case | Phase | Emitted | Correct | Wrong | Abstain | Conditional accuracy |
|---|---:|---:|---:|---:|---:|---:|
| unchanged | 1 | 0.997 | 0.997 | 0.000 | 0.003 | 1.000 |
| known_context | 1 | 0.997 | 0.994 | 0.003 | 0.003 | 0.997 |
| unsupported_rule | 1 | 0.997 | 0.994 | 0.003 | 0.003 | 0.997 |
| stochastic | 1 | 1.000 | 0.997 | 0.003 | 0.000 | 0.997 |
| background_change | 1 | 0.884 | 0.884 | 0.000 | 0.116 | 1.000 |
| channel_change | 1 | 0.994 | 0.991 | 0.003 | 0.006 | 0.997 |
| source_change | 1 | 0.647 | 0.309 | 0.338 | 0.353 | 0.412 |
| joint_change | 1 | 0.459 | 0.206 | 0.253 | 0.541 | 0.374 |

Three separated patterns emerge:

1. **Clean perception preserves the token-context findings.** Under unchanged
   audio and under A/B/A known-context audio, the frontend emits a token on
   ~99.7% of middle windows and is correct with conditional accuracy 0.997.
   Oracle and waveform arms give nearly identical context results: Bank 3
   known-context middle NLL is 0.555 (oracle) versus 0.569 (waveform), paired
   difference +0.014 [−0.026, 0.055]; online order-1 difference −0.011
   [−0.050, 0.021]. Bank 3 confirms B after a median of 8 observations in
   both arms and recovers the loss criterion at median 29 in both (oracle
   10/10 seeds, waveform 9/10). On the unsupported rule, Bank 3 middle NLL is
   1.590 oracle versus 1.585 waveform with 84.4%/82.2% uncertain occupancy;
   online order-2 is 1.079/1.073. On stochastic symbols, `iid_seen` is 1.100
   in both arms and beats adaptive predictors. Thus these context-inference
   and representation comparisons were not artefacts of source perception on
   this fixture.
2. **Background change causes availability failure without mislabeling.**
   With a persistent background change, middle-window emission falls to 88.4%
   (phase 2: 91.6%), all emitted tokens remain correct (conditional accuracy
   1.000), and abstention rises to 11.6%. Because abstention leaves the
   context predictor state unchanged, NLL rises for every adaptive predictor:
   Bank 3 from 0.159 to 0.590 (difference +0.431 [0.197, 0.758]), online
   order-1 by +0.384 [0.169, 0.700]. Bank 3 recovery is resolved in only 3/10
   waveform seeds versus 10/10 oracle seeds (median 25 where resolved). This
   is an observation-availability cascade, not a temporal misclassification.
3. **Channel change is much milder for this frontend than background or
   source change.** Despite substantial changes to room/microphone response,
   middle emission is 99.4%, conditional accuracy 0.997, and Bank 3 NLL rises
   only from 0.159 to 0.198 (+0.039 [0.000, 0.078]); online order-1 rises
   +0.058 [0.009, 0.112]. Bank 3 recovery resolves in 7/10 waveform seeds
   versus 10/10 oracle. The relative invariance reflects the frontend's
   normalized temporal band profile and is a property of this diagnostic, not
   a general claim that channel changes are harmless.

## Source-identity and combined failures

The source-identity shift produces the dominant perception failure. In the
middle phase, emission is 64.7%, correct token rate is only 30.9%, wrong
tokens are 33.8% and abstention is 35.3% (conditional accuracy 0.412).
Conditional on emitted tokens, the confusion matrix is heavily biased away
from the held-out shifted sources: chime is emitted correctly 39 times,
confused as rise 13 and fall 14; rise is confused as chime 37 times and
correct 33; fall is confused as chime 38 times and correct 27 (counts pooled
over 10 seeds, middle phase). All emitted tokens remain part of the actual
learner stream, so wrong source identities propagate into context banks as
spurious evidence.

The ideal-token arm is unaffected because the latent source schedule is
still A/A/A: unchanged, `background_change`, `channel_change` and
`source_change` all have identical oracle NLLs (Bank 3 0.159; online order-1
0.196). The waveform arm, facing the same latent token schedule, diverges
sharply: Bank 3 middle NLL is 1.667 versus 0.159 oracle, paired difference
+1.508 [1.139, 1.831]; online order-1 is +1.904 [1.380, 2.335]; online
order-2 is +1.495 [1.105, 1.831]. Bank 3 waveform uncertainty is 7.5% and
explicit unexplained occupancy rises to 51.6% (oracle 0%/0%), and recovery
resolves in only 1/10 waveform seeds (median 31 where resolved) versus 10/10
oracle seeds (median 25). A perception failure has therefore produced an
apparent `unexplained` context state even though temporal inference was
given the same cyclic rule it already knew.

`joint_change` combines the known-context B rule with all three nuisance
changes. Its oracle arm matches `known_context` exactly (Bank 3 NLL 0.555,
confirmation median 8, recovery median 29 in 10/10 seeds), while the waveform
arm collapses further: emission 45.9%, correct 20.6%, wrong 25.3%, abstention
54.1%, conditional accuracy 0.374. Bank 3 middle NLL is 1.911 versus 0.555
oracle, paired difference +1.356 [1.116, 1.598]; online order-2 difference is
+0.789 [0.682, 0.914]. Bank 3 waveform explicit unexplained occupancy is
42.8% (uncertain 14.7%); confirmation of B resolves after a median 12
observations in only 2/10 seeds, and recovery resolves 0/10 waveform seeds
versus 10/10 oracle seeds.

## Interpretation, controls and limits

The central finding is that a single observed outcome — high NLL or a bank
moving to `unexplained` — can arise from either upstream perception failure
or temporal model mismatch. The paired oracle-token arm removes source
perception and leaves the latent rule visible; the waveform arm includes a
fixed frontend with explicit abstention, so token errors and missing
observations can be counted separately from context-bank state. In this
development batch:

- Clean/known-context, unsupported-rule and stochastic token findings
  survive waveform perception nearly unchanged.
- Background change causes abstention-driven prediction loss without wrong
  tokens and without learner mislabeling.
- Out-of-range source-identity change causes wrong-token and abstention
  cascades that raise NLL and trigger unexplained context despite a known
  temporal rule.
- The combined condition compounds temporal-rule adaptation with perception
  loss; its oracle arm still succeeds, localizing the extra failure to the
  observation path.

These are development diagnostics, not a frozen reserved evaluation. The
procedural sources are only three designed categories, the frontend is a
single fixed template model, and only one pre-channel SNR was tested. Training
and evaluation identity namespaces are disjoint, but the categories remain
the same; the source-identity shift is intentionally outside the training
pitch range and shows a failure mode rather than natural within-category
generalization. The no-target and source-deletion controls observed zero
false token emissions, but all streams use the same synthetic synthesiser and
zero observed counts do not prove zero risk elsewhere. No admission policy,
waveform feature extractor, original Chuff default or semantic relevance
claim changes as a result.

Beads `ch-6w4.3.1.3` is completed. Remaining programme work stays separate:
`ch-6w4.3.1.4` owns bounded unresolved-state behaviour and separation of
immediate attention from permanent admission (still dependent on
`ch-6w4.10.9` mixture-only evidence); `ch-6w4.3.1.5` compares
temporal/action-conditioned prediction with dream interpolation;
`ch-6w4.3.1.6` evaluates budgeted information-seeking probes; and
`ch-6w4.3.1.7` tests selective expansion to richer temporal hypotheses when
fixed contexts cannot explain a learnable rule. Physical audio and self-echo
checks retain their dependencies in `HUMAN_TODO.md`.

## Evidence and reproduction

The frozen development protocol is
[`data/context-audio-protocol.json`](data/context-audio-protocol.json); the
archive is
[`results/open-world/context-audio-development/`](results/open-world/context-audio-development/README.md).
It preserves executed source, unmodified token-predictor dependencies,
protocol, templates, manifest hashes, row-level observations, per-stream
summaries, aggregate report, markdown table and complete example windows in
both positive and no-target kinds. From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.audit_context_audio ../papers/results/open-world/context-audio-development
```

The auditor replays all 160 streams, regenerates training templates and
waveform token decisions, verifies every predictor record, probe, hash,
summary, report and example recombination, and checks Python 3.11.16 / NumPy
2.4.6. All 230 software tests pass. References are inherited from papers
11–12:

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
