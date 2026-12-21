# Open-world audio adaptation in Chuff

This research design translates the user's discussion notes about incomplete
world models into experiments that fit Chuff. The central distinction is
between an unfamiliar observation and a change in the process producing
observations. A novel sound, changed room response, changed background and
changed call-response rule need not require the same adaptation.

This is a research programme, not a claim that Chuff has causal reasoning,
semantic understanding or general structural model revision. Beads
`ch-6w4.3.1` owns the programme; the issue database owns task status and
dependencies. [Paper 11](../papers/11-context-inference-and-model-mismatch.md)
records the initial experiment and findings;
[paper 12](../papers/12-frozen-context-inference-replication.md) reports the
frozen replication on reserved seeds and pre-specified unseen rule families;
[paper 13](../papers/13-matched-context-change-audio.md) bridges to matched
complete audio scenes comparing waveform-only tokens with idealized tokens.

## Distinctions the experiments should preserve

| Change | Chuff example | Evidence to measure |
|---|---|---|
| Observation novelty | Previously unobserved sound | First encounter, later recognition, duplicate identities |
| Nuisance context | Room/channel or ambient modulation changes | Recovery, background admissions, retained identities |
| Temporal dynamics | Familiar sounds follow a new sequence | Prequential prediction error and adaptation latency |
| Action consequences | Same call now has a different echo or reply | Action-conditioned prediction and hypothesis tests |
| Representation mismatch | Current model family cannot explain a regular pattern | Unresolved state, richer-model comparison, residual structure |
| Stochastic variation | Irreducibly random distractors | Predictive uncertainty and learning progress |
| Relevance | Predictable alarm or useful one-off event | Explicit task/feedback outcome, independent of novelty |

Prediction error alone does not identify which row applies. Multiple
mechanisms can produce the same observations. Calling a state “unexplained”
is a statement about the available models, not proof that the world has
acquired a new causal mechanism. Learning progress can help distinguish a
learnable pattern from persistent unpredictability, but cannot by itself
decide what matters to the robot.

## Adaptation architecture to investigate

Maintain separate channels for observation novelty, predictive mismatch,
context uncertainty and task relevance. Immediate attention, temporary
evidence collection and permanent memory should have separate decisions.
Repeated nuisance may be predictable; an important one-off may never recur.

A context-conditioned predictor can be written as
`p(observation[t+1] | history[t], action[t], context[t])`. In a first passive
experiment there is no action input. Context inference updates a belief over
available explanations. Slower parameter learning changes a predictor;
introducing a richer model family is another intervention entirely. Report
which of these mechanisms actually operates in each experiment.

The current adaptive-gain learner already provides a limited example of
history-based mode selection. It should remain a baseline. The current dream
predictor interpolates random stored embeddings; it does not learn temporal
transitions. A temporal/action-conditioned successor needs a separate schema
and comparison rather than silently changing those historical defaults.

## First experiment: isolate inference from perception

The initial development pilot uses observed symbols representing perfectly
resolved categories, with a separate categorical-corruption view. It contains
no audio. This deliberately tests temporal inference before a microphone or
feature extractor can obscure its failure modes. Symbols are explicit oracle
inputs for this diagnostic only; they must not enter a future waveform-only
learner.

Three 96-observation phases give an A/middle/A sequence. Controls include no
change, a pretrained context B, a new symbol, a balanced higher-order rule,
IID observations and one isolated unfamiliar symbol. First-order and
second-order online predictors are compared with a frozen predictor and
fixed context banks, with and without an explicit unexplained component.
Parameters are fixed for the full development batch; small verification
fixtures are already observed. This is not a blinded or preregistered study.

Save probabilities before each observation-driven update. Score subsequent
observations with log loss, context confidence and retained prediction after
return. Report the evidence required to confirm recovery, with unresolved
cases censored explicitly. All methods consume only the same observed token.
Ground-truth regimes, latent sequences and corruption flags are evaluator
fields. No inference uses a scenario name, phase boundary or change label.

Known context selection is not arbitrary novelty adaptation. The symbol
alphabet has a reserved unused slot; this is not open-ended class creation.
The richer predictor has a larger table, so its comparison does not establish
superiority at equal memory. The initial seed intervals are conditional on
the designed rules; new seeds alone do not test unseen mechanisms.

## Research sequence and existing project connections

| Beads issue | Scope |
|---|---|
| `ch-6w4.3.1.1` | Document this design, run and audit the development token pilot, start paper 11 |
| `ch-6w4.3.1.2` | Freeze choices, use reserved seeds, and separately test unseen rule families and matched budgets — completed in paper 12 |
| `ch-6w4.3.1.3` | Bridge to matched full-waveform scenes and compare inference with perception failures — completed in paper 13 |
| `ch-6w4.3.1.4` | Define bounded unresolved-state behaviour; separate attention and permanent admission |
| `ch-6w4.3.1.5` | Compare temporal/action-conditioned prediction with dream interpolation |
| `ch-6w4.3.1.6` | Compare passive, random and information-directed probe calls under a call budget |
| `ch-6w4.3.1.7` | Select richer temporal hypotheses when fixed contexts remain inadequate, with noise and complexity controls |

The frozen replication in paper 12 adds three narrow results. On reserved
seeds, Bank 3 still recovers the pretrained B rule in 8–9 observations and
beats online order-1/order-2 on middle-phase NLL, but a matched-budget fixed
`mixed_order2` table trained on the same A/B data beats both banks on that
case (clean NLL 0.075 versus 0.206/0.215). Online order-2 helps on the
balanced unsupported rule and two designed unseen rule families while
hurting on stochastic input; the standalone `iid_seen` null is near optimal
`log(3)` and beats every adaptive predictor there. Bank 3 mostly uses
uncertainty for the balanced unsupported rule (93.75%) and the period-4
unseen family (92.71%) but explicit unexplained state for new-symbol,
stochastic, balanced-order-2 and order-3 cases; it rejects without adapting.
Matched-history probes show that return-minus-initial gaps mix stale belief
or overwritten parameters with boundary history (immutable `frozen` has a
0.043 gap despite zero probe delta). These remain oracle-token diagnostics;
none of them changes waveform perception, admission policy or relevance.

The matched audio bridge in paper 13 adds three development observations on
160 procedural streams (positive/no-target controls, disjoint training and
evaluation identity profiles, independent RNGs, source-deletion probes).
When perception is clean, the oracle-token and waveform-token arms nearly
agree on known-context, unsupported-rule and stochastic cases (Bank 3
known-context middle NLL 0.555 versus 0.569; `iid_seen` 1.100 in both);
background change instead causes abstention-driven NLL loss (Bank 3 waveform
0.590, 11.6% abstention) without wrong tokens; and out-of-range source
identity change causes wrong tokens and abstention that make Bank 3 jump to
51.6% unexplained occupancy and 1.667 NLL despite the unchanged temporal
rule. Matched no-target and all 7,680 source-deletion probes emitted no token.
Thus a high NLL or unexplained label can come from upstream perception loss,
not only temporal model mismatch; these remain procedural-stimulus
development diagnostics, not real-recording or admission results.

These scopes extend the existing learning-progress/one-off task `ch-6w4.3`.
Mixture-only candidate/background evidence remains `ch-6w4.10.9`; no clean
stem or token result substitutes for its admission validation. Fixed-region
source interventions, continuous STFT integration, active-support calibration
and real-source diversity retain their existing tasks. Physical cue-echo
and capture checks remain in `HUMAN_TODO.md`; the token pilot needs no new
human input.

## Literature and claim boundaries

Open-world learning separates novelty detection, characterisation and
adaptation; a novelty score alone does not establish those capabilities.
[Kejriwal et al. (2024)](https://doi.org/10.1038/s42256-024-00852-4) and
[Cruz et al. (2025)](https://doi.org/10.1002/aaai.70001) supply the framing.
[PEARL](https://proceedings.mlr.press/v97/rakelly19a.html) demonstrates
probabilistic latent-task inference in meta-RL;
[RMA](https://arxiv.org/abs/2107.04034) demonstrates learned rapid adaptation
for legged control. Neither establishes arbitrary model revision in Chuff,
and the simple context bank here is not a reproduction of either algorithm.

Learning-progress, curiosity and random-feature novelty references already
discussed in paper 10 remain relevant. JEPA-style representations and
large-scale RL are later alternatives whose cost should be justified by a
failure a smaller benchmark can demonstrate. No claim about V-JEPA 2 is
required for the initial experiment.
