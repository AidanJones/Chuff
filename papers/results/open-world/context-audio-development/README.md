# Matched context-change audio development archive

This archive contains 160 streams (8 cases × 10 development seeds 3500–3509
× 2 kinds: positive source schedule or matched no-target control), 16,000
one-second windows and 7,680 post-warmup event windows. Six token predictors
(`frozen`, `online_order1`, `online_order2`, `bank2`, `bank3`, `iid_seen`)
are evaluated under two observation arms: evaluator-only oracle tokens and
token observations decoded from mixture audio by a fixed waveform frontend.
The archive stores 92,160 prequential predictor records, row-level waveform
observations, evaluator-only source tokens/parameters, source-deletion probe
outcomes, per-stream summaries, aggregate report and complete example windows.

`input/protocol.json` preserves the frozen development protocol. It fixes
three procedural source categories (`chime`, `rise`, `fall`), complete 1 s
episodes after 4 background-only warmup windows, three 32-token phases
(A/B/A with pre-specified unsupported and stochastic middle controls),
independent schedule/source/background/channel RNGs, source-identity profiles
disjoint between training and evaluation, 0 dB pre-channel input SNR, and
changes at step 36. Conditions are `unchanged`, `known_context`,
`unsupported_rule`, `stochastic`, `background_change`, `channel_change`,
`source_change` and `joint_change`; every condition has a matched no-target
control. The waveform frontend and training templates are recorded in
`templates.json` and the manifest hashes all source, protocol, input, output
and example files.

From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.audit_context_audio ../papers/results/open-world/context-audio-development
```

The auditor regenerates every training template, scene, mixture waveform
observation, waveform-token decision, evaluator probe, predictor record,
summary, aggregate report and markdown table, and verifies source/input/output
hashes, linear component recombination and example files.

Interpretation cautions:

- Procedural sources and room/microphone approximations are designed
  diagnostic stimuli, not natural recordings or calibrated room acoustics.
- Training and evaluation source identities use disjoint profile indices, but
  categories remain the same three designed source classes.
- The waveform frontend is intentionally fixed and simple; abstention leaves
  the context predictor state unchanged, so background-change degradation is
  an availability/observation failure, not evidence of context mislabeling.
- Source-change shift factors intentionally move pitch outside the training
  identity range; it demonstrates a perception failure masquerading as
  unexplained context, not a claim about natural within-category variation.
- Oracle tokens, regime labels, phase boundaries, clean stems and probes never
  enter the waveform learner; they are evaluator-only fields.
- No-target and source-deletion controls observed zero false token emissions;
  a zero observed rate does not establish zero risk in other environments.
- Development seeds are observed design evidence, not a frozen reserved
  evaluation or a deployment/admission result.
