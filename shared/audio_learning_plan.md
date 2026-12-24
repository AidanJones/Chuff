# Chuff's audio learning algorithm — review and plan

This is the review + priority plan for "Chuff's audio learning algorithm":
the whole loop by which Chuff learns from acoustic input, and the research
programme around it. It complements [open_world_audio_adaptation.md](open_world_audio_adaptation.md)
(which scopes the context-inference programme) and
[research_backlog.md](research_backlog.md) (which scopes the background/
channel/novelty tracks).

Everything here is grounded in the code and the beads issue tracker; issue
ids are `ch-*` ids. All audio-learning work is tracked there — this
document does not duplicate it, it sequences it.

## 1. Scope and interpretation

"Chuff's audio learning algorithm" is read broadly (all of the following,
in priority order) because the repo contains several candidate algorithms
in flight, not one. If you meant only one of them, say so and this
document's priority order is the thing to change.

The algorithm is the closed loop:

```
capture -> frame -> spectral evidence (frontend) -> novelty/admission
       -> bounded memory -> recognition of recurrence -> call selection
       (+ adaptation layers) -> open-world inference (token-level, on top)
```

It decomposes into five fronts:

| Front | Code | Question it asks |
| --- | --- | --- |
| P — perception | `audio.py`, `attention.py`, `band_attention.py`, `gain_attention.py`, `guarded_gain.py`, `published_attention.py`, `streaming_stft.py` | How much of the waveform is event, and in which spectral/band/time region? |
| L — learning | `attention.py`, `memory.py`, `dream.py`, `mood.py` | Which observed sounds are new, and which recurrences are confirmed? |
| A — adaptation | `adaptive_gain.py`, `gain_attention.py`, `guarded_gain.py`, `world.py` (channel model) | How must the audio view change when the environment changes? |
| O — open-world inference | `context_prediction.py`, `shared/open_world_audio_adaptation.md` | Which latent process explains the observation sequence? |
| C — comms / repertoire | `comms.py`, `sim/call_dsl.py`, babbling/grounding demos | Which call should be said, and does it reinforce? |

Design boundaries that hold across all fronts (from
[open_world_audio_adaptation.md](open_world_audio_adaptation.md) and the
issue descriptions):

- Learners consume waveform/spectral evidence only. No labels, no clean
  stems, no scenario/regime names enter learner inputs. Evaluator-only
  probes (source deletion, feature ablation, region extraction) are
  computed outside the learner.
- Observation novelty, nuisance context, temporal dynamics, action
  consequences, representation mismatch, stochastic variation and
  relevance are kept as separate questions with separate mechanisms.

## 2. Review

### 2.1 Architecture map (what exists)

**Capture.** Real-mic capture is `audio.capture_clip()` (sounddevice);
the sim worlds (`sim/world.py`, `scene.py`) synthesise the same kind of
input. For real mic use, `selective.py`'s `SelectiveController` wires
foreground-only capture: it requires a `ForegroundLearner` listener
(not the legacy MFCC memory), takes an optional mood sink, and
returns an optional learning cue to the caller — it does not mix in
the legacy voice/dream features and plays nothing.

**Legacy path (whole-clip MFCC + KNN).** `audio.extract_mfcc()`
computes one time-averaged MFCC vector per clip (coefficient 0 is
computed and dropped — with cosine distance it makes every clip look
alike regardless of pitch/timbre). `memory.EmbeddingStore` is a cosine
KNN store with novelty thresholds
(`NOVELTY_THRESHOLD_LOW=0.4`, `NOVELTY_THRESHOLD_HIGH=0.7`,
`RECOGNITION_THRESHOLD=0.2`) and `eviction="fifo"`/`"recency"`.
This is the "historical" baseline; the sim demos keep it for comparison.

**Foreground discovery learner** (`attention.ForegroundLearner`).
Mixture-only background estimation (frequency-specific, from previous
windows plus a quantile-corrected lower-power estimate of the current
window), excess detection with duration/flatness rules, residual
mel-band energy in three ordered temporal parts, bounded candidate
memory, and a rule that a similar event must recur after at least one
intervening window without that candidate before admission to long-term
prototype memory.

**Experimental frontends (opt-in, distinct feature schemas, each with
paired comparisons in the sim harness):**
- `band_attention.BandForegroundLearner` — band-relative evidence for
  events masked in whole-window energy; reuses the bounded,
  recurrence-confirmed prototype memory.
- `gain_attention` — full-band causal gain compensation
  (`CausalRMSNormalizer`, `SpectralGainForegroundLearner`,
  `CalibratedGainForegroundLearner`). Not PCEN, not source separation.
- `guarded_gain.GuardedGainForegroundLearner` — holds a confirmed
  proposal until its stored vector has current support (corroboration
  of NEW memories using a compensated audio view).
- `published_attention` — PCEN (librosa 0.11, deliberately scaled
  magnitudes, persistent `zi`/`zf`) and MCRA (Cohen/Berdugo2002
  recursions, explicit three-bin weights) learners.
- `streaming_stft.ContinuousSTFT` — versioned (`chuff.continuous-stft.v1`),
  unpadded, chunk-invariant framing; emits a frame when its last
  sample arrives; frame ownership/timestamps explicit.

**Open-world inference baselines** (`context_prediction.TokenPredictor`):
token-only prequential predictors (frozen, online order 1/2, context
banks) over an alphabet of 4 (three trained symbols + one reserved
unseen slot).

**Comms / repertoire** (`comms.Repertoire`: `play_call`,
`closest_call`, `reinforce`, `decay`), `sim/call_dsl.py`, babbling and
grounding demos.

**Mood/dream** (`mood.py`, `dream.py`) — free-energy-style surprise on
top of whatever feature representation is in use.

### 2.2 Already-simulated audio assets (the "simulated work" you
pointed at)

These exist and are the development testbed for the algorithm work:

- `sim/tones.py` — sine tones, linear chirps, white noise, mix.
- `sim/world.py` — sound library (doorbell, kettle_whistle, phone_ring,
  car_horn, dog_bark, bird_call) with frequency jitter; `Environment`
  (present/hear/transmit), 4th-order Butterworth `lowpass_filter`
  (frequency-dependent loss), distance attenuation.
- Procedural scenes: `scene.py` (continuous room),
  `modulation_scene.py` (independent spectrum/channel/modulation
  factors), `transition_scene.py` (matched changing-background
  scenes), `varied_scene.py` (factorized stressors),
  `independent_scene.py` (independent pitch/time interventions).
- Supporting experiments: `one_off_experiment.py`,
  `overlap_controls.py`, `channel_experiment.py`.
- Recorded assets: `recorded_catalog.py` (pinned, attributed ESC-10
  catalog with provenance and source-disjoint folds),
  `recorded_scene.py`, `recorded_experiment.py`,
  `published_experiment.py` (frozen PCEN/MCRA comparison).
- Harness discipline (from the sim guides): development vs evaluation
  seed separation; observed seeds are evidence, not a reusable held-out
  set; every comparator receives the exact same mixture (paired
  audio, never a nominal seed); labels/event flags reach the scorer
  only after waveform-only decisions; raw traces + provenance hashes;
  new output directory per run.

### 2.3 Tracked work (bd)

The central [result archive index](../papers/results/README.md) maps every directory under `papers/results/` to its paper section and reproduction/audit pointer.

All audio-learning work is tracked in bd under the `ch-6w4*` hierarchy
(plus the phase-2 comms items `ch-51`, `ch-61`, `ch-62`, `ch-64`).
Status snapshot:

| Epic | Title | State |
| --- | --- | --- |
| `ch-6w4` | Evaluate recorded and heavily masked foreground sounds beyond tonal novelty | open only for hardware bench task `ch-6w4.5` (all software children closed) |
| `ch-6w4.1` | Build a held-out recorded foreground and background benchmark | closed (catalog, integration, extended speech/footsteps/alarms catalog, active-support calibration) |
| `ch-6w4.3` | Compare recurrence with learning-progress and one-off importance policies | closed (`ch-6w4.3.1` context/action/unresolved/info-seeking/expansion programme closed across papers 11–15) |
| `ch-6w4.7` | Compare masked-event frontend with PCEN and adaptive noise estimation baselines | closed (PCEN/MCRA adapters, matched-budget comparison, continuous-STFT framing evaluation, MCRA drift diagnosis) |
| `ch-6w4.10` | Stabilize foreground identity across source variation and reject modulated ambience | closed (all software children `.10.1`–`.10.10` complete; procedural and recorded-speech archives audited; defaults unchanged) |
| `ch-6w4.11` | Advance audio learning from procedural simulations to recorded generalization and hardware validation | open next-stage epic: `ch-6w4.11.1` full-duration recorded benchmark, `.11.2` integrated learner evaluation, `.11.3` robustness evaluation, `.11.4` bench harness and `.11.7` archive index are closed; `.11.6` feedback and `.11.5` post-bench write-up remain |
| phase 2 comms | learnable call duration/bandwidth (`ch-51`), repertoire tie-break (`ch-64`), DSL mining (`ch-61`), transport-vs-discovery caution (`ch-62`) | open; babbling (`ch-53`) and the DSL itself (`ch-60`) are closed |

Closed work that must not be redone: token pilot and context replication
(`ch-6w4.3.1.1`, `ch-6w4.3.1.2`), matched context-change audio
(`ch-6w4.3.1.3`), unresolved-state policy comparison (`ch-6w4.3.1.4`),
temporal/action prediction (`ch-6w4.3.1.5`), information-seeking probes
(`ch-6w4.3.1.6`), selective model expansion (`ch-6w4.3.1.7`), recurrence vs
learning-progress/importance policy comparison (`ch-6w4.3`), PCEN/MCRA
adapters and matched-budget comparison (`ch-6w4.7.1`, `ch-6w4.7.2`),
continuous-STFT framing evaluation (`ch-6w4.7.3`), MCRA drift diagnosis
(`ch-6w4.7.4`), recorded catalog/integration/extended catalog/active-support
calibration (`ch-6w4.1.*`), feature-probe infrastructure and replay
(`ch-6w4.10.8.*`), fixed-region attribution (`ch-6w4.10.8.3`), mixture-only
admission diagnostic (`ch-6w4.10.9`), pitch/duration-tolerant matching
integration (`ch-6w4.10.10`) and sustained foreground tracking (`ch-6w4.6`),
localization controls, the frame-to-window adapter (`ch-6w4.7.3.2`),
babbling (`ch-53`) and the call DSL itself (`ch-60`).

### 2.4 Validation status

Python suite passes after the final batch: `cd python && uv run --no-sync
python -m unittest discover -s tests -q` → 287 tests OK (plus the unittest
subsuite/audit checks). The physical capture/self-echo bench task `ch-6w4.5`
remains open and is documented in `HUMAN_TODO.md`; its reproducible harness
(`ch-6w4.11.4`, `python/src/chuff_mpu/sim/capture_bench.py` and
`CAPTURE_BENCH.md`) is prepared, but software simulation cannot satisfy the
hardware acceptance criteria.

## 3. Priority order

Principles: (1) finish in-flight foundations before new features;
(2) every new method needs the dev/eval split, paired audio, raw
traces and provenance; (3) the waveform-only loop must be stable
before the open-world inference programme and the comms track, which
build on top of it.

### P0 — frame the stream into learners

Completed in this batch: the stateful PCEN/MCRA frontends and
continuous-STFT work now use explicit timestamped framing with
chunk-invariance and boundary tests; learner integration gives each frame
one owner with explicit decision latency, smoothing and within-window floor
semantics (`ch-6w4.7.3.2` closed). This unblocked the completed MCRA
onset-to-repeat drift diagnostic (`ch-6w4.7.4`) and the closed `ch-6w4.7`
baseline comparison; see paper 08.

### P1 — real recorded audio testbed + direct frontend baselines

Completed in the current batch: extended recorded catalog (`ch-6w4.1.3`),
active-support SNR calibration (`ch-6w4.1.4`), and the PCEN/MCRA matched-
budget/continuous-framing/MCRA-drift studies (`ch-6w4.7.*`). The recorded-speech aligned-matcher follow-up is archived in
`papers/results/masked-events/aligned-learner-recorded-evaluation/`; a
footsteps/sustained-alarm recorded scene would be a new protocol, not an open
blocker for this programme.

### P2 — make identity robust to environment change

- `ch-6w4.10` — all software children closed: modulation-robust noise
  estimation and calibration stress (`ch-6w4.10.4.*`), pitch-tolerant
  evaluator matching (`ch-6w4.10.6`), candidate provenance and feature
  probes including fixed-region attribution (`ch-6w4.10.7.*`,
  `ch-6w4.10.8.*`), mixture-only admission diagnostic (`ch-6w4.10.9`), and
  integrated aligned/multi-exemplar learner matching with procedural and
  recorded-speech fresh evaluations (`ch-6w4.10.10`).
- `ch-6w4.6` — sustained foreground tracking evaluation completed (long-alarm
  detection .523->.961 at -6 dB extended, boundary later-episode identity
  +.19/.21, zero stationary-control false admissions; small 0 dB repeat
  identity tradeoff documented).

### P3 — open-world inference programme, then comms

- `ch-6w4.3.1` children completed across papers 11–15: context
  replication (`.1.2`), matched context-change audio (`.1.3`), bounded
  unresolved state (`.1.4`), temporal/action-conditioned prediction
  (`.1.5`), information-seeking probes (`.1.6`) and selective model
  expansion (`.1.7`). Parent `ch-6w4.3` policy comparison is closed.
- Phase 2 comms: `ch-51` (learnable call duration/bandwidth — needed
  before the compression-vs-redundancy question is testable),
  `ch-64` (repertoire tie-break), `ch-61` (DSL mining; blocked
  until the MFCC-cosine fitness discriminates structure from bulk
  envelope). Babbling (`ch-53`) is closed.

### Already-done, do not redo

Token pilot, frozen reserved-seed context replication (paper 12), matched context-change audio bridge (paper 13) and selective temporal-model expansion (paper 14), PCEN/MCRA adapters, matched-budget frontend comparison,
continuous-STFT framing primitives, recorded catalog + integration,
feature-probe infrastructure, localization controls, the
Babbling/grounding/two-unit findings recorded in
[research_backlog.md](research_backlog.md).

## 4. Ground rules for any new experiment

- Development and evaluation seed ranges are disjoint; observed
  seeds are evidence, never a reusable untouched held-out set.
- Every comparator gets the exact same mixture (paired audio), not
  nominal seeds.
- Labels, event flags and ground truth reach the scorer only after
  the waveform-only decision.
- No clean stems, target labels or removal probes enter learner
  inputs; probes are evaluator-only.
- Save raw traces + provenance hashes; results must be exactly
  replayable.
- Aggregate intervals use paired bootstrap resamples; a zero
  bootstrap range after zero observed admissions does not prove
  zero risk.
- New output directory per run; existing paper results are never
  overwritten.

## 5. Immediate next actions

1. `ch-6w4.7.3.2` — connect the `ContinuousSTFT` frames to an opt-in
   learner schema (primitives and tests already exist). **Done** —
   adapter in `python/src/chuff_mpu/continuous_frame_windows.py`,
   tests in `python/tests/test_continuous_frame_windows.py`,
   semantics documented in `python/src/chuff_mpu/STREAMING_STFT.md`.
2. `ch-6w4.1.3` — extend the recorded catalog (speech, footsteps,
   sustained alarms); this is the testbed for the frontend baselines.
   **Done** — `python/src/chuff_mpu/sim/extended_catalog.py` and
   `papers/data/extended-recorded/` (20 clips, pinned/disjoint).
3. `ch-6w4.10.6` / `ch-6w4.10.10` — pitch-tolerant identity matching and
   integrated learner follow-up. **Done** — evaluator-side comparison
   (`pitch_alignment_experiment.py`), opt-in
   `aligned_foreground.AlignedBandForegroundLearner`, fresh procedural
   archive and recorded-speech archive using the extended catalog; see
   paper 05 and `results/masked-events/aligned-learner-*`.
4. `ch-6w4.3.1.2` — freeze and replicate the token pilot on reserved
   seeds with unseen rule families, matched-history probes and sensitivity
   grids. **Done** — paper 12 and
   `papers/results/open-world/context-token-replication/`.
5. `ch-6w4.3.1.3` — render matched context-change audio and isolate
   perception from inference failures. **Done** — paper 13 and
   `papers/results/open-world/context-audio-development/`.
6. `ch-6w4.3.1.7` — selective model expansion with complexity, switching
   and IID-null controls. **Done** — paper 14 and
   `papers/results/open-world/context-selective-expansion/`; the remaining
   open-world children (`.1.4`, `.1.5`, `.1.6`) and policy comparison are
   also complete in papers 14–15 and their result archives.

Validation command for the python track: `cd python && uv run --no-sync
python -m unittest discover -s tests -q` (272 tests OK).
