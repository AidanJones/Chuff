# Calibrating Acoustic Masking After the Channel and Testing Current-Source Dependence

**Aidan Jones — 25 October 2026, exploratory engineering report with Codex assistance**

## Result

Earlier Chuff experiments set foreground SNR before room and microphone
filtering. This is not generally the SNR the listener receives. With a nominal
−6 dB input target, this study's reference evaluation spans **−11.30 to +0.33 dB**
after the channel, with median −4.49 dB. Matching current-source/residual SNR
to −6 dB after filtering lowers calibrated-gain localized repeat recognition
from 46.5% to 34.2%. Independent pitch and duration transforms further expose
identity instability. Identical-prior-state source-removal probes distinguish
new-source dependence from background attention and earlier echoes.

This completes the measurement work in ch-6w4.9. It does not establish source
separation in recorded audio or semantic importance. Models are unchanged;
the simulator and evaluation become more explicit.

## Linear components and SNR definitions

`SceneConfig.collect_stems=True` optionally renders ambient background and
injected sources separately through the **same** room impulse response and
microphone IIR filter. Each component retains its own continuous overlap-add
tail and filter state. Their sum matches the original mixture to float32
precision. Enabling collection leaves the ordinary mixture bit-identical on
the tested fixture. No component reaches the learning interface.

The simulator also renders the current source's response from zero channel
state and subtracts it from the full mixture. This removes only the current
emission while retaining every earlier source and background response,
including microphone IIR history. It differs from replaying an all-background
trajectory and avoids assuming that a finite room-tail flag bounds all echoes.

Both SNR definitions use the original active source interval, before any
tail extension. **Input SNR** is current source versus ambient background
before filtering. **Post-residual SNR** is the current source's filtered
response versus the source-removed residual after filtering, before learner
preprocessing. The residual includes earlier source tails. A separate
post-channel source-versus-ambient SNR is recorded too. None is whole-response
energy over an infinite IIR tail or a calibrated physical-room measurement.

For `snr_reference="post_residual"`, linearity permits scaling the current
source to the target using its filtered response and the already-existing
residual. This does not update channel history twice. The real mixture is
then rendered once with that source level. It is a synthetic mixture-design
operation, not an oracle supplied to the learner. Ideal floating-point channels
do not model microphone saturation, acoustic nonlinearities or power limits.

## Independent source factors

The earlier resampling intervention changed pitch and duration together.
Here reference, pitch-only, duration-only and independent pitch+duration cases
use separate parameter streams. Pitch ratio is log-uniform 0.85–1.15;
duration multiplier is uniform 0.8–1.2, capped so the source fits within
0.94 s. Requested and applied factors are both retained, since the cap changes
the duration distribution for long alarms.

The implementation uses [librosa 0.11 pitch shifting](https://librosa.org/doc/0.11.0/generated/librosa.effects.pitch_shift.html)
and [time stretching](https://librosa.org/doc/0.11.0/generated/librosa.effects.time_stretch.html),
with FFT 1024 and hop 256. Pitch shifting preserves sample count; stretch rate
is the reciprocal of the desired duration multiplier. Sinusoidal fixtures
verify shifted frequency at unchanged duration and stretched duration at
unchanged frequency. Phase-vocoder/resampling artifacts are part of these
interventions; they do not reproduce natural differences between speakers,
animals or objects. Factory labels remain evaluator class proxies, and large
transforms may make their identity assumptions ambiguous.

## Identical-state source-deletion probes

Immediately before each foreground observation, the evaluator deep-copies the
learner. The copy receives the current-source-removed waveform, then is
discarded. The real learner receives the original mixture and continues.
Both begin from identical background estimates, candidate/prototype memories,
gain profile and mode choice. Tests verify that enabling probes does not
change the complete real decision trajectory.

Saved probe outcomes include attention, selected region, prototype ID and
whether the current evaluator class is recognised without the new emission.
The latter can reflect earlier same-class echoes or a background match;
it is not automatically semantic error. Status/ID change also does not capture
every possible internal feature change. This is a current-source intervention
in the explicit linear simulator, not a field causal-importance claim.

## Fixed evaluation

Development seeds 1500–1501 validate the pipeline; fresh seeds 1600–1609
evaluate unchanged original, quiet-band and calibrated-gain learners. Each
stream has 120 windows, varied room/microphone and background parameters,
slow modulation and a halfway fan/level change. Eight positive conditions
cross the four source transforms with the two −6 dB SNR references; a ninth
condition is pure background. Three methods receive each identical mixture.
All source labels/schedules match across positive conditions. There is no
method selection or tuning on these evaluation seeds.

The local plan and freeze record are `channel-protocol.json` and
`channel-frozen-evaluation.json`. An inherited, unused coupled-resampling
metadata field in development is explicitly corrected in evaluation; actual
development waveform transforms and per-event parameters were already correct.
Development snapshots are preserved. These are local prospective records,
not external preregistration.

There are 395 source windows per positive condition across the ten seeds.
For reference/input, post-residual SNR varies by class and channel:

| Factory class | Windows | Mean post-residual SNR | Range |
|---|---:|---:|---:|
| Double chime | 72 | −4.21 dB | −7.87 to −0.95 |
| Falling call | 73 | −4.36 dB | −7.07 to −2.59 |
| High rustle | 56 | −5.78 dB | −7.93 to −4.09 |
| Long alarm | 71 | −4.24 dB | −11.30 to +0.33 |
| Low rustle | 56 | −4.92 dB | −6.65 to −3.40 |
| Rising call | 67 | −4.20 dB | −7.01 to −2.19 |

These are pooled stimulus descriptions, not independent statistical trials.
Matched post-residual cases achieve −6 dB on every event within the audit
tolerance. Their required input levels vary instead. This does not invalidate
earlier nominal-input measurements; it narrows their interpretation and shows
why claims about received masking require a specified channel/reference.

Mean per-seed correct repeat identity with IoU ≥0.25:

| Source factor | Quiet-band input / post target | Calibrated-gain input / post target |
|---|---:|---:|
| Reference | 32.6% / 19.4% | 46.5% / 34.2% |
| Pitch only | 18.2% / 9.0% | 23.4% / 17.3% |
| Duration only | 25.4% / 15.3% | 41.6% / 26.6% |
| Pitch and duration | 13.1% / 7.4% | 20.8% / 18.8% |

The original frontend ranges from 0.4–2.3% in the input-target conditions
and 0.0% in all four post-target conditions. For calibrated gain, changing
reference/input to reference/post-residual reduces recognition by 12.3
percentage points (paired seed-bootstrap 95% interval −17.5 to −6.4).
At matched post SNR, pitch-only reduces it by 16.9 points (−25.7 to −8.6)
and duration-only by 7.7 points (−14.1 to −2.2), relative to reference.
These descriptive intervals use 10,000 paired seed draws, without multiplicity
adjustment. Conditions share ten seeds and are not independent replications.

Calibrated-gain combined-transform recognition is 18.8% (13.3–24.0) at matched
post SNR. This remains a substantial identity limitation, despite its advantage
over these baselines. Transformation artifacts and class assumptions prevent
treating these differences as natural acoustic invariance measurements.

## What changes when the current source is removed

On reference/input events, quiet-band still attends on 21.2% of source-deleted
probes, overlaps the removed source interval on 3.8%, and recognises the current
class on 2.0% of eligible repeats without its new emission. Calibrated gain
attends on 0.2% of the corresponding probes, with zero observed overlap or
current-class recognition. The latter's post-target attention is also 0.2%.
These rates are conditional on foreground-bearing times and averaged over
seeds, not unconditional background-window rates.

The calibrated method has no false admissions in any evaluation condition.
Quiet-band admits ten background prototypes in the pure-background control
and seven to eight per positive condition, across ten streams per condition.
The original admits none but detects very few targets. Zero observed
admissions/identity in these controls is not proof of zero field risk.

The source-deletion results strengthen evidence that calibrated-gain decisions
depend on the new acoustic source, while confirming that identity is still
unstable under variation. Earlier matched all-background trajectories remain
useful diagnostics, but do not control prior history in the same way.

## Evidence, limits and next steps

Development archives hold 6,480 real decisions; evaluation holds 32,400 real
decisions, plus discarded source-deletion branch outcomes on foreground windows.
These are not independent sample sizes. Raw rows, all seed/class summaries,
source parameters, pre/post SNR, exact sources, dependency lock and eight
component examples are archived under `results/masked-events/channel-*`.
Maximum observed component-recombination error is 5.96e−8 in float audio units.
The audit checks source/example hashes, components, SNR targets, complete
matrices, timing, transform independence, metrics and paired intervals.
Derived condition contrasts retain exact analysis-source copies and input
summary hashes. All checks pass.

Sixty-seven software tests pass, including analytic SNR, persistent components,
old-tail retention, transform independence and unchanged real trajectories.
The original grader remains 1.0. No camera, microphone or speaker is exercised.
No detector settings are changed by this measurement task.

Paper [06](06-changing-backgrounds.md) now uses these component/deletion
tools for silent startup, changing modulation and spectral shifts. Deliberate
startup contamination and independent source overlap were subsequently
completed under ch-6w4.10.4.2.3; bounded pitch/duration-tolerant matching was
evaluated under ch-6w4.10.6 and integrated under ch-6w4.10.10 (next section);
recorded evaluation and direct published baselines were completed under
ch-6w4.1/.7. Seeds 1600–1609 are now observed evidence, not a
future sealed test set. Source separation, semantic importance and field
robustness are not established by this procedural study.

Codex assisted with implementation, documentation checks, execution, auditing
and drafting. Aidan Jones retains responsibility for interpretation. This is
an exploratory project report, not a peer-reviewed paper.

## Follow-up: pitch/duration-tolerant identity matching (ch-6w4.10.6)

This follow-up evaluates bounded identity-matching strategies on the same
matched post-residual channel evidence without changing learner frontends,
selection, confirmation or admission. It is an evaluator-side matching layer
over prototype embeddings stored at admission, compared causally (only
prototypes admitted at strictly earlier steps are visible) on identical
evidence. No transform parameters or evaluator labels enter matching; labels
are used only after the decision to score identity.

Three strategies are compared (`papers/results/masked-events/
pitch-alignment-protocol.json`):

- **cosine**: fixed cosine matching to the single stored prototype embedding
  (threshold 0.82, the learner's own `1 - match_distance`).
- **aligned**: bounded mel-band frequency alignment of the stored exemplar to
  the query, log-spaced scale in [0.9, 1.1] (21 steps), then best cosine.
- **multi**: a bounded causal exemplar bank per prototype (up to 4 vectors);
  a query that matches a prototype by cosine is appended (if not a
  near-duplicate), and later queries match if any bank vector reaches the
  threshold.

Mean per-seed **localized repeat identity** (repeat queries with region/event
IoU >= 0.25 whose matched prototype class equals truth; 10 fresh seeds
3600–3609, 120 rounds, calibrated-gain frontend, post-residual target):

| Source factor | cosine | aligned | multi |
|---|---:|---:|---:|
| Reference | 64.1% [56.9–71.1] | 68.6% [62.9–73.8] | 67.7% [61.9–73.4] |
| Pitch only | 34.7% [24.3–45.6] | 49.4% [35.6–61.4] | 36.9% [27.2–46.6] |
| Duration only | 64.2% [58.4–69.3] | 71.0% [66.5–75.2] | 69.9% [65.9–73.5] |
| Pitch and duration | 30.4% [20.3–40.4] | 44.5% [32.3–56.5] | 35.7% [25.5–46.2] |

Brackets are 95% bootstrap intervals over seeds. These evaluator-side rates
are not directly comparable in absolute value to the learner's earlier
`localized_repeat_recognition_rate` (which requires the learner's own
`recognised` status and prototype assignment): on the same fresh seeds that
baseline is 31.7% / 17.1% / 32.2% / 15.3% for calibrated gain. The strategy
comparison is within-strategy on identical queries and prototypes.

Paired seed differences against cosine for localized repeat identity:
aligned +4.5 points (95% −0.7 to +8.8) on reference, +14.7 (+8.0 to +21.6)
on pitch, +6.9 (+3.6 to +10.2) on duration, +14.1 (+8.5 to +19.3) on pitch
and duration. The multi-exemplar bank gains +3.6 (+0.7 to +7.0), +2.2
(0.0 to +4.4), +5.7 (+2.7 to +8.9), +5.3 (+2.4 to +8.0). Development seeds
1600–1601 showed the same ordering (e.g. calibrated-gain pitch/post-residual:
cosine 19.1%, aligned 42.7%, multi 28.2%), confirming implementation without
tuning strategy parameters.

Detection and confirmation rates, false-admission exemplars, source-deletion
probes and localization are unchanged because matching is applied after the
learner's observation and does not alter admission or regions: calibrated
gain has zero false admissions in all suites, while quiet-band admits 9/9/7/12
background prototypes across the four post-residual suites and the pure
background control. Cross-class confusion is mostly unmatched (`none`) or
correct. Aligned matching introduces a small number of ambiguous multi-class
matches per seed (mean about 1.1–1.4 on transformed suites, 0.3 on
reference) and occasional double-chime/long-alarm confusions (e.g. at
pitch-only, long alarm 12% correct with 3 double-chime responses; double
chime 16% correct with 3 long-alarm responses). Rustle classes
and long alarms remain the weakest, and duration/class effects persist:
long alarms (mean ~0.80 s) and short rustles have among the lowest identity
rates.

Limits: this is an evaluator-side identity-matching diagnostic, not a learner
with a modified matcher; a deployed bounded-alignment or multi-exemplar matcher
still needs a fresh frozen evaluation of admission, false memories and record
consequences. Procedural classes and phase-vocoder transforms remain
evaluator proxies; the recorded-speech follow-up using the extended catalog
(ch-6w4.1.3) is added in the next section. Archives:
`results/masked-events/pitch-alignment-development` and
`pitch-alignment-evaluation` (raw rows, matching records, source snapshots,
hashes, bootstrap aggregates).

## Integrated learner matching (ch-6w4.10.10)

The evaluator-side result was followed by an opt-in learner implementation:
`python/src/chuff_mpu/aligned_foreground.py` (`chuff.foreground.aligned-band.v1`)
preserves one primary embedding and optional bounded bank of up to four
exemplars per prototype, with explicit `npz` persistence of identifiers, hits,
bank counts and bank vectors. Default learners and frozen archives are
untouched. Four strategies on fresh seeds 6000–6004 (nine suites, 21,600
decisions) gave post-residual localized repeat identity:

| Source factor | cosine | aligned | multi | aligned_multi |
|---|---:|---:|---:|---:|
| Reference | .369 | .410 | .394 | .462 |
| Pitch | .227 | .317 | .246 | .401 |
| Duration | .259 | .338 | .334 | .378 |
| Pitch+duration | .192 | .307 | .280 | .313 |

Paired aligned_multi-minus-cosine localized identity was +.094 [.035,.151] on
reference, +.174 [.132,.216] on pitch, +.119 [.066,.172] on duration and
+.121 [-.004,.228] on combined. Wrong identity rose significantly on pitch
(+.047 [.018,.076]) and combined (+.067 [.007,.137]); background admissions
fell .2/stream but remained .6–1.0 per stream (including .8–1.2 on the pure-
background input control), and deletion repeat identity stayed near zero
(.006–.018). Memory footprint rose (e.g. reference stored vectors 4.8 vs 15.4
mean for cosine vs multi strategies). Thus integrating matching improves
procedural repeat identity but is not a solution for false memories or source
sensitivity. A recorded-speech follow-up on six source-disjoint extended-
catalog speech recordings (fresh seeds 7900–7909) reversed the identity result:
aligned_multi localized repeat identity dropped by .078 [-.151,-.003] on
pitch+duration and wrong identity rose +.130 to +.195 on both suites while
background admissions fell .2 and deletion identity stayed ~.01–.02. That
negative transfer is retained explicitly rather than hidden; extended-catalog
footsteps and sustained alarms were not included because they exceed the
one-second scene event margin without cropping. Archives:
`results/masked-events/aligned-learner-evaluation` and
`aligned-learner-recorded-evaluation` (raw rows, summaries, protocol/source
hashes, paired bootstrap reports, audits). No audio field or semantic claim
follows.

## Integrated opt-in learner on recorded benchmark and robustness suites (ch-6w4.11.2)

The next opt-in schema `chuff.foreground.integrated-band.v1` combines
sustained tracking/floor safeguards, bounded aligned/multi matching and a
mixture-only admission-evidence gate over candidate embedding structure
(finite nonnegative unit vector, band entropy ≥.15, peak-band fraction ≤.985,
temporal cosine ≤.9995). Default learners and all prior archives stay
unchanged; labels, stems and probes never enter matching/gating. Fresh seeds
8400–8401/8500–8504 evaluated 35 streams and 36,468 decisions across the
full-duration recorded benchmark (all 10 extended sources per split) and the
four robustness suites, with archived baseline implementations rerun paired
on the same streams.

On benchmark/recorded, integrated episode detection was .920, localized
repeat identity .180, wrong identity .406, background attention .728,
background admissions .4 and duplicate admissions 3.8 (quiet-band .887/.200/
.336/.561/.2/5.4; sustained .920/.220/.355/.728/.4/6.8; PCEN .260/.000/
.001/.017/.2/0; MCRA .820/.240/.282/.528/.6/6.8; aligned_multi .887/.180/
.440/.561/.2/2.4). Relative to quiet-band, integrated wrong identity rose
+.069 [.044,.093] and background attention +.167 [.117,.217], duplicates
fell -1.6 [-3.4,.0] and localized repeat identity fell -.02 [-.12,.06].
On changed robustness, localized repeat identity was .300 vs .250 quiet
(+.05 [0,.15]) and background admissions 0 vs .8, but wrong identity rose
+.082 [0,.188]; on overlap, background admissions contrast was -.8
[-1.4,-.2] and wrong identity -.039 [-.072,-.006] with localized repeat
identity unchanged; on stationary_hum controls the background-admission
contrast was -2.0 [-2.8,-1.2] (4.0 remaining) and nuisance controls still
admitted .4/stream with .90 nuisance attention. Mean evidence promotions checked 5.4/stream with .52
rejections; integrated held 4.56 prototypes vs 6.28 sustained. Thus the
integration reduces duplicate/background commitments but does not solve
recorded identity merges or stationary-background/missed-event tradeoffs;
no threshold was fitted on evaluation. Evidence:
`results/masked-events/integrated-recorded-evaluation/` (protocol, README,
source/input hashes, raw rows/probes, paired bootstrap report and audit).
This is a fresh online-seed evaluation on source groups previously observed
in baseline archives, not an unseen natural-room claim.

