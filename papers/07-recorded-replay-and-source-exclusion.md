# Recorded replay identity amid changing ambience

*Exploratory project report, 25 October 2026. Follow-up to
[paper 06](06-changing-backgrounds.md).*

## Question and inputs

The procedural studies showed that gain compensation can reject common
amplitude modulation. This pilot replaces synthesized foregrounds/noise
with recorded inputs. It tests whether recognition of a later replay
depends on the injected recording, rather than background attention.
It is a recording-identity task, not semantic classification or natural-event
source separation.

The [pinned catalog](data/esc10-pilot/README.md) selects twenty ESC-10 files
at revision `33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6`: ten development
files from fold 1 and ten evaluation files from fold 5. Original Freesound
source IDs are disjoint, including alternate excerpts/takes. Source identity,
attribution, immutable URL, format and SHA-256 are retained. Upstream licenses
ESC-10 under CC BY 3.0; the project's code license does not replace those
data terms. Derived examples retain input attribution.

Dog, rooster, crying baby, sneezing and clock tick supply foregrounds;
rain, sea waves, fire, helicopter and chainsaw supply the background.
These roles define intended targets, not intrinsically meaningful versus
irrelevant sounds. Clips contain their own ambience and lack natural-event
onset/offset annotations. Each category has only one file per split.

## Continuous full-duration protocol

Each complete five-second clip is resampled from 44.1 to 16 kHz with
`resample_poly`; foreground injection edges receive 10 ms fades. No
energy-selected patch or duration truncation is used. Backgrounds overlap
complete five-second grains with periodic Hann weights, 50% overlap and
independent ±3 dB levels. A second condition adds common amplitude
modulation of depth .45 at 1.3 Hz. This synthesizes ambience from recordings;
it is not one continuous natural field recording.

Streams last 210 seconds: ten seconds of initial background, then twenty
five-second episodes separated by five-second no-target gaps. Four shuffled
balanced cycles replay all five recording identities. Actors observe
one-second windows. Independent seeded room responses and microphone
filters/gains stay continuous across boundaries. Actors receive only audio,
never recording IDs, episode times, labels, SNR or clean components.

Whole-episode current-recording/residual SNR is matched **after** the linear
channel at 0 or −6 dB. Residual retains background and previous source
responses. Component sums, calibration and matched positive/control
background outputs are checked. Source-free windows can retain room tails;
tail strata are retained without claiming the IIR microphone has finite
support.

Original selective, quiet-band, calibrated gain, adaptive gain and guarded
gain keep their existing settings. Development seeds 2600–2601 use fold 1
and contain 16,800 actual decisions. The frozen evaluation uses fresh
2700–2709 and fold 5: eighty streams and 84,000 actual decisions, plus
discarded source-removal probes. No learner tuning or source selection uses
evaluation outcomes.

## Recognition versus source dependence

Five adjacent windows remain **one episode**. Only the third/fourth replay
is eligible for repeat recognition. A matching prototype must have been
admitted before the current episode; learning in its first window and
recognizing in its later windows earns no repeat credit. Admission-time
recording labels retain the convention and candidate-origin ambiguity
subsequently addressed in ch-6w4.10.7 (papers 09–10).

The prespecified source-conditioned score requires at least one correct
recognition window whose matching source-removed probe does not recognize
that recording. Each probe copies actual prior learner state, removes the
entire current episode's physical channel contribution for that window
(including current-episode echoes), preserves prior episodes and discards
its branch state.

A stricter **secondary** diagnostic, added after development, also requires
no correct current-recording recognition in *any* of the five removed-source
probes. The planned score is retained. Both endpoints concern the entire
injected recording, including its ambience; neither proves that a bark or
voice inside it was isolated. Probe priors retain actual earlier learner
exposure to the episode: these are independent window interventions, not
one counterfactual history with the whole episode absent.

Means weight seeds equally. Descriptive 95% intervals use 10,000 paired-seed
bootstrap draws, RNG 731, without multiplicity adjustment. Uncertainty is
conditional on these fixed recordings, not new independently sampled source
corpora. The two nominal SNR controls have identical no-target waveforms and
decisions and are not independent background replications.

## Held-out results

Eligible replay episodes satisfying the planned source-conditioned score;
stricter secondary exclusion appears in parentheses:

| Background / whole-recording SNR | Original | Quiet-band | Calibrated / adaptive / guarded gain |
|---|---:|---:|---:|
| Recorded / 0 dB | 38% (35%) | 52% (48%) | 53% (49%) |
| Recorded / −6 dB | 14% (13%) | 17% (16%) | 43% (38%) |
| Modulated / 0 dB | 22% (19%) | 31% (29%) | 55% (50%) |
| Modulated / −6 dB | 10% (9%) | 16% (15%) | 38% (32%) |

The three gain policies have identical saved decision, prototype, salience,
timing and probe trajectories. Extra adaptation/guarding has no measured
benefit over the frozen policy on this split; equality does not establish
general mode-selection robustness.

At recorded/−6 dB, stricter gain recognition is 38% (34–43%), versus 16%
(8–25%) for quiet-band: paired difference +22 points (+11 to +32). The
modulated/−6 dB difference is +17 (+6 to +28). Recorded/0 dB differs by only
+1 (−9 to +11). These exploratory fixed-corpus comparisons do not establish
superiority to published audio frontends.

Detection alone is weak evidence. Gain detects something in 99.5% of
injected episodes in every cell; quiet-band detects 97.5–100%. Gain also
recognizes the current recording in removed-source probes on 9–16% of
eligible episodes. Correct and wrong identities can occur in different
windows of one episode: at recorded/−6 dB, ordinary gain repeat identity is
53%, while 77% include a wrong identity. These rates are not complements.

Stricter hits per held-out recording at recorded/−6 dB:

| One fixed recording | Original | Quiet-band | Gain |
|---|---:|---:|---:|
| Crying baby | 0 / 20 | 2 / 20 | 13 / 20 |
| Sneezing | 2 / 20 | 4 / 20 | 0 / 20 |
| Rooster | 3 / 20 | 4 / 20 | 10 / 20 |
| Clock tick | 2 / 20 | 0 / 20 | 2 / 20 |
| Dog | 6 / 20 | 6 / 20 | 13 / 20 |

Each row contains twenty eligible replays of one file, two per seed.
It measures repeated exposure to that recording. Gains are uneven across
the selected files.

## The unresolved background problem

Pure-background attention and persistent prototype commitments remain high:

| Method | Recorded attention | Modulated attention | Recorded / modulated admissions across ten controls |
|---|---:|---:|---:|
| Original | 22.6% | 23.3% | 27 / 24 |
| Quiet-band | 60.0% | 89.0% | 45 / 52 |
| Gain policies | 47.7% | 49.3% | 68 / 74 |

Attention is per one-second window; admissions are commitments, not counts
of distinct semantic nuisances. These controls have no injected target, so
the background-learning evidence is stronger than mixed-stream admission
labels. Improved source-conditioned recall coexists with frequent background
attention and memory formation. Near-zero admissions on procedural modulated
ambience do not generalize to this recorded bed.

Whole-recording SNR conceals within-episode variation. At the −6 dB target,
one-second ratios span approximately −100 to +13 dB, with median about
−6.6 dB. Intrinsic pauses concentrate energy into audible portions. This
does not establish uniform recognition of natural events masked at −6 dB.
Ch-6w4.1.4 tracks active-support calibration without cropping full episodes;
masks/annotations must be independently justified, not favorable patches
selected from held-out waveforms.

## Active-support calibration on a fresh source split

`ch-6w4.1.4` adds a source-disjoint fold-3 ESC-10 calibration study (ten new
5-second recordings, source IDs disjoint from all observed folds) with an
explicit evaluator-only active-support mask. The mask marks 10 ms frames whose
RMS is at least -20 dB re the peak frame RMS of the isolated clean recording;
it is energy-based and not an annotation of event purity or field foreground.
Full 5-second episodes are retained for both schemes: `whole` preserves the
existing -6 dB full-episode post-channel current/residual calibration;
`active` scales the same episode so active-support post-channel SNR is -6 dB.
Quiet-band and adaptive-gain frontends are scored episode-aware with
source-deletion probes and matched no-target controls on seeds 4500–4502.

Active-support occupancy averaged .432 (range .114–.866). Whole-calibration
gave active-support ratios mean -0.64 dB (std 4.82, range -5.90 to +11.08);
active-calibration gave whole-episode ratios mean -11.36 dB (std 4.82, range
-23.08 to -6.10). One-second ratios remained variable (whole mean -9.90,
std 17.60, range -69.94 to +8.77, 10.7% undefined; active mean -15.17, std
19.51, range -81.19 to +7.70, 10.7% undefined). Quiet-band strict repeat
identity fell from .433 to .133 and adaptive from .133 to .033 under active
calibration, with identical no-target controls. Calibration choice therefore
materially changes expressed SNR and recognition; the archived full-episode
protocol is preserved and no live default changes. Evidence is in
`results/masked-events/active-support-calibration/`; mask provenance and
field-event limitations are explicit.

## Extended full-duration benchmark (ch-6w4.11.1)

The extended catalog added speech, footsteps and sustained alarms whose
complete durations range from 0.31 to 75.63 s, outside the fixed five-second
episode scope above. A dedicated benchmark therefore plays each complete clip
three times per stream (no cropping) over continuous recorded ESC-10
background grains, with source-group-disjoint development (seeds 8000–8001,
fold-3 backgrounds) and evaluation (seeds 8100–8104, fold-5 backgrounds)
splits, a seed-specific room/microphone channel and whole-clip post-channel
-6 dB SNR. `recorded` uses stationary background grains; `changed` adds
1.3 Hz modulation and a halfway level/340 Hz step; `recorded/-6/control`
mutes every foreground episode at the same stream length. Eight modes compare
quiet-band, continuous-STFT window adapter, PCEN, MCRA and aligned/multi
matching strategies; all defaults and old archives are unchanged.

Five-seed evaluation (21 streams, 68,256 waveform-only decisions, audit
passed):

| Suite | Mode | Episode detected | Localized episode detected | Episode repeat identity | Localized repeat identity | Wrong identity | Background attention | Background admissions |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| recorded/-6/positive | quiet_band | .773 | .587 | .220 | .200 | .340 | .678 | 0.2 |
| recorded/-6/positive | pcen | .247 | .047 | .040 | .000 | .003 | .050 | 0.2 |
| recorded/-6/positive | mcra | .813 | .607 | .220 | .200 | .245 | .567 | 1.2 |
| recorded/-6/positive | aligned_multi | .773 | .587 | .240 | .200 | .396 | .678 | 0.2 |
| changed/-6/positive | quiet_band | .973 | .780 | .160 | .120 | .483 | .833 | 0.6 |
| changed/-6/positive | aligned_multi | .973 | .780 | .180 | .180 | .506 | .833 | 0.4 |
| recorded/-6/control | quiet_band | — | — | — | — | — | .648 | 6.6 |
| recorded/-6/control | pcen | — | — | — | — | — | .049 | 1.6 |
| recorded/-6/control | mcra | — | — | — | — | — | .564 | 11.4 |

`continuous_quiet` matched `quiet_band` exactly on every stream and metric.
Full-duration recorded sources remain hard: PCEN suppresses background but
misses most foreground episodes; MCRA detects more recorded episodes than
quiet-band (.813 vs .773) but commits 1.2 vs 0.2 background prototypes;
quiet-band and aligned variants attend to much of the background and commit
multiple duplicate prototypes. Aligned_multi reduced duplicate admissions on
`recorded` by −2.6 [−3.8, −1.2] and on `changed` by −2.2 [−2.8, −1.6], and
control admissions by −2.0 [−2.8, −1.2], but increased wrong identity on
`recorded` by +.056 [.047, .065] with no localized repeat gain (.200 vs
.200). Source-deletion repeat identity remained .00–.24. These are
full-duration recorded-source identities in a procedural channel/background
mix, not semantic category recognition or field robustness; overlapping
sources are the next robustness task (`ch-6w4.11.3`). Evidence:
`results/masked-events/extended-recorded-benchmark/` (README, protocol,
source/input/output hashes, raw rows, summaries, paired bootstrap report and
audit).

## Recorded-audio robustness follow-up (ch-6w4.11.3)

The extended benchmark's single-source schedule left background-change,
nuisance, stationary fan/hum and overlapping-source effects separate. A
fresh-seed robustness study used selected full-duration speech, footstep and
sustained-alarm evaluation sources (development seeds 8200–8201, evaluation
8300–8304; disjoint source groups/backgrounds) across four suites: changed
recorded background, stationary fan/hum control, one-off nuisance-only
control, and simultaneously overlapping foreground pairs. Default
quiet-band, sustained, PCEN, MCRA and integrated aligned_multi modes were
compared; mixture-only admission-evidence features were archived as
diagnostics without selecting a threshold.

Five-seed evaluation showed persistent difficulties: default quiet-band
attended .767 of changed-background gap windows (admissions .6/stream),
.823 of stationary fan/hum controls (admissions 4.8), .608 of nuisance
background windows (admissions 5.2) and .95 of nuisance-event windows
(nuisance admissions 1.2); PCEN suppressed background attention but reduced
changed suite localized repeat identity to .25 and overlap episode detection
to .183; MCRA had .444 changed background attention but .8 admissions and
7.8 stationary-control admissions; sustained tracking reduced changed
background admissions to .2 and nuisance admissions to .2 but left
stationary background admissions 5.0. In overlap, quiet-band localized
repeat identity was .25; aligned_multi reached .35 (+.10 [0.0,.20]) and
reduced duplicate admissions by 1.8 [−3.2,−0.6] and background admissions
by .2, but sourced wrong identity +.115 [.012,.296] on changed sources.
Source-dependent repeat rates stayed near zero. These are procedural-stress
controls on fixed recorded sources, not fresh natural rooms, semantic
nuisance labels or a new admission policy. Evidence:
`results/masked-events/recorded-robustness-evaluation/` (protocol, README,
raw rows, summaries, paired bootstrap report, audit).

## Next work, evidence and limits

Ch-6w4.7 compared carefully configured published PCEN/adaptive-noise
baselines with the same memory budget (paper 08). Current gain compensation is
not PCEN. Source-disjoint inputs and source-removal controls made that
comparison practical. Speech, footsteps, sustained alarms and more source
recordings were subsequently added under ch-6w4.1.3; relevance/one-off
importance learning was evaluated under ch-6w4.3 (paper 15) and integrated
matching under ch-6w4.10.6/.10.10 (paper 05). Physical capture/cue-echo work
still needs the bench access in `HUMAN_TODO.md`; the broad recorded-benchmark
software children are complete.

[Paper 08](08-published-frontends-and-recorded-novelty.md) now records the
completed PCEN/MCRA adapter comparison. It uses new fold-2/fold-4
sources excluding every pilot source ID, fixes equal finite tuning grids
and requires foreground retention when selecting for fewer background
admissions. Its separate held-out evaluation finds fewer background
commitments but missed episodes for selected PCEN, and low repeat identity
for the tested MCRA adapter. These findings do not resolve background
learning or establish semantic relevance.

This pilot establishes replay/scoring infrastructure and exposes limitations;
it does not establish missing-category coverage, clean natural-event stems,
calibrated physical acoustics, semantic relevance or field robustness.

`results/masked-events/recorded-development/` and `recorded-evaluation/`
retain exact sources, settings/dependencies, pinned input catalog/attribution,
processed audio hashes, raw observations, per-recording counts and attributed
full-duration component examples. Separate `*-exclusion/` archives retain
the secondary scorer, both endpoints and input/output hashes. Derived audio
keeps the input terms in each archive's `input/` records.

Audits verify complete matrices, hashes, full episode duration, post-channel
calibration, matched backgrounds, prior-episode scoring and seed estimates.
Tests cover rendering, probe isolation, excluding same-episode learning and
the stricter diagnostic. All 102 software tests pass; the original grader
remains 1.0. No microphone/speaker hardware is exercised. Seeds 2600–2601
and 2700–2709 are observed evidence; future tuning requires a new frozen
evaluation split.

## References

Piczak, K. J. (2015). *ESC: Dataset for Environmental Sound Classification*.
ACM Multimedia, 1015–1018. [DOI](https://doi.org/10.1145/2733373.2806390).
[Pinned official repository](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6).

Wang, Y., Getreuer, P., Hughes, T., Lyon, R. F., & Saurous, R. A. (2017).
*Trainable frontend for robust and far-field keyword spotting*. ICASSP,
5670–5674. [Primary paper](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/45911.pdf).
This motivates a future direct comparison; this study does not evaluate
PCEN or reproduce its keyword-spotting task.

Codex assisted with implementation, execution, auditing and drafting. Aidan
Jones retains responsibility for interpretation. This is an exploratory
project report, not a peer-reviewed paper.
