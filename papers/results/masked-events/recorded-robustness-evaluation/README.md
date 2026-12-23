# Recorded-audio robustness evaluation

Fresh-seed stress study for `ch-6w4.11.3` using four full-duration selected
extended-catalog sources per split: two shortest speech clips, shortest
footstep and shortest sustained alarm (development seeds 8200–8201 use
development source groups; evaluation seeds 8300–8304 use separate
evaluation source groups; ESC-10 background catalogs are source-disjoint fold3
vs fold5). Source identity is conditional on these fixed recordings; no new
natural room source set was introduced. All settings were frozen before
evaluation and existing defaults/archives are unchanged.

Suites:
- `changed/-6/positive`: recorded overlap-added ESC-10 background with 1.3 Hz
  modulation and halfway level/340 Hz step; selected full clips repeated
  three times over progressively seed-specific room/microphone channels.
- `stationary_hum/-6/control`: same changed background plus stationary
  100/200/520 Hz fan/hum with halfway level/340 Hz step; no foreground or
  nuisance.
- `nuisance/-6/control`: recorded background plus eight one-off tonal/impact
  nuisance distractors per stream, flagged only for evaluation.
- `overlap/-6/positive`: recorded background with simultaneous full clips
  (two speech clips, and a footstep starting one second into a sustained
  alarm), repeated three times; evaluator-only removal subtracts all active
  foreground contributions.

Modes: default `quiet_band`, opt-in `sustained`, published `pcen` and `mcra`,
and integrated `aligned_multi`. Mixture-only salience/novelty and embedding
band-entropy/peak-band-fraction/temporal-cosine admission-evidence features
are archived per observation in `summary.json`; no admission threshold was
frozen or tuned, so this archive evaluates the existing learners and supplies
evidence diagnostics for integration (`ch-6w4.11.2`).

From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.recorded_robustness audit --folder ../papers/results/masked-events/recorded-robustness-evaluation
```

Five-seed evaluation means (28 streams total including development; 16,170
waveform-only decisions; audit passed):

| Suite | Mode | Episode detected | Localized repeat identity | Wrong identity | Background attention | Background admissions | Nuisance attention | Nuisance admissions | Duplicate admissions |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| changed | quiet_band | .933 | .350 | .209 | .767 | .6 | — | — | 3.8 |
| changed | sustained | .917 | .350 | .216 | .744 | .2 | — | — | 3.0 |
| changed | pcen | .917 | .250 | .127 | .656 | .6 | — | — | 3.2 |
| changed | mcra | .883 | .250 | .167 | .444 | .8 | — | — | 4.8 |
| changed | aligned_multi | .933 | .350 | .323 | .767 | .6 | — | — | 2.6 |
| nuisance | quiet_band | — | — | — | .608 | 5.2 | .950 | 1.2 | 5.4 |
| nuisance | sustained | — | — | — | .642 | 5.4 | .950 | 0.2 | 4.6 |
| nuisance | pcen | — | — | — | .042 | 0.0 | .750 | 1.2 | 0.2 |
| nuisance | mcra | — | — | — | .544 | 7.4 | .700 | 0.6 | 7.0 |
| nuisance | aligned_multi | — | — | — | .608 | 3.6 | .950 | 0.8 | 3.4 |
| stationary_hum | quiet_band | — | — | — | .823 | 4.8 | — | — | 3.8 |
| stationary_hum | sustained | — | — | — | .814 | 5.0 | — | — | 4.0 |
| stationary_hum | pcen | — | — | — | .741 | 5.2 | — | — | 4.2 |
| stationary_hum | mcra | — | — | — | .660 | 7.8 | — | — | 6.8 |
| stationary_hum | aligned_multi | — | — | — | .823 | 3.8 | — | — | 3.4 |
| overlap | quiet_band | .933 | .250 | .025 | .483 | .2 | — | — | 4.0 |
| overlap | sustained | .933 | .250 | .037 | .550 | .8 | — | — | 5.0 |
| overlap | pcen | .183 | .000 | .000 | .050 | 0.0 | — | — | 0.0 |
| overlap | mcra | .750 | .250 | .035 | .483 | .6 | — | — | 4.8 |
| overlap | aligned_multi | .933 | .350 | .025 | .483 | 0.0 | — | — | 2.2 |

Aligned_multi vs quiet-band paired differences: changed wrong identity
+.115 [.012, .296] with duplicate admissions −1.2 [−2.2, −0.4]; nuisance
background admissions −1.6 [−2.4, −0.8] and duplicate admissions −2.0
[−3.0, −0.8] but nuisance attention unchanged .95; stationary_hum background
admissions −1.0 [−1.6, −0.4] and duplicate admissions −1.0 [−1.6, −0.4];
overlap localized repeat identity +.10 [0.0, .20], duplicate admissions −1.8
[−3.2, −0.6] and background admissions −.2 [−.6, 0]. Default/sustained
methods over-attend and admit stationary fan/hum and nuisance controls, and
PCEN suppresses much of the foreground/overlap as well; MCRA raises some
background commitments. Source-dependent repeat rates remain near zero and
source-deletion repeat identity .25–.40 where evaluated. These are
controlled procedural-stress findings, not field robustness, semantic
relevance or a new admission policy.
