# Integrated aligned learner on recorded speech source variants

Recorded-source follow-up for `ch-6w4.10.10` using the source-group-disjoint
evaluation split of the extended recorded catalog (`ch-6w4.1.3`): six FSDD
speech recordings (speakers nicolas/yweweler/lucas), used as six recorded
event identities in the procedurally varied post-residual environment at -6 dB
with reference or independent pitch+duration transforms. Fresh evaluation
seeds 7900–7909; development seeds 7800–7801. Only `cosine` and
`aligned_multi` integrated learner strategies are compared. Footsteps and
sustained alarms were excluded because their full durations exceed the
one-second scene event margin (no cropping was applied). Settings were
delivered by the opt-in `AlignedBandForegroundLearner`; defaults unchanged.

From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.aligned_recorded_experiment audit --folder ../papers/results/masked-events/aligned-learner-recorded-evaluation
```

| Suite | Strategy | Detection | Repeat identity | Localized repeat identity | Wrong identity | Background admissions | Deletion repeat identity |
|---|---|---:|---:|---:|---:|---:|---:|
| reference/post_residual | cosine | 0.665 | 0.135 | 0.217 | 0.340 | 0.800 | 0.011 |
| reference/post_residual | aligned_multi | 0.665 | 0.086 | 0.141 | 0.470 | 0.600 | 0.023 |
| pitch_duration/post_residual | cosine | 0.712 | 0.154 | 0.230 | 0.296 | 0.800 | 0.011 |
| pitch_duration/post_residual | aligned_multi | 0.712 | 0.115 | 0.152 | 0.491 | 0.600 | 0.022 |

Paired differences aligned_multi minus cosine: on pitch_duration, repeat
identity -.038 (95% −.092 to +.019), localized repeat identity -.078
(−.151 to −.003), wrong identity +.195 (+.147 to +.240), background
admissions -.20 (-.50 to 0); on reference, wrong identity +.130 and repeat
identity -.049. Aligned-multi reduced prototype counts and background
admissions but merged different recorded speech identities far more often on
both suites; deletion repeat identity stayed near zero. Thus the procedurally
observed alignment/multi gain did not transfer to these six recorded speech
sources, and the behavior is not deployment-ready. Recorded audio was
resampled 8→16 kHz and pitch/time transformed with librosa evaluator-side;
six clips and evaluator labels are not semantic digit recognition or field
robustness claims. Archive has 4,800 decisions, source/input hashes and audit.
