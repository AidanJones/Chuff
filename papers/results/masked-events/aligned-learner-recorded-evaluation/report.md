# Integrated aligned learner on recorded speech source variants

Recorded-speech follow-up; defaults unchanged.

| Suite | Strategy | Detection | Repeat identity | Localized repeat identity | Wrong identity | Background admissions | Deletion repeat identity |
|---|---|---:|---:|---:|---:|---:|---:|
| pitch_duration/post_residual | cosine | 0.712 | 0.154 | 0.230 | 0.296 | 0.800 | 0.011 |
| pitch_duration/post_residual | aligned_multi | 0.712 | 0.115 | 0.152 | 0.491 | 0.600 | 0.022 |
| reference/post_residual | cosine | 0.665 | 0.135 | 0.217 | 0.340 | 0.800 | 0.011 |
| reference/post_residual | aligned_multi | 0.665 | 0.086 | 0.141 | 0.470 | 0.600 | 0.023 |

Paired seed bootstrap over fresh evaluation seeds, 10,000 draws; conditional on six fixed recorded speech clips
