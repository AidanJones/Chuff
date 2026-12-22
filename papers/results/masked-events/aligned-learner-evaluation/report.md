# Integrated bounded aligned/multi-exemplar learner matching

Fresh procedural split; defaults unchanged.

| Suite | Strategy | Repeat identity | Localized repeat identity | Wrong identity | Background admissions | Deletion repeat identity |
|---|---|---:|---:|---:|---:|---:|
| background/input | cosine | — | — | — | 1.200 | — |
| background/input | aligned | — | — | — | 1.000 | — |
| background/input | multi | — | — | — | 1.000 | — |
| background/input | aligned_multi | — | — | — | 1.000 | — |
| pitch/post_residual | cosine | 0.137 | 0.227 | 0.169 | 1.000 | 0.006 |
| pitch/post_residual | aligned | 0.189 | 0.317 | 0.191 | 0.800 | 0.006 |
| pitch/post_residual | multi | 0.147 | 0.246 | 0.201 | 0.800 | 0.006 |
| pitch/post_residual | aligned_multi | 0.238 | 0.401 | 0.216 | 0.800 | 0.006 |
| pitch_duration/post_residual | cosine | 0.119 | 0.192 | 0.179 | 1.000 | 0.006 |
| pitch_duration/post_residual | aligned | 0.187 | 0.307 | 0.197 | 0.800 | 0.006 |
| pitch_duration/post_residual | multi | 0.173 | 0.280 | 0.195 | 0.800 | 0.006 |
| pitch_duration/post_residual | aligned_multi | 0.190 | 0.313 | 0.247 | 0.800 | 0.006 |
| reference/post_residual | cosine | 0.234 | 0.369 | 0.174 | 1.000 | 0.006 |
| reference/post_residual | aligned | 0.257 | 0.410 | 0.190 | 0.800 | 0.006 |
| reference/post_residual | multi | 0.252 | 0.394 | 0.206 | 0.800 | 0.006 |
| reference/post_residual | aligned_multi | 0.301 | 0.462 | 0.185 | 0.600 | 0.018 |

Paired seed bootstrap over5 fresh evaluation seeds; conditional on procedural source transforms
