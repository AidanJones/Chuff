# Fixed-region versus full-reselection feature dependence

Observed-data diagnostic; evaluator-only matched-region extraction does not change actual trajectories.

| Mode | Target-window births: full match / eligible | Fixed-region match / eligible | Both | Full only | Fixed only | Neither |
|---|---:|---:|---:|---:|---:|---:|
| adaptive_gain | 109/950 | 221/950 | 108 | 1 | 113 | 728 |
| mcra128-f0-l3.5-b1.5 | 165/535 | 184/535 | 158 | 7 | 26 | 344 |
| pcen160-f1-l2.5-b1.15 | 531/1434 | 592/1434 | 512 | 19 | 80 | 823 |
| quiet160-f0-l3.5-b1.5 | 152/853 | 193/853 | 140 | 12 | 53 | 648 |

Target-window changed-audio births only; full counts for all contexts/stages/roles are in report.json. Absence/zero fixed features are counted separately; mask hashes are stored in probe records and vectors.
