# Mixture-only admission evidence diagnostic

Observed-data diagnostic only; mixture-only features from learner-owned observations and stored vectors; evaluator bed probes/labels never enter features

| Mode | Stage | Actual matches | Bed matches | Conditional bed % |
|---|---:|---:|---:|---:|
| adaptive_gain | all | 2315 | 1238 | 53.48 |
| adaptive_gain | birth | 1573 | 731 | 46.47 |
| adaptive_gain | confirmation | 512 | 345 | 67.38 |
| adaptive_gain | adjacent | 230 | 162 | 70.43 |
| adaptive_gain | admission | 512 | 345 | 67.38 |
| mcra128-f0-l3.5-b1.5 | all | 1901 | 1468 | 77.22 |
| mcra128-f0-l3.5-b1.5 | birth | 1337 | 967 | 72.33 |
| mcra128-f0-l3.5-b1.5 | confirmation | 454 | 412 | 90.75 |
| mcra128-f0-l3.5-b1.5 | adjacent | 110 | 89 | 80.91 |
| mcra128-f0-l3.5-b1.5 | admission | 454 | 412 | 90.75 |
| mcra128-f1-l3.5-b1.5 | all | 3491 | 2941 | 84.25 |
| mcra128-f1-l3.5-b1.5 | birth | 2679 | 2192 | 81.82 |
| mcra128-f1-l3.5-b1.5 | confirmation | 714 | 668 | 93.56 |
| mcra128-f1-l3.5-b1.5 | adjacent | 98 | 81 | 82.65 |
| mcra128-f1-l3.5-b1.5 | admission | 714 | 668 | 93.56 |
| pcen160-f0-l2.5-b1.5 | all | 1882 | 1219 | 64.77 |
| pcen160-f0-l2.5-b1.5 | birth | 1355 | 808 | 59.63 |
| pcen160-f0-l2.5-b1.5 | confirmation | 366 | 255 | 69.67 |
| pcen160-f0-l2.5-b1.5 | adjacent | 161 | 156 | 96.89 |
| pcen160-f0-l2.5-b1.5 | admission | 366 | 255 | 69.67 |
| pcen160-f0-l3.5-b1.5 | all | 1501 | 1034 | 68.89 |
| pcen160-f0-l3.5-b1.5 | birth | 1067 | 680 | 63.73 |
| pcen160-f0-l3.5-b1.5 | confirmation | 288 | 210 | 72.92 |
| pcen160-f0-l3.5-b1.5 | adjacent | 146 | 144 | 98.63 |
| pcen160-f0-l3.5-b1.5 | admission | 288 | 210 | 72.92 |
| pcen160-f1-l2.5-b1.15 | all | 5114 | 4099 | 80.15 |
| pcen160-f1-l2.5-b1.15 | birth | 4181 | 3277 | 78.38 |
| pcen160-f1-l2.5-b1.15 | confirmation | 893 | 792 | 88.69 |
| pcen160-f1-l2.5-b1.15 | adjacent | 40 | 30 | 75.00 |
| pcen160-f1-l2.5-b1.15 | admission | 893 | 792 | 88.69 |
| quiet128-f0-l3.5-b1.5 | all | 2263 | 1401 | 61.91 |
| quiet128-f0-l3.5-b1.5 | birth | 1461 | 771 | 52.77 |
| quiet128-f0-l3.5-b1.5 | confirmation | 494 | 365 | 73.89 |
| quiet128-f0-l3.5-b1.5 | adjacent | 308 | 265 | 86.04 |
| quiet128-f0-l3.5-b1.5 | admission | 494 | 365 | 73.89 |
| quiet128-f1-l3.5-b1.5 | all | 3967 | 2825 | 71.21 |
| quiet128-f1-l3.5-b1.5 | birth | 2881 | 1935 | 67.16 |
| quiet128-f1-l3.5-b1.5 | confirmation | 866 | 707 | 81.64 |
| quiet128-f1-l3.5-b1.5 | adjacent | 220 | 183 | 83.18 |
| quiet128-f1-l3.5-b1.5 | admission | 866 | 707 | 81.64 |
| quiet160-f0-l3.5-b1.5 | all | 2298 | 1415 | 61.58 |
| quiet160-f0-l3.5-b1.5 | birth | 1515 | 814 | 53.73 |
| quiet160-f0-l3.5-b1.5 | confirmation | 478 | 348 | 72.80 |
| quiet160-f0-l3.5-b1.5 | adjacent | 305 | 253 | 82.95 |
| quiet160-f0-l3.5-b1.5 | admission | 478 | 348 | 72.80 |
| quiet160-f1-l3.5-b1.5 | all | 4081 | 2919 | 71.53 |
| quiet160-f1-l3.5-b1.5 | birth | 2978 | 2011 | 67.53 |
| quiet160-f1-l3.5-b1.5 | confirmation | 875 | 716 | 81.83 |
| quiet160-f1-l3.5-b1.5 | adjacent | 228 | 192 | 84.21 |
| quiet160-f1-l3.5-b1.5 | admission | 875 | 716 | 81.83 |

Feature-level AUC/means and per-recording counterexamples are in report.json; no admission threshold is selected here.
