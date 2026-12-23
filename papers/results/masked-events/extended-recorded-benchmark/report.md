# Extended recorded full-duration benchmark

Full clips (speech, footsteps, sustained alarms); defaults unchanged.

| Suite | Mode | Episode detection | Localized episode detection | Episode repeat identity | Localized repeat identity | Wrong identity | Background attention | Background admissions |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| changed/-6/positive | quiet_band | 0.973 | 0.780 | 0.160 | 0.120 | 0.483 | 0.833 | 0.600 |
| changed/-6/positive | continuous_quiet | 0.973 | 0.780 | 0.160 | 0.120 | 0.483 | 0.833 | 0.600 |
| changed/-6/positive | pcen | 0.900 | 0.660 | 0.180 | 0.140 | 0.395 | 0.789 | 0.200 |
| changed/-6/positive | mcra | 0.873 | 0.707 | 0.200 | 0.180 | 0.315 | 0.594 | 0.800 |
| changed/-6/positive | cosine | 0.973 | 0.780 | 0.160 | 0.120 | 0.483 | 0.833 | 0.600 |
| changed/-6/positive | aligned | 0.973 | 0.780 | 0.200 | 0.140 | 0.486 | 0.833 | 0.400 |
| changed/-6/positive | multi | 0.973 | 0.780 | 0.180 | 0.180 | 0.500 | 0.833 | 0.600 |
| changed/-6/positive | aligned_multi | 0.973 | 0.780 | 0.180 | 0.180 | 0.506 | 0.833 | 0.400 |
| recorded/-6/control | quiet_band | — | — | — | — | — | 0.648 | 6.600 |
| recorded/-6/control | continuous_quiet | — | — | — | — | — | 0.648 | 6.600 |
| recorded/-6/control | pcen | — | — | — | — | — | 0.049 | 1.600 |
| recorded/-6/control | mcra | — | — | — | — | — | 0.564 | 11.400 |
| recorded/-6/control | cosine | — | — | — | — | — | 0.648 | 6.600 |
| recorded/-6/control | aligned | — | — | — | — | — | 0.648 | 5.600 |
| recorded/-6/control | multi | — | — | — | — | — | 0.648 | 5.000 |
| recorded/-6/control | aligned_multi | — | — | — | — | — | 0.648 | 4.600 |
| recorded/-6/positive | quiet_band | 0.773 | 0.587 | 0.220 | 0.200 | 0.340 | 0.678 | 0.200 |
| recorded/-6/positive | continuous_quiet | 0.773 | 0.587 | 0.220 | 0.200 | 0.340 | 0.678 | 0.200 |
| recorded/-6/positive | pcen | 0.247 | 0.047 | 0.040 | 0.000 | 0.003 | 0.050 | 0.200 |
| recorded/-6/positive | mcra | 0.813 | 0.607 | 0.220 | 0.200 | 0.245 | 0.567 | 1.200 |
| recorded/-6/positive | cosine | 0.773 | 0.587 | 0.220 | 0.200 | 0.340 | 0.678 | 0.200 |
| recorded/-6/positive | aligned | 0.773 | 0.587 | 0.220 | 0.180 | 0.355 | 0.678 | 0.200 |
| recorded/-6/positive | multi | 0.773 | 0.587 | 0.220 | 0.180 | 0.379 | 0.678 | 0.200 |
| recorded/-6/positive | aligned_multi | 0.773 | 0.587 | 0.240 | 0.200 | 0.396 | 0.678 | 0.200 |

Paired seed bootstrap over evaluation seeds, 10,000 draws; conditional on fixed recordings
