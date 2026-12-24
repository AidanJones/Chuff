# Integrated foreground learner on recorded benchmark and robustness suites

Fresh seeds; defaults and prior archives unchanged.

| Suite | Mode | Episode detection | Localized repeat identity | Wrong identity | Background attention | Background admissions | Nuisance attention | Nuisance admissions | Duplicate admissions |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| benchmark/recorded/-6/positive | quiet_band | 0.887 | 0.200 | 0.336 | 0.561 | 0.200 | — | 0.000 | 5.400 |
| benchmark/recorded/-6/positive | sustained | 0.920 | 0.220 | 0.355 | 0.728 | 0.400 | — | 0.000 | 6.800 |
| benchmark/recorded/-6/positive | pcen | 0.260 | 0.000 | 0.001 | 0.017 | 0.200 | — | 0.000 | 0.000 |
| benchmark/recorded/-6/positive | mcra | 0.820 | 0.240 | 0.282 | 0.528 | 0.600 | — | 0.000 | 6.800 |
| benchmark/recorded/-6/positive | aligned_multi | 0.887 | 0.180 | 0.440 | 0.561 | 0.200 | — | 0.000 | 2.400 |
| benchmark/recorded/-6/positive | integrated | 0.920 | 0.180 | 0.406 | 0.728 | 0.400 | — | 0.000 | 3.800 |
| robustness/changed/-6/positive | quiet_band | 0.967 | 0.250 | 0.132 | 0.822 | 0.800 | — | 0.000 | 6.000 |
| robustness/changed/-6/positive | sustained | 0.967 | 0.250 | 0.146 | 0.800 | 0.200 | — | 0.000 | 4.800 |
| robustness/changed/-6/positive | pcen | 0.983 | 0.250 | 0.132 | 0.744 | 0.600 | — | 0.000 | 4.400 |
| robustness/changed/-6/positive | mcra | 0.800 | 0.300 | 0.155 | 0.511 | 0.200 | — | 0.000 | 4.000 |
| robustness/changed/-6/positive | aligned_multi | 0.967 | 0.250 | 0.216 | 0.822 | 0.400 | — | 0.000 | 3.800 |
| robustness/changed/-6/positive | integrated | 0.967 | 0.300 | 0.214 | 0.800 | 0.000 | — | 0.000 | 3.000 |
| robustness/nuisance/-6/control | quiet_band | — | — | — | 0.621 | 4.600 | 0.975 | 0.000 | 3.600 |
| robustness/nuisance/-6/control | sustained | — | — | — | 0.675 | 5.600 | 0.900 | 0.400 | 5.000 |
| robustness/nuisance/-6/control | pcen | — | — | — | 0.027 | 0.200 | 0.525 | 0.800 | 0.200 |
| robustness/nuisance/-6/control | mcra | — | — | — | 0.533 | 7.000 | 0.575 | 0.200 | 6.200 |
| robustness/nuisance/-6/control | aligned_multi | — | — | — | 0.621 | 3.400 | 0.975 | 0.200 | 2.600 |
| robustness/nuisance/-6/control | integrated | — | — | — | 0.675 | 3.800 | 0.900 | 0.400 | 3.200 |
| robustness/overlap/-6/positive | quiet_band | 0.933 | 0.250 | 0.056 | 0.500 | 0.800 | — | 0.000 | 4.600 |
| robustness/overlap/-6/positive | sustained | 0.900 | 0.250 | 0.023 | 0.533 | 0.400 | — | 0.000 | 4.000 |
| robustness/overlap/-6/positive | pcen | 0.350 | 0.000 | 0.000 | 0.017 | 0.200 | — | 0.000 | 0.000 |
| robustness/overlap/-6/positive | mcra | 0.783 | 0.250 | 0.021 | 0.417 | 0.400 | — | 0.000 | 5.400 |
| robustness/overlap/-6/positive | aligned_multi | 0.933 | 0.300 | 0.047 | 0.500 | 0.400 | — | 0.000 | 2.400 |
| robustness/overlap/-6/positive | integrated | 0.900 | 0.250 | 0.016 | 0.533 | 0.000 | — | 0.000 | 3.000 |
| robustness/stationary_hum/-6/control | quiet_band | — | — | — | 0.856 | 6.000 | — | 0.000 | 5.000 |
| robustness/stationary_hum/-6/control | sustained | — | — | — | 0.869 | 5.800 | — | 0.000 | 4.800 |
| robustness/stationary_hum/-6/control | pcen | — | — | — | 0.728 | 5.000 | — | 0.000 | 4.000 |
| robustness/stationary_hum/-6/control | mcra | — | — | — | 0.627 | 7.400 | — | 0.000 | 6.400 |
| robustness/stationary_hum/-6/control | aligned_multi | — | — | — | 0.856 | 3.800 | — | 0.000 | 2.800 |
| robustness/stationary_hum/-6/control | integrated | — | — | — | 0.869 | 4.000 | — | 0.000 | 3.000 |

Paired seed bootstrap over fresh evaluation seeds, 10,000 draws; conditional on selected fixed recordings
