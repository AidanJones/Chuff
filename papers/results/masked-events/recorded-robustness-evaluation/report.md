# Recorded-audio robustness evaluation

Fresh seeds; selected full-duration sources; defaults unchanged.

| Suite | Mode | Episode detection | Localized repeat identity | Wrong identity | Background attention | Background admissions | Nuisance attention | Nuisance admissions | Duplicate admissions |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| changed/-6/positive | quiet_band | 0.933 | 0.350 | 0.209 | 0.767 | 0.600 | — | 0.000 | 3.800 |
| changed/-6/positive | sustained | 0.917 | 0.350 | 0.216 | 0.744 | 0.200 | — | 0.000 | 3.000 |
| changed/-6/positive | pcen | 0.917 | 0.250 | 0.127 | 0.656 | 0.600 | — | 0.000 | 3.200 |
| changed/-6/positive | mcra | 0.883 | 0.250 | 0.167 | 0.444 | 0.800 | — | 0.000 | 4.800 |
| changed/-6/positive | aligned_multi | 0.933 | 0.350 | 0.323 | 0.767 | 0.600 | — | 0.000 | 2.600 |
| nuisance/-6/control | quiet_band | — | — | — | 0.608 | 5.200 | 0.950 | 1.200 | 5.400 |
| nuisance/-6/control | sustained | — | — | — | 0.642 | 5.400 | 0.950 | 0.200 | 4.600 |
| nuisance/-6/control | pcen | — | — | — | 0.042 | 0.000 | 0.750 | 1.200 | 0.200 |
| nuisance/-6/control | mcra | — | — | — | 0.544 | 7.400 | 0.700 | 0.600 | 7.000 |
| nuisance/-6/control | aligned_multi | — | — | — | 0.608 | 3.600 | 0.950 | 0.800 | 3.400 |
| overlap/-6/positive | quiet_band | 0.933 | 0.250 | 0.025 | 0.483 | 0.200 | — | 0.000 | 4.000 |
| overlap/-6/positive | sustained | 0.933 | 0.250 | 0.037 | 0.550 | 0.800 | — | 0.000 | 5.000 |
| overlap/-6/positive | pcen | 0.183 | 0.000 | 0.000 | 0.050 | 0.000 | — | 0.000 | 0.000 |
| overlap/-6/positive | mcra | 0.750 | 0.250 | 0.035 | 0.483 | 0.600 | — | 0.000 | 4.800 |
| overlap/-6/positive | aligned_multi | 0.933 | 0.350 | 0.025 | 0.483 | 0.000 | — | 0.000 | 2.200 |
| stationary_hum/-6/control | quiet_band | — | — | — | 0.823 | 4.800 | — | 0.000 | 3.800 |
| stationary_hum/-6/control | sustained | — | — | — | 0.814 | 5.000 | — | 0.000 | 4.000 |
| stationary_hum/-6/control | pcen | — | — | — | 0.741 | 5.200 | — | 0.000 | 4.200 |
| stationary_hum/-6/control | mcra | — | — | — | 0.660 | 7.800 | — | 0.000 | 6.800 |
| stationary_hum/-6/control | aligned_multi | — | — | — | 0.823 | 3.800 | — | 0.000 | 2.800 |

Paired seed bootstrap over evaluation seeds, 10,000 draws; conditional on fixed selected recordings
