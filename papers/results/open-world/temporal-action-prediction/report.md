# Temporal and action-conditioned prediction versus dream interpolation

Synthetic token-only simulation; no legacy dream/mood defaults changed.

| Condition | Predictor | Mean NLL | Brier | Learning progress | Nuisance delta |
|---|---|---:|---:|---:|---:|
| stable | dream_interpolation | 2.511 | 0.995 | 0.339 | 0.004 |
| stable | temporal_passive | 1.130 | 0.661 | 0.150 | 0.064 |
| stable | temporal_action | 0.767 | 0.481 | 0.189 | -0.106 |
| response_change | dream_interpolation | 2.509 | 0.992 | 0.339 | 0.007 |
| response_change | temporal_passive | 1.092 | 0.629 | 0.150 | -0.035 |
| response_change | temporal_action | 0.881 | 0.566 | 0.189 | 0.084 |
| nuisance | dream_interpolation | 2.514 | 0.991 | 0.339 | 0.036 |
| nuisance | temporal_passive | 1.150 | 0.669 | 0.150 | 0.095 |
| nuisance | temporal_action | 0.891 | 0.513 | 0.189 | 0.160 |

Paired seed bootstrap over 10 evaluation seeds, conditional on synthetic schedules
