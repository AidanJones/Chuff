# Information-seeking probe calls under a call budget

Synthetic token/action simulation; calls cost .05 nats each; physical validation remains separate.

| Condition | Policy | Mean NLL | Task cost | Calls | IG pre (bits) | IG total | Adaptation (resolved/10, median) | Echo events | Echo mode correct |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| stable | passive | 1.099 | 105.47 | 0.0 | 0.00 | 0.00 | 0/10, — | 0.0 | — |
| stable | random_probe | 0.980 | 94.63 | 11.8 | 1.90 | 1.84 | 0/10, — | 0.0 | — |
| stable | hypothesis_directed | 1.003 | 96.73 | 9.8 | 1.83 | 1.90 | 0/10, — | 0.0 | — |
| partner_change | passive | 1.099 | 105.47 | 0.0 | 0.00 | 0.00 | 0/10, — | 0.0 | — |
| partner_change | random_probe | 1.040 | 100.39 | 11.8 | 1.90 | 1.67 | 8/10, 15.0 | 0.0 | — |
| partner_change | hypothesis_directed | 1.038 | 100.20 | 11.6 | 1.83 | 1.79 | 8/10, 8.0 | 0.0 | — |
| echo_change | passive | 1.099 | 105.47 | 0.0 | 0.00 | 0.00 | 0/10, — | 0.0 | — |
| echo_change | random_probe | 0.964 | 93.12 | 11.8 | 1.90 | 1.38 | 2/10, 34.5 | 5.2 | 0.29 |
| echo_change | hypothesis_directed | 0.953 | 92.10 | 12.0 | 1.83 | 1.40 | 3/10, 18.0 | 6.4 | 0.38 |

Paired seed bootstrap over10 evaluation seeds; adaptation censoring reported explicitly
