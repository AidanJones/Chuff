# Bounded unresolved-state behaviour

Token simulation; relevance only through declared feedback for useful_one_off.

| Case | Policy | Mismatch obs | Unresolved obs | Abstention coverage | Recognition risk | False admissions | Response latency | Feedback latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| unchanged | two_sighting | 0.00 | 0.00 | — | 0.000 | 0.00 | — | — |
| unchanged | bounded_unresolved | 0.00 | 0.00 | — | 0.000 | 0.00 | — | — |
| transient_surprise | two_sighting | 1.00 | 0.00 | 0.00 | 0.000 | 0.00 | — | — |
| transient_surprise | bounded_unresolved | 1.00 | 1.00 | 1.00 | 0.000 | 0.00 | 1.0 (10/10) | — |
| sustained_mismatch | two_sighting | 3.00 | 0.00 | 0.00 | 0.000 | 0.00 | 3.0 (10/10) | — |
| sustained_mismatch | bounded_unresolved | 6.00 | 5.00 | 0.83 | 0.000 | 0.00 | 1.0 (10/10) | — |
| irreducible_noise | two_sighting | 2.10 | 0.00 | 0.00 | 0.721 | 1.00 | 5.0 (10/10) | — |
| irreducible_noise | bounded_unresolved | 7.90 | 7.90 | 1.00 | 0.000 | 0.00 | 1.0 (10/10) | — |
| useful_one_off | two_sighting | 1.00 | 0.00 | 0.00 | 0.000 | 0.00 | — | 1.0 (10/10) |
| useful_one_off | bounded_unresolved | 1.00 | 1.00 | 1.00 | 0.000 | 0.00 | 1.0 (10/10) | 1.0 (10/10) |

Paired seed bootstrap over10 evaluation seeds; conditional on synthetic schedules
