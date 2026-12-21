# Frozen context-inference replication

Reserved seeds 3400-3429 and pre-specified unseen rule families; token prediction only.

## Observed families — middle-phase mean NLL

| Case | Corruption | frozen | online_order1 | online_order2 | frozen_order2 | mixed_order1 | mixed_order2 | bank2 | bank3 | iid_seen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| unchanged | 0.00 | 0.030 | 0.020 | 0.020 | 0.018 | 0.708 | 0.031 | 0.030 | 0.030 | 1.100 |
| known_context | 0.00 | 4.218 | 0.424 | 0.411 | 3.335 | 0.709 | 0.075 | 0.215 | 0.206 | 1.100 |
| new_symbol | 0.00 | 2.626 | 0.222 | 0.290 | 3.061 | 2.920 | 3.063 | 2.626 | 1.460 | 3.036 |
| unsupported_rule | 0.00 | 2.103 | 0.922 | 0.412 | 2.040 | 0.709 | 1.409 | 1.633 | 1.423 | 1.100 |
| stochastic | 0.00 | 2.851 | 1.429 | 1.511 | 2.174 | 1.915 | 2.506 | 2.697 | 1.574 | 1.100 |
| one_off | 0.00 | 0.112 | 0.096 | 0.110 | 0.114 | 0.778 | 0.127 | 0.112 | 0.112 | 1.160 |
| unchanged | 0.02 | 0.164 | 0.182 | 0.132 | 0.119 | 0.766 | 0.175 | 0.164 | 0.167 | 1.100 |
| known_context | 0.02 | 4.158 | 0.510 | 0.523 | 3.283 | 0.760 | 0.205 | 0.332 | 0.325 | 1.100 |
| new_symbol | 0.02 | 2.651 | 0.379 | 0.418 | 2.995 | 2.901 | 3.032 | 2.659 | 1.476 | 2.985 |
| unsupported_rule | 0.02 | 2.148 | 0.965 | 0.527 | 2.053 | 0.763 | 1.474 | 1.689 | 1.447 | 1.100 |
| stochastic | 0.02 | 2.863 | 1.399 | 1.497 | 2.174 | 1.916 | 2.517 | 2.703 | 1.567 | 1.100 |
| one_off | 0.02 | 0.241 | 0.254 | 0.216 | 0.209 | 0.834 | 0.263 | 0.241 | 0.244 | 1.160 |

## Unseen families — middle-phase mean NLL

| Case | Corruption | frozen | online_order1 | online_order2 | frozen_order2 | mixed_order1 | mixed_order2 | bank2 | bank3 | iid_seen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| unseen_period4 | 0.00 | 2.051 | 0.578 | 0.316 | 2.199 | 0.709 | 2.112 | 0.858 | 1.324 | 1.100 |
| unseen_balanced_order2 | 0.00 | 2.849 | 1.525 | 0.711 | 2.647 | 1.852 | 2.054 | 3.702 | 1.463 | 1.100 |
| unseen_order3 | 0.00 | 3.073 | 0.700 | 0.652 | 2.534 | 2.490 | 3.294 | 2.548 | 1.448 | 1.100 |
| unseen_period4 | 0.02 | 2.083 | 0.650 | 0.422 | 2.200 | 0.764 | 2.147 | 0.997 | 1.351 | 1.100 |
| unseen_balanced_order2 | 0.02 | 2.855 | 1.481 | 0.820 | 2.625 | 1.847 | 2.064 | 3.552 | 1.494 | 1.100 |
| unseen_order3 | 0.02 | 3.048 | 0.739 | 0.712 | 2.514 | 2.457 | 3.258 | 2.558 | 1.448 | 1.100 |

## Notes

Paired seed bootstrap over 30 reserved seeds, conditional on fixed token rules and designed families; clean deterministic trajectories have degenerate intervals

Two consecutive 12-observation windows within initial mean NLL + 0.1; stochastic case also reports recovery relative to optimal log(3) and NLL minus log(3)

For bank modes, a scored observation is a false switch when the confident context label is a known component A or B and differs from the phase's expected rule; phases with no bank component expected count any confident A/B as a false switch; uncertain and unexplained are reported separately.

At the first return-phase step, each predictor is compared with a deep-copied end-of-initial-phase state whose token history is replaced by the actual current history; both then observe the return-phase stream in lockstep. Delta=actual phase-2 NLL - matched-history clone phase-2 NLL.
