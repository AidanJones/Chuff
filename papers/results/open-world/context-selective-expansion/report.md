# Selective temporal-model expansion

Token prediction only. Development seeds were observed during design; reserved seeds were frozen before evaluation.

## Development — middle-phase mean NLL

| Case | bank3 | switch_bank | online_order1 | online_order2 | iid_seen | selective |
|---|---:|---:|---:|---:|---:|---:|
| unchanged | 0.030 | 0.203 | 0.020 | 0.020 | 1.100 | 0.030 |
| known_context | 0.206 | 0.221 | 0.424 | 0.411 | 1.100 | 0.180 |
| rapid_known_switch | 1.228 | 0.431 | 0.846 | 0.746 | 1.100 | 0.495 |
| unsupported_rule | 1.423 | 0.744 | 0.922 | 0.412 | 1.100 | 0.509 |
| stochastic | 1.589 | 1.959 | 1.428 | 1.508 | 1.100 | 1.312 |
| new_symbol | 1.460 | 2.488 | 0.222 | 0.290 | 3.036 | 0.379 |
| one_off | 0.112 | 0.275 | 0.096 | 0.110 | 1.160 | 0.112 |
| unseen_period4 | 1.324 | 1.020 | 0.578 | 0.316 | 1.100 | 0.559 |
| unseen_balanced_order2 | 1.463 | 1.808 | 1.525 | 0.711 | 1.100 | 0.965 |
| unseen_order3 | 1.448 | 2.688 | 0.700 | 0.652 | 1.100 | 0.798 |
| unseen_period5 | 0.911 | 0.807 | 0.371 | 0.418 | 1.100 | 0.506 |

## Development — selective expansion events

| Case | Middle expansion seeds | Mean middle proposals | Median first middle delay | Models in middle |
|---|---:|---:|---:|---|
| unchanged | 0.00 | 0.00 | — | {'order1': 0, 'order2': 0} |
| known_context | 0.00 | 0.00 | — | {'order1': 0, 'order2': 0} |
| rapid_known_switch | 0.00 | 0.00 | — | {'order1': 0, 'order2': 0} |
| unsupported_rule | 1.00 | 1.00 | 53.0 | {'order1': 0, 'order2': 10} |
| stochastic | 0.00 | 0.00 | — | {'order1': 0, 'order2': 0} |
| new_symbol | 1.00 | 1.00 | 18.0 | {'order1': 10, 'order2': 0} |
| one_off | 0.00 | 0.00 | — | {'order1': 0, 'order2': 0} |
| unseen_period4 | 1.00 | 1.00 | 43.0 | {'order1': 0, 'order2': 10} |
| unseen_balanced_order2 | 1.00 | 1.00 | 53.0 | {'order1': 0, 'order2': 10} |
| unseen_order3 | 1.00 | 1.00 | 22.0 | {'order1': 10, 'order2': 0} |
| unseen_period5 | 1.00 | 1.00 | 27.0 | {'order1': 10, 'order2': 0} |

## Reserved — middle-phase mean NLL

| Case | bank3 | switch_bank | online_order1 | online_order2 | iid_seen | selective |
|---|---:|---:|---:|---:|---:|---:|
| unchanged | 0.030 | 0.203 | 0.020 | 0.020 | 1.100 | 0.030 |
| known_context | 0.206 | 0.221 | 0.424 | 0.411 | 1.100 | 0.180 |
| rapid_known_switch | 1.284 | 0.471 | 0.838 | 0.786 | 1.100 | 0.536 |
| unsupported_rule | 1.423 | 0.744 | 0.922 | 0.412 | 1.100 | 0.509 |
| stochastic | 1.560 | 2.003 | 1.427 | 1.493 | 1.100 | 1.332 |
| new_symbol | 1.460 | 2.488 | 0.222 | 0.290 | 3.036 | 0.379 |
| one_off | 0.112 | 0.275 | 0.096 | 0.110 | 1.160 | 0.112 |
| unseen_period4 | 1.324 | 1.020 | 0.578 | 0.316 | 1.100 | 0.559 |
| unseen_balanced_order2 | 1.463 | 1.808 | 1.525 | 0.711 | 1.100 | 0.965 |
| unseen_order3 | 1.448 | 2.688 | 0.700 | 0.652 | 1.100 | 0.798 |
| unseen_period5 | 0.911 | 0.807 | 0.371 | 0.418 | 1.100 | 0.506 |

## Reserved — selective expansion events

| Case | Middle expansion seeds | Mean middle proposals | Median first middle delay | Models in middle |
|---|---:|---:|---:|---|
| unchanged | 0.00 | 0.00 | — | {'order1': 0, 'order2': 0} |
| known_context | 0.00 | 0.00 | — | {'order1': 0, 'order2': 0} |
| rapid_known_switch | 0.00 | 0.00 | — | {'order1': 0, 'order2': 0} |
| unsupported_rule | 1.00 | 1.00 | 53.0 | {'order1': 0, 'order2': 30} |
| stochastic | 0.03 | 0.03 | 16.0 | {'order1': 0, 'order2': 1} |
| new_symbol | 1.00 | 1.00 | 18.0 | {'order1': 30, 'order2': 0} |
| one_off | 0.00 | 0.00 | — | {'order1': 0, 'order2': 0} |
| unseen_period4 | 1.00 | 1.00 | 43.0 | {'order1': 0, 'order2': 30} |
| unseen_balanced_order2 | 1.00 | 1.00 | 53.0 | {'order1': 0, 'order2': 30} |
| unseen_order3 | 1.00 | 1.00 | 22.0 | {'order1': 30, 'order2': 0} |
| unseen_period5 | 1.00 | 1.00 | 27.0 | {'order1': 30, 'order2': 0} |

Seed bootstrap within each partition, conditional on fixed token rules and designed scenarios; development seeds were observed during design and are not held out

Complexity penalty is charged per probability cell over the selection window; expansion requires sustained advantage over known-rule bank/switch and IID null.