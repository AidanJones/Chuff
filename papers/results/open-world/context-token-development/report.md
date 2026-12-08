# Context-inference token pilot

Development observations only. Lower prequential NLL is better; no audio or semantic relevance is tested.

| Case | Corruption probability | Frozen | Online order 1 | Online order 2 | Two-model bank | Bank with unexplained | Unexplained middle % |
|---|---:|---:|---:|---:|---:|---:|---:|
| unchanged | 0.00 | 0.030 | 0.020 | 0.020 | 0.030 | 0.030 | 0.0 |
| known_context | 0.00 | 4.218 | 0.424 | 0.411 | 0.215 | 0.206 | 0.0 |
| new_symbol | 0.00 | 2.626 | 0.222 | 0.290 | 2.626 | 1.460 | 91.7 |
| unsupported_rule | 0.00 | 2.103 | 0.922 | 0.412 | 1.633 | 1.423 | 0.0 |
| stochastic | 0.00 | 2.759 | 1.421 | 1.507 | 2.586 | 1.576 | 76.7 |
| one_off | 0.00 | 0.112 | 0.096 | 0.110 | 0.112 | 0.112 | 0.0 |
| unchanged | 0.02 | 0.145 | 0.171 | 0.126 | 0.145 | 0.146 | 0.0 |
| known_context | 0.02 | 4.162 | 0.514 | 0.525 | 0.328 | 0.316 | 0.2 |
| new_symbol | 0.02 | 2.644 | 0.370 | 0.404 | 2.652 | 1.465 | 90.4 |
| unsupported_rule | 0.02 | 2.095 | 0.961 | 0.523 | 1.665 | 1.434 | 5.5 |
| stochastic | 0.02 | 2.760 | 1.397 | 1.498 | 2.559 | 1.594 | 75.3 |
| one_off | 0.02 | 0.223 | 0.241 | 0.209 | 0.223 | 0.230 | 0.5 |

Paired seed bootstrap, conditional on fixed token rules; clean deterministic conditions can have degenerate intervals

First confirmation from two consecutive 12-observation windows within initial mean NLL + 0.1; null means censored, or inapplicable as flagged
