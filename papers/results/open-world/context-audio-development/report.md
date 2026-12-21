# Matched context-change audio and token diagnostics

Development observations only. Waveform learners receive mixture audio only; oracle tokens are evaluator-only.

## Middle-phase mean prequential NLL

| Case | Arm | frozen | online_order1 | online_order2 | bank2 | bank3 | iid_seen |
|---|---|---:|---:|---:|---:|---:|---:|
| unchanged | oracle | 0.159 | 0.196 | 0.228 | 0.159 | 0.159 | 1.100 |
| unchanged | waveform | 0.172 | 0.215 | 0.240 | 0.172 | 0.172 | 1.100 |
| known_context | oracle | 4.264 | 1.108 | 1.084 | 0.577 | 0.555 | 1.100 |
| known_context | waveform | 4.237 | 1.097 | 1.095 | 0.591 | 0.569 | 1.100 |
| unsupported_rule | oracle | 2.142 | 1.210 | 1.079 | 1.793 | 1.590 | 1.100 |
| unsupported_rule | waveform | 2.142 | 1.209 | 1.073 | 1.797 | 1.585 | 1.100 |
| stochastic | oracle | 2.661 | 1.768 | 1.820 | 2.690 | 1.762 | 1.100 |
| stochastic | waveform | 2.674 | 1.750 | 1.805 | 2.702 | 1.745 | 1.100 |
| background_change | oracle | 0.159 | 0.196 | 0.228 | 0.159 | 0.159 | 1.100 |
| background_change | waveform | 0.590 | 0.580 | 0.626 | 0.590 | 0.590 | 1.100 |
| channel_change | oracle | 0.159 | 0.196 | 0.228 | 0.159 | 0.159 | 1.100 |
| channel_change | waveform | 0.198 | 0.254 | 0.271 | 0.198 | 0.198 | 1.100 |
| source_change | oracle | 0.159 | 0.196 | 0.228 | 0.159 | 0.159 | 1.100 |
| source_change | waveform | 2.386 | 2.100 | 1.723 | 2.150 | 1.667 | 1.100 |
| joint_change | oracle | 4.264 | 1.108 | 1.084 | 0.577 | 0.555 | 1.100 |
| joint_change | waveform | 3.000 | 2.352 | 1.873 | 2.402 | 1.911 | 1.100 |

## Waveform-only token perception

| Case | Phase | Emitted | Correct | Wrong | Abstain | Cond. accuracy | Probe false-token | No-target false-token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| unchanged | 0 | 0.994 | 0.994 | 0.000 | 0.006 | 1.000 | 0.000 | 0.000 |
| unchanged | 1 | 0.997 | 0.997 | 0.000 | 0.003 | 1.000 | 0.000 | 0.000 |
| unchanged | 2 | 0.997 | 0.991 | 0.006 | 0.003 | 0.994 | 0.000 | 0.000 |
| known_context | 0 | 0.994 | 0.994 | 0.000 | 0.006 | 1.000 | 0.000 | 0.000 |
| known_context | 1 | 0.997 | 0.994 | 0.003 | 0.003 | 0.997 | 0.000 | 0.000 |
| known_context | 2 | 0.997 | 0.991 | 0.006 | 0.003 | 0.994 | 0.000 | 0.000 |
| unsupported_rule | 0 | 0.994 | 0.994 | 0.000 | 0.006 | 1.000 | 0.000 | 0.000 |
| unsupported_rule | 1 | 0.997 | 0.994 | 0.003 | 0.003 | 0.997 | 0.000 | 0.000 |
| unsupported_rule | 2 | 0.997 | 0.991 | 0.006 | 0.003 | 0.994 | 0.000 | 0.000 |
| stochastic | 0 | 0.994 | 0.994 | 0.000 | 0.006 | 1.000 | 0.000 | 0.000 |
| stochastic | 1 | 1.000 | 0.997 | 0.003 | 0.000 | 0.997 | 0.000 | 0.000 |
| stochastic | 2 | 0.997 | 0.991 | 0.006 | 0.003 | 0.994 | 0.000 | 0.000 |
| background_change | 0 | 0.994 | 0.994 | 0.000 | 0.006 | 1.000 | 0.000 | 0.000 |
| background_change | 1 | 0.884 | 0.884 | 0.000 | 0.116 | 1.000 | 0.000 | 0.000 |
| background_change | 2 | 0.916 | 0.916 | 0.000 | 0.084 | 1.000 | 0.000 | 0.000 |
| channel_change | 0 | 0.994 | 0.994 | 0.000 | 0.006 | 1.000 | 0.000 | 0.000 |
| channel_change | 1 | 0.994 | 0.991 | 0.003 | 0.006 | 0.997 | 0.000 | 0.000 |
| channel_change | 2 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| source_change | 0 | 0.994 | 0.994 | 0.000 | 0.006 | 1.000 | 0.000 | 0.000 |
| source_change | 1 | 0.647 | 0.309 | 0.338 | 0.353 | 0.412 | 0.000 | 0.000 |
| source_change | 2 | 0.606 | 0.284 | 0.322 | 0.394 | 0.396 | 0.000 | 0.000 |
| joint_change | 0 | 0.994 | 0.994 | 0.000 | 0.006 | 1.000 | 0.000 | 0.000 |
| joint_change | 1 | 0.459 | 0.206 | 0.253 | 0.541 | 0.374 | 0.000 | 0.000 |
| joint_change | 2 | 0.469 | 0.203 | 0.266 | 0.531 | 0.376 | 0.000 | 0.000 |

Seed bootstrap conditional on fixed procedural source synthesis; audio noise and channel vary by environment seed; paired differences use identical seeds

Oracle arm consumes evaluator true source tokens; waveform arm consumes only frontend-decoded tokens and leaves predictor state unchanged on abstention. Probe false-token is the rate a waveform-only observer still marks a token after evaluator removal of the current source; no-target control is a matched background-only stream.