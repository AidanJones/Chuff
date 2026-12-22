# Temporal and action-conditioned prediction versus dream interpolation

Synthetic token/action simulation for `ch-6w4.3.1.5` (30 streams = 3 conditions
× 10 evaluation seeds 5200–5209, 2,880 observations, 3 predictors). Exogenous
tokens follow a cyclic process with a fixed noise probability; owned calls at
steps 1,5,9,... cycle actions 0,1,2 and elicit partner-response tokens after a
two-step delay, overwriting the exogenous token on the due step. Conditions are
stable response, response-rule change at step 48, and increased exogenous noise
after step 48. Predictors maintain explicit bounded records (≤32 observations
or 18 count cells) and use only past observations/owned actions.

`dream_interpolation` samples two stored one-hot observations and interpolates
them randomly with a .02 probability floor; `temporal_passive` learns a 3×3
exogenous transition table without actions; `temporal_action` learns separate
exogenous and delayed response tables. Checkpoints are prequential NLL, Brier,
cosine surprise, learning progress (early minus late pre-change NLL) and
nuisance sensitivity (after-change minus late pre-change NLL).

From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.temporal_action_prediction audit --folder ../papers/results/open-world/temporal-action-prediction
```

The auditor replays every stream and verifies hashes, summaries and paired
bootstrap report. No legacy dream/mood default changed. Results show temporal
predictors beat random interpolation (stable NLL 0.767 temporal action, 1.130
passive versus 2.511 dream; Brier .481/.661/.995), and action conditioning
adds .363 nats over passive temporal prediction in the stable condition.
Response-rule change raises action-predictor nuisance delta to .084 and
increased exogenous noise to .160. Synthetic token-only evidence; not semantic
importance or audio perception.
