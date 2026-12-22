# Information-seeking probe calls under an explicit budget

Synthetic token/action simulation for `ch-6w4.3.1.6` (90 streams = 3
conditions × 3 policies × 10 seeds 5500–5509, 96 steps each). A fixed
exogenous token schedule is shared across every policy and condition. Calls at
the declared opportunities may produce a self-echo after one step and a
partner response after three steps, with separate prediction of both
consequences. Hidden hypotheses are four combinations of two partner rules
and echo on/off; the mechanism starts at `(R0, echo_off)` and changes at step
48 in `partner_change` or `echo_change` conditions; `stable` is a control.
Posterior updates use deterministic response/echo likelihoods with 2%
emission noise and .001 per-step switch hazard. Policies compare passive
listening, random probes and hypothesis-directed calls maximizing expected
information gain under a shared budget of 12 calls and .05 nats call cost.

From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.information_seeking_probes audit --folder ../papers/results/open-world/information-seeking-probes
```

The auditor replays all streams and verifies hashes, summaries and paired
report. Results: passive gets 0 bits information and never adapts; random
uses 11.8 calls, information gain .90 pre-change, resolves partner change 8/10
(median 15.5 steps) and echo change 2/10 (34.5); hypothesis-directed uses
11.6/12 calls, 1.83 bits pre-change, resolves partner change 8/10 (median 8)
and echo change 3/10 (median 18), with 6.4 echo observations and .38 echo-mode
accuracy versus 5.2/.29 random. Calls cost gives similar task costs; no audio
hardware, semantic importance or microphone echo-cancellation claim is made.
Physical booth validation remains in `HUMAN_TODO.md`.
