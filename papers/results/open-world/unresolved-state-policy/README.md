# Bounded unresolved-state policy comparison

Synthetic token/event simulation for `ch-6w4.3.1.4` on seeds 5700–5709 (100
streams = 5 cases × 2 policies × 10 seeds, 96 steps each). Initial and return
phases repeat known classes 0,1,2; middle cases are unchanged, one transient
surprise (token3 once), sustained mismatch (token3 repeated for 32 steps),
irreducible IID uniform noise over 0..3, and a useful one-off (token3 once with
explicit external feedback one step later). Both policies keep four permanent
prototype slots, eight bounded pending entries and an eight-step pending TTL;
an online order1 predictor provides mixture-side prediction error.

`two_sighting` admits a novel token after two non-adjacent observations and has
no explicit unresolved output. `bounded_unresolved` exposes an explicit
unresolved state on mismatch, requires at least three sightings, 75% density
in an eight-step window and .25 nat error improvement before permanent
admission, and treats explicit feedback as immediate response evidence without
bypassing permanent-admission criteria. Equal budgets are explicit slots, not
total RAM; feedback is the only relevance signal.

From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.unresolved_state_policy audit --folder ../papers/results/open-world/unresolved-state-policy
```

Results: bounded unresolved gives 100% abstention coverage on transient
surprise/irreducible noise/useful one-off (transient one-step latency, no
false permanent admission), admits the sustained new class after six
observations while keeping it unresolved for the first five, and reduces
irreducible-noise false admissions from 1.00/stream (two-sighting) to 0.00
with recognition risk from .721 to .000; feedback latency is one step.
Evidence is in this archive; no audio or semantic-relevance claim is made.
