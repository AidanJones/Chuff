# Startup contamination and independent-masker overlap evaluation

Frozen evaluation of `ch-6w4.10.4.2.3` on fresh seeds 4300–4304 across seven
factorial cases: stationary clean/contaminated single or overlap, and
stationary→fast clean/contaminated overlap/single variants, each with matched
no-target controls (70 streams, 8,400 windows, 25,200 actual decisions across
adaptive, guarded-v2 and provisional-v3 actors).

`StartupOverlapScene` renders independent target and masker schedules from
separate RNG streams and continuous component stems. Contaminated cases inject
target episodes into the first three calibration windows; overlap cases add a
separate masker factory at 0 dB input SNR. The target source is scaled so its
current post-channel contribution has exact -6 dB residual SNR against the
residual that includes background, prior tails and any simultaneous masker.
`without_current_source_audio` removes only the current target; it can still
contain the masker and prior masks/tails. This is an intentional
current-source-only deletion boundary and is recorded in
`source_parameters.source_removal_residual_contains_masker`.

From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.startup_overlap_experiment --audit ../papers/results/masked-events/startup-overlap-evaluation
```

The auditor verifies source/input/output hashes, the complete paired matrix,
six-window target-schedule pairing after warmup, target post-channel SNR,
component stem sums, actor guard telemetry, phase/diagnostic summaries,
nuisance split counts and paired seed estimates. `input/protocol.json`
preserves the frozen design and limitations; all actors receive mixture audio
only. No live default changes.

Observed results (5 seeds, paired intervals descriptive): independent maskers
dominate background attention (~97–99%) and add 3.2–4.0 masker-only
admissions per positive stream, so overlap performance should be read as an
interference stress test, not a target-only metric. Startup contamination
changes stationary single localized repeat identity from .457 to .438 and
leaves stationary overlap identity unchanged (.137 both); stationary→fast
transition clean single drops identity to .350 with .111 false attention
versus stationary clean single .457/0. Overlap lowers repeat identity to
.119–.137. Provisional v3 removes .2 after-change false admissions per stream
relative to guarded v2 in fast overlap controls/positives and has no
source-deletion identity; all 12.8 overlap target windows per positive stream
retain masker in the current-source residual.
