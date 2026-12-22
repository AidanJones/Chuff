# Sustained foreground tracking evaluation

Paired fresh-split evaluation for `ch-6w4.6` comparing the archived
`BandForegroundLearner` (`quiet_band`) with the opt-in
`SustainedBandForegroundLearner` (`chuff.foreground.sustained-band.v1`).
Defaults and archived quiet-band outputs are unchanged. Fresh evaluation uses
seeds 7300–7309; seeds 6600–6601 and 6900–7209 were observed development
evidence during method iteration (including background-change leakage and
contested-floor promotion fixes) and are not sealed evaluation. Protocol:
`papers/data/sustained-tracking-protocol.json`.

The sustained learner follows the dominant mel-band trace against the prior
tracked bed (`trace >3.0` for >=55% of a closed region and dominant-band
fraction >=55%, minimum .45 s), so a long tonal alarm is not hidden by its
own energy in the quiet-frame floor. A loud-floor persistence tracker freezes
background updates while the floor energy ratio is >1.5; after three
consecutive elevated windows the change is absorbed as background, provisional
prototypes are rolled back and candidates cleared. Permanent promotions for
sustained-only regions are deferred while the floor is elevated; stronger
baseline regions still promote. Cross-window feature carry is implemented,
but zero merges occurred in this evaluation. Stationary hum/fan drift and the
halfway level/spectral change are tested in pure background controls with no
nuisance.

Suites: extended procedural inventory (`extended`) and the archived
cross-window continuous-alarm scene (`boundary`) at -6 and 0 dB, plus pure
stationary backgrounds (`background`) and boundary-scene background control
(`boundary_background`). Means over 10 seeds with paired seed bootstrap
differences:

| Suite | Mode | Detection | Repeat identity | Long-alarm detected | Boundary episode detected | Later-episode identity | Background attention | False admissions |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| extended/-6 | quiet | 0.819 | 0.570 | 0.523 | — | — | 0.065 | 0.000 |
| extended/-6 | sustained | 0.898 | 0.610 | 0.961 | — | — | 0.078 | 0.000 |
| extended/0 | quiet | 0.990 | 0.765 | 0.950 | — | — | 0.065 | 0.000 |
| extended/0 | sustained | 0.983 | 0.718 | 0.992 | — | — | 0.078 | 0.000 |
| boundary/-6 | quiet | 0.630 | 0.502 | — | 1.000 | 0.613 | 0.000 | 0.000 |
| boundary/-6 | sustained | 0.979 | 0.659 | — | 1.000 | 0.805 | 0.021 | 0.000 |
| boundary/0 | quiet | 0.634 | 0.497 | — | 1.000 | 0.608 | 0.000 | 0.000 |
| boundary/0 | sustained | 0.987 | 0.669 | — | 1.000 | 0.816 | 0.021 | 0.000 |
| background/-6,-0 | quiet | — | — | — | — | — | 0.000 | 0.000 |
| background/-6,-0 | sustained | — | — | — | — | — | 0.017 | 0.000 |
| boundary_background/-6 | quiet | — | — | — | — | — | 0.000 | 0.000 |
| boundary_background/-6 | sustained | — | — | — | — | — | 0.017 | 0.000 |

Paired differences (sustained minus quiet): extended/-6 long-alarm detection
+.438 [.284, .579], long-alarm recognised +.283 [.124, .449], overall
detection +.079 [.043, .117], repeat identity +.040 [-.001, .086]; boundary
/-6 detection +.349 [.338, .362], later-episode identity +.192 [.101, .262];
extended/0 detection -.007 [-.016, .004], repeat identity -.047 [-.062,
-.029], long-alarm detection +.042 [-.023, .150]. Thus the sustained method
addresses the -6 dB long-alarm failure and boundary-crossing events while
trading a small repeated-foreground identity decrease at 0 dB (near ceiling).
All pure stationary-background controls have zero false admissions; their
attention is 0.017 from two windows around the halfway background change
before absorption. Nuisance admissions are zero for both modes. Prototype
duplicate-class admissions rose by +0.2 at -6 dB/extended (95% interval
0.0–0.5), an instability not resolved here. Procedural scenes only; no
field, semantic-relevance or recorded-audio claim.

From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.sustained_tracking_experiment audit --folder ../papers/results/masked-events/sustained-tracking-evaluation
```

Archive contains 16,800 waveform-only decisions, per-row metrics, summaries,
paired bootstrap report, protocol and source snapshots.
