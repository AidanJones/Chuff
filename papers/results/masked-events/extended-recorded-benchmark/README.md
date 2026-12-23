# Extended recorded full-duration benchmark

Fresh source-disjoint benchmark for `ch-6w4.11.1` using all full-duration
recordings in the extended catalog: six speech clips (FSDD, 0.31–0.64 s),
two footstep recordings (Freesound CC0 previews, 3.55–14.66 s) and two
sustained alarms (Wikimedia Commons originals, 14.41–75.63 s) per split.
Development seeds 8000–8001 use development foreground source groups and
fold-3 active-support ESC-10 background recordings; evaluation seeds
8100–8104 use separate evaluation foreground groups and fold-5 published
ESC-10 background recordings. Background source IDs are disjoint between
the two catalogs. Every clip is played in full, three times per stream, with
no cropping; 21 streams and 68,256 waveform-only decisions were audited.

The continuous background is overlap-added from complete 5 s recorded
background grains with analysis-session 50% overlap and random grain choice
(not cyclic), a common seed-varying room/microphone channel, and whole-clip
post-channel -6 dB calibration. `recorded` has stationary grains; `changed`
adds 1.3 Hz modulation and a halfway level/340 Hz spectral step. The
`recorded/-6/control` suite mutes all foreground episodes while keeping the
same stream length and background. Everything is mixture-only; labels,
episode boundaries, clean stems and source-removal probes are evaluator-only.
One foreground episode plays at a time (overlapping-source robustness is
tracked separately in `ch-6w4.11.3`).

Eight modes are compared with defaults unchanged: `quiet_band`,
`continuous_quiet` (ContinuousFrameWindowAdapter wrapper), `pcen`, `mcra`,
and aligned/multi-exemplar `cosine`, `aligned`, `multi`, `aligned_multi`
learners. From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.extended_recorded_benchmark audit --folder ../papers/results/masked-events/extended-recorded-benchmark
```

Fresh evaluation means over five seeds:

| Suite | Mode | Episode detected | Localized episode detected | Episode repeat identity | Localized repeat identity | Wrong identity | Background attention | Background admissions |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| recorded/-6/positive | quiet_band | .773 | .587 | .220 | .200 | .340 | .678 | 0.2 |
| recorded/-6/positive | pcen | .247 | .047 | .040 | .000 | .003 | .050 | 0.2 |
| recorded/-6/positive | mcra | .813 | .607 | .220 | .200 | .245 | .567 | 1.2 |
| recorded/-6/positive | aligned | .773 | .587 | .220 | .180 | .355 | .678 | 0.2 |
| recorded/-6/positive | aligned_multi | .773 | .587 | .240 | .200 | .396 | .678 | 0.2 |
| changed/-6/positive | quiet_band | .973 | .780 | .160 | .120 | .483 | .833 | 0.6 |
| changed/-6/positive | aligned_multi | .973 | .780 | .180 | .180 | .506 | .833 | 0.4 |
| recorded/-6/control | quiet_band | — | — | — | — | — | .648 | 6.6 |
| recorded/-6/control | pcen | — | — | — | — | — | .049 | 1.6 |
| recorded/-6/control | mcra | — | — | — | — | — | .564 | 11.4 |
| recorded/-6/control | aligned_multi | — | — | — | — | — | .648 | 4.6 |

`continuous_quiet` exactly matched `quiet_band` on every stream/metric, as
expected from the adapter equality contract. Full metadata (duplicate
prototype admissions, source-deletion repeat identity, source-dependent
repeat rate, development summaries) is in `report.json`/`summary.json`.
Notably, MCRA detected more episodes than quiet-band on `recorded` (.813 vs
.773) but committed 1.2 vs 0.2 background prototypes; PCEN suppressed
background attention/admissions but missed almost all speech/footstep/alarm
foregrounds; default quiet-band and its aligned variants over-attended
background and committed multiple prototypes. Aligned_multi reduced
duplicate prototype admissions on `recorded` by -2.6 [−3.8, −1.2] and on
`changed` by -2.2 [−2.8, −1.6], and control background admissions by -2.0
[−2.8, −1.2], but increased wrong identity on `recorded` by +.056
[.047, .065] and showed no repeat-identity gain (.200 vs .200 localized).
Source-deletion repeat identity remained low (.00–.24) and does not
establish clean separation. All old archives and defaults are unchanged.

Scope limits: backgrounds are overlap-added recorded ESC-10 5 s grains, not
a physical room/microphone measurement; extended clips contain their own
ambience and lack onset annotations; one foreground at a time; no semantic
category recognition or field robustness claim. Development and evaluation
splits are source-group disjoint; future tuning requires new frozen sources.
