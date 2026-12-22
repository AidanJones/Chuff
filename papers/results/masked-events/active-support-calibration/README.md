# Active-support SNR calibration without cropping

Observed-data calibration study for `ch-6w4.1.4` on a fresh source-disjoint
ESC-10 fold-3 split (ten full 5-second recordings, original source IDs
disjoint from all previously observed folds). Full episodes remain 5 seconds;
an independently defined evaluator-only active-support mask marks 10 ms frames
whose RMS is at least -20 dB relative to the peak frame RMS of the isolated
source recording. The mask is energy-based, not an annotation of event purity
or field foreground; selected clips can contain other acoustic content.

Two calibration schemes are compared on seeds 4500–4502 positive/no-target
controls: `whole` (existing full-episode post-channel current/residual SNR
-6 dB) and `active` (scale the same full episode so active-support post-
channel current/residual SNR equals -6 dB). Quiet-band and adaptive-gain
frontends are evaluated episode-aware with source-deletion probes and
matched controls. `input/protocol.json` fixes the design; `input/catalog.json`
and `input/LICENSE` preserve attribution; `observations.jsonl.gz`,
`summary.json` and `analysis.json` store rows, per-run metrics and paired
summaries.

From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.active_support_calibration audit --folder ../papers/results/masked-events/active-support-calibration
```

The auditor verifies source/input/output hashes, the complete fold-3 paired
matrix, active-target SNR (±1e-5), episode-aware metrics and analysis.
Active-support fractional occupancy averaged .432 (range .114–.866). Whole-
calibration achieved active-support ratios of mean -0.64 dB (std 4.82,
range -5.90 to +11.08); active-calibration achieved whole-episode ratios of
mean -11.36 dB (std 4.82, range -23.08 to -6.10). One-second window ratios
remained variable in both schemes (whole mean -9.90/std 17.60, range -69.94
to +8.77, 10.7% undefined; active mean -15.17/std 19.51, range -81.19 to
+7.70, 10.7% undefined). Episode-aware quiet-band strict repeat identity
changed from .433 (whole) to .133 (active), and adaptive from .133 to .033;
no-target controls had identical audio and background admissions and no
episode claims. These measurements show the calibration choice materially
changes expressed SNR and recognition on source-disjoint recordings; they do
not justify silently replacing the archived full-episode protocol.
