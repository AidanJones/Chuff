# Integrated bounded aligned/multi-exemplar learner matching

Fresh procedural evaluation for `ch-6w4.10.10` implementing the opt-in
`AlignedBandForegroundLearner` (`chuff.foreground.aligned-band.v1`). Default
`ForegroundLearner`/`BandForegroundLearner` behavior and frozen archives are
unchanged. Four matching strategies share the same settings and differ only
in the matcher: `cosine` (single stored embedding), `aligned` (bounded
mel-band scale search 0.9–1.1, 21 log steps), `multi` (bounded causal bank of
up to 4 exemplars appended after matched duplicates), and `aligned_multi`
(both). Matching uses only stored prototype vectors and the current
observation embedding; labels/transform parameters never enter matching.
`npz` snapshots persist primary embeddings, identifiers, hits, bank counts and
bank vectors (up to 4 per prototype). Strategy settings were frozen before
fresh evaluation seeds 6000–6004; development seeds 5900–5901 were observed.

Nine suites cover reference/pitch/duration/pitch+duration with input and
post-residual SNR targeting at -6 dB, plus a pure-background input control
(120 rounds, 21,600 decisions). From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.aligned_learner_experiment audit --folder ../papers/results/masked-events/aligned-learner-evaluation
```

Post-residual paired means over five seeds:

| Source factor | Strategy | Repeat identity | Localized repeat identity | Wrong identity | Background admissions | Deletion repeat identity |
|---|---|---:|---:|---:|---:|---:|
| Reference | cosine | .234 | .369 | .174 | 1.0 | .006 |
| Reference | aligned | .257 | .410 | .190 | .8 | .006 |
| Reference | multi | .252 | .394 | .206 | .8 | .006 |
| Reference | aligned_multi | .301 | .462 | .185 | .6 | .018 |
| Pitch | cosine | .137 | .227 | .169 | 1.0 | .006 |
| Pitch | aligned | .189 | .317 | .191 | .8 | .006 |
| Pitch | multi | .147 | .246 | .201 | .8 | .006 |
| Pitch | aligned_multi | .238 | .401 | .216 | .8 | .006 |
| Duration | cosine | .172 | .259 | .190 | .8 | .006 |
| Duration | aligned | .227 | .338 | .207 | .8 | .006 |
| Duration | multi | .221 | .334 | .211 | .8 | .006 |
| Duration | aligned_multi | .248 | .378 | .232 | .8 | .006 |
| Pitch+duration | cosine | .119 | .192 | .179 | 1.0 | .006 |
| Pitch+duration | aligned | .187 | .307 | .197 | .8 | .006 |
| Pitch+duration | multi | .173 | .280 | .195 | .8 | .006 |
| Pitch+duration | aligned_multi | .190 | .313 | .247 | .8 | .006 |

Paired aligned_multi-minus-cosine localized repeat identity (95% bootstrap
interval): reference +.094 [.035,.151], pitch +.174 [.132,.216], duration
+.119 [.066,.172], combined +.121 [-.004,.228]. Wrong identity rises
significantly on pitch (+.047 [.018,.076]) and combined (+.067 [.007,.137]);
background admissions fall .2/stream (interval -.6 to 0) but remain >0; the
pure-background input control still admits .8–1.2 prototypes per stream across
strategies. Memory footprint rises: e.g. reference/post_residual mean stored
vectors 4.8 for cosine/aligned vs 15.4 for multi/aligned_multi (max bank 4);
deletion probes recognized at most one window (~.006–.018), so source-deletion
identity remains near zero. Input-SNR suites are in the archive and show the
same qualitative ordering. These procedural gains do not establish recorded
or field robustness; the separate recorded-speech follow-up
(`aligned-learner-recorded-evaluation/`) shows the matcher does not transfer
and increases cross-recording merges. Archive includes raw decisions,
summaries, paired report, source/protocol snapshots and audit.
