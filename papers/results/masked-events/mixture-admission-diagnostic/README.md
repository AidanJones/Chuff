# Mixture-only admission evidence diagnostic

Observed-data diagnostic for `ch-6w4.10.9` built from the frozen
published-evaluation traces and feature-dependence vectors (fold 4, already
observed). It computes learner-accessible descriptors from mixture-only
observations and stored vectors only: salience, novelty, region duration,
band entropy, top-band fraction, temporal segment cosine, distance to stored,
candidate gap/hits, own prior-10 attention/admission rates and recent
embedding similarity. Clean stems, removal probes, target labels and
evaluation bed outcomes never enter the feature computation; bed/without-
current outcomes are used only after the fact to report conditional deletion
diagnostics and feature AUCs.

From `python/`:

```powershell
uv run --no-sync python -m chuff_mpu.sim.admission_evidence audit --root ../papers/results/masked-events --folder ../papers/results/masked-events/mixture-admission-diagnostic
```

The report gives conditional bed-match counts by mode/stage/context,
per-recording birth/admission breakdown and feature AUC/means. For example,
among target-window changed-audio births Quiet160 has 152/853 bed matches,
selected PCEN 531/1434, MCRA raw 165/535 and adaptive-gain 109/950; admission
conditional bed rates are higher (e.g. Quiet160 348/478, MCRA raw 412/454).
Lower salience and higher temporal-segment correlation repeatedly rank above
chance for bed reproducibility (e.g. Quiet160 admission salience AUC .21,
temporal cosine AUC .63), but no single feature cleanly separates cases and
broadband/one-off recordings remain explicit counterexamples in the
per-recording report. No admission threshold or policy is selected here:
any policy must be frozen before a fresh source-disjoint evaluation. Evidence
is preserved in `papers/results/masked-events/mixture-admission-diagnostic/`.
