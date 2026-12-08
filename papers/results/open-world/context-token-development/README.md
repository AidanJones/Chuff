# Context-inference development token pilot

This archive contains 120 streams, 34,560 token observations and 172,800
prequential predictions: six cases, two observation-corruption views, ten
development seeds and five predictors. These are explicit categorical
observations, not audio features. No admission policy, semantic relevance or
causal-discovery result is evaluated. See paper 11 for interpretation.

`input/protocol.json` preserves the settings saved before the full batch;
small verification fixtures were already observed. `observations.jsonl.gz`
contains the probabilities preceding each observation-driven update, resulting
context/posterior, evaluator-only latent/regime/corruption information and
first-seen flags. `summary.json` and `report.json` preserve per-stream and
seed-aggregated metrics; `report.md` is a compact overview.

The manifest hashes the executed predictor, runner, auditor, project metadata,
lockfile, protocol and outputs. Its runtime records Python 3.11.15 and NumPy
2.4.6. The numerical pilot itself imports only NumPy and standard-library
modules; project metadata/lockfile describe the surrounding project. The
minimal source snapshot can be used as a Python namespace package in an
isolated environment without Chuff installed.

From `python/`, in the matching locked project environment:

```powershell
uv run --no-sync python -m chuff_mpu.sim.audit_context ../papers/results/open-world/context-token-development
```

The auditor checks hashes, complete ordered coverage, matching runtime and
source bytes, and exactly regenerates all inputs, predictions, state labels,
summaries and seed intervals. It does not supply a second independently
implemented inference algorithm. A changed root source must be audited with
the matching saved snapshot, rather than updating historical hashes.

For isolated replay, set `PYTHONPATH` to this archive's
`source/python/src`, then use an isolated Python 3.11.15 environment with
NumPy 2.4.6. Verify the imported module paths point inside the snapshot;
an installed regular `chuff_mpu` package can override a namespace package.
For example, from the repository root:

```powershell
$env:PYTHONPATH=(Resolve-Path papers/results/open-world/context-token-development/source/python/src).Path
uv run --isolated --no-project --python 3.11.15 --with numpy==2.4.6 python -m chuff_mpu.sim.audit_context papers/results/open-world/context-token-development
```

Build a new archive from the project environment using the saved protocol:

```powershell
uv run --no-sync python -m chuff_mpu.sim.context_experiment --protocol ../papers/data/context-token-protocol.json --output ../papers/results/open-world/NEW-context-token-development
```

The builder refuses to overwrite an existing output and rejects a protocol
different from its explicit development version. Reserved seeds are listed
but never executed. Gzip container bytes can differ between reruns; compare
decoded rows, summaries and reports for numerical equality.

On this machine Windows application control blocked the existing venv
launcher. Execution used the already-installed managed Python 3.11.15
interpreter with `python/src` and the existing venv `Lib/site-packages` on
`PYTHONPATH`; dependencies and application-control policy were unchanged.
Regression tests used filesystem access for temporary-file operations.

The four-symbol support includes a reserved unseen slot. Probability-cell
counts are not total memory; Bank 2/3 also store likelihood windows, priors
and beliefs. Banks receive B pretraining unavailable to the single online
predictors. Clean nonstochastic seed runs are identical, so their bootstrap
intervals do not measure uncertainty over different rule families.

Null recovery values must be read with their applicability/censoring fields.
The initial-NLL recovery target is inappropriate as a criterion of optimal
calibration to an irreducibly stochastic process. Return-minus-initial NLL
includes changed boundary history and context lag even when parameters stay
fixed; it is not a pure forgetting metric. Uncertain and unexplained are
separate model outputs, and neither identifies a true physical cause.
