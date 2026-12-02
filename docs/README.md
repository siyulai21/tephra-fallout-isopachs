# Guides and repository layout

Start at the [eruption catalogue](../eruptions/README.md) for a published result. For a new dataset, use the [intake and publication workflow](NEW_ERUPTION.md).

| Task | Guide |
|---|---|
| Decide whether an occurrence without a measured thickness can enter the fit | [Site decision protocol](methods/sites-without-measured-thickness.md) · [Worked B-Tm evidence](../data/audits/B-Tm/README.md) |
| Install the package and run an analysis | [Quick start](QUICKSTART.md) |
| Interpret a map, volume, interval or output file | [Output guide](OUTPUTS.md) |
| Understand the evidence behind a claim | [Validation guide](VALIDATION.md) |
| Look up equations, priors or diagnostics | [Statistical protocols](methods/README.md) |
| Add a model or contribute a change | [Method contract](ADDING_METHOD.md) · [Contributing](../CONTRIBUTING.md) |
| Track a replaced result or a move | [History](../CHANGELOG.md#earlier-results) · [Cleanup and retention checklist](maintenance/README.md#cleanup-with-every-change) |

## Repository layout

| Location | What belongs there |
|---|---|
| `eruptions/<slug>/` | One case home for maps, volumes, geographic prediction and the accepted input. All principal fits for a case share one audited input and one set of geographic holdouts. |
| `data/` | Original sources and hashes, row-level audit decisions and accepted CSVs. [Dataset catalogue](../data/datasets.json) |
| `docs/methods/` | [Model descriptions, evidence rules and statistical protocols](methods/README.md). |
| `comparisons/` | Cross-eruption validation and simulations. The directional comparison groups the principal fit, its paired control and earlier alternatives. [Directional studies](../comparisons/directional/README.md) |
| `src/` | Shared observation handling, regional registry, model families and reporting. [Code map](../src/README.md) |
| `benchmarks/` and `tests/` | Study reproduction, evidence verifiers and regression tests. [Benchmark commands](../benchmarks/README.md) |
| `templates/` | Optional notes and empty input schema for a new eruption. |
| `results/` at the repository root | Ignored scratch output. Reviewed publications live under their eruption. |
