# Working on this repository

Preserve source records, units, row identities, checksums and site-level decisions. Keep the original source qualifier in the audit, fit each lower-only thickness at its reported value, and retain upper limits and ranges as likelihood events. [Observation and plotting contract](docs/methods/reported-minimum-fitting.md) · [Source review and intake](docs/NEW_ERUPTION.md)

Use the same accepted input for the fit, maps and volume estimates. Geographic deletions recompute their source partition, continuation and model from training evidence. Record the input and source geometry hashes, fold membership, whole-field uncertainty and numerical warnings. Inspect proximal, intermediate and full-deposit isopachs and how they track the field evidence. [Validation](docs/VALIDATION.md) · [Publication checklist](docs/maintenance/README.md#cleanup-with-every-change)

```sh
python -m pytest -q
python -m benchmarks.wrapped_angular.verify
python scripts/check_repository_navigation.py
```

[Project home](README.md) · [Source map](src/README.md) · [Agent instructions](AGENTS.md)
