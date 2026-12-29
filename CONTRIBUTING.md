# Working on this repository

## Suggest an observation, correction or research question

[Open an issue](https://github.com/siyulai21/tephra-fallout-isopachs/issues/new) in plain language. Name the eruption and the map, site or claim you want to discuss. Say what you observed, which interpretation you question or what evidence could resolve it. A competing explanation is welcome even without a replacement measurement.

If you have a reading, include the original units, bed or phase, any sign of erosion, and a public source with a page, figure or station number when available. A citation is enough for restricted material. Leave private links, protected scans and sensitive locations out of public reports. No code or model run is needed.

## Change a dataset or method

Preserve source records, units, row identities, checksums and site-level decisions. Keep the original source qualifier in the audit, carry lower-only thicknesses through to the final one-sided SPS score, and retain upper limits and ranges as likelihood events. [Observation and plotting contract](docs/methods/reported-minimum-fitting.md) · [Source review and intake](docs/NEW_ERUPTION.md)

Use the same accepted input for the fit, maps and volume estimates. Geographic deletions recompute their source partition, continuation and model from training evidence. Record the input and source geometry hashes, fold membership, whole-field uncertainty and numerical warnings. Inspect proximal, intermediate and full-deposit isopachs and how they track the field evidence. [Validation](docs/VALIDATION.md) · [Publication checklist](docs/maintenance/README.md#cleanup-with-every-change)

```sh
python -m pytest -q
python scripts/check_repository_navigation.py
```

[Historical verification](docs/methods/model-retirement.md#reproduce-or-retrieve-an-older-result) · [Project home](README.md) · [Source map](src/README.md) · [Agent instructions](AGENTS.md)
