# Reproduce the wrapped archive

For current cases use the [primary publication tools](../../scripts/README.md#publish-the-reviewed-reconstructions). These commands operate on the historical wrapped products.

```sh
python -m benchmarks.wrapped_angular.verify
python -m benchmarks.wrapped_angular.verify --case b-tm
```

The second command restores only the Millennium Eruption posterior if missing. Add `--offline` to either command to use local files and Git history only. Before redrawing maps or rebuilding the atlas, [restore the published files](../../README.md#restore-the-published-files) with `python scripts/release_artifacts.py`.

The replay verifies the saved run and input checksums, all-site training rows, both contour limits, the signed map grid, scale-specific terrain, conditional event types, geographic scoring, volume calculations and catalogue rows. `python -m benchmarks.wrapped_angular.catalogue` updates only the archived sections of the eruption catalogue, the wrapped three-scale atlas and `wrapped-volumes.csv` tables from the registry and published packets.

The catalogue generator also updates [survey extent](../../comparisons/survey-extent.md) and separates measured-bed validation from minimum exceedances. With unchanged deposit maps, use `python -m benchmarks.wrapped_angular.catalogue --tables-only` to keep the existing three-scale PDF. Independently check the spatial integration with `python -m benchmarks.wrapped_angular.survey_extent --verify --cross-check`.

For changes to the isopach figure, `python -m benchmarks.wrapped_angular.redraw` reads the saved grids one case at a time, updates the map and dependent receipts and rebuilds the atlas. Use `--case SLUG` for one case. [Map review](../../docs/maintenance/README.md#checking-a-map)

To refit from accepted data, run `tephra-isopachs fit b-tm --model wrapped-angular-covariance --output results/btm`. To recalculate the volume estimates on the signed field, run `tephra-isopachs volumes b-tm --fit results/btm`. The solver saves fit, integration and prediction diagnostics with each result. [Case catalogue](../../eruptions/README.md) · [Model](../../docs/methods/wrapped-angular-covariance.md)

The [local direction comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/local-direction/README.md#reproduction) reproduces the paired maps, held-out scores, local sector tests and the independent check of grid medians.

The known-volume check evaluates the frozen truth fields and simulates posteriors with the current continuation.

```sh
mkdir -p results
python -m benchmarks.wrapped_angular.known --output results/known-volume.csv
```

[Published known-volume outcomes](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/known-volume.csv) · [Scientific limitations](../../comparisons/README.md)

The original Campanian flank study crosses the 128- and 194-reading audits and compares two transport profiles on thirteen surveys. Run `python -m benchmarks.wrapped_angular.verify_flank` at the archived publication revision to replay the original principal packets and paired forecasts. [Campanian transport study](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/campanian-flank/README.md) · [Archived study revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/e02faca1cced7cb636293c36d3bf300eb4fa35e0)

The 195-reading edition uses the catalogue’s all-bearing transport profile and adds a field constraint from the central Adriatic. The preservation study compares this constraint, a weaker bound and omission on the same geographic folds. [Maps, validation and rebuild commands](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/campanian-northern-evidence/README.md)

The 200-reading Campanian edition replays the original shard counts, visible-bed calibration, group deletions, alternative archive transfers and identical geographic test events. [Field-bound sensitivity study and commands](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/campanian-northern-bounds/README.md)
