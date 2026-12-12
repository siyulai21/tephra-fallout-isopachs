# Reproduce and publish wrapped results

For the optional local gradient, see the [paired review and reproduction commands](../../comparisons/wrapped-angular-covariance/source-gradient/README.md#reproduction). Its trial packets belong in a separate scratch directory. The existing catalogue checks continue to use the released fit.

```sh
python -m benchmarks.wrapped_angular.verify
python -m benchmarks.wrapped_angular.verify --case b-tm
```

The replay verifies the saved run and input checksums, all-site training rows, both contour limits, the signed map grid, scale-specific terrain, conditional event types, geographic scoring, volume calculations and catalogue rows. `python -m benchmarks.wrapped_angular.catalogue` updates the eruption catalogue, three-scale atlas and case and repository volume tables from the registry and published packets.

For changes to the isopach figure, `python -m benchmarks.wrapped_angular.redraw` reads the saved grids one case at a time, updates the map and dependent receipts and rebuilds the atlas. Use `--case SLUG` for one case. [Map review](../../docs/maintenance/README.md#checking-a-map)

To refit from accepted data, run `tephra-isopachs fit b-tm --output results/btm`. To recalculate the volume estimates on the signed field, run `tephra-isopachs volumes b-tm --fit results/btm`. The solver saves fit, integration and prediction diagnostics with each result. [Case catalogue](../../eruptions/README.md) · [Model](../../docs/methods/wrapped-angular-covariance.md)

The known-volume check evaluates the frozen truth fields and simulates posteriors with the current continuation.

```sh
mkdir -p results
python -m benchmarks.wrapped_angular.known --output results/known-volume.csv
```

[Published known-volume outcomes](../../comparisons/wrapped-angular-covariance/known-volume.csv) · [Scientific limitations](../../comparisons/README.md)

The original Campanian flank study crosses the 128- and 194-reading audits and compares two transport profiles on thirteen surveys. Run `python -m benchmarks.wrapped_angular.verify_flank` at the archived publication revision to replay the original principal packets and paired forecasts. [Campanian transport study](../../comparisons/wrapped-angular-covariance/campanian-flank/README.md) · [Archived study revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/e02faca1cced7cb636293c36d3bf300eb4fa35e0)

The 195-reading edition uses the catalogue’s all-bearing transport profile and adds a field constraint from the central Adriatic. The preservation study compares this constraint, a weaker bound and omission on the same geographic folds. [Maps, validation and rebuild commands](../../comparisons/wrapped-angular-covariance/campanian-northern-evidence/README.md)

The 200-reading Campanian edition replays the original shard counts, visible-bed calibration, group deletions, alternative archive transfers and identical geographic test events. [Field-bound sensitivity study and commands](../../comparisons/wrapped-angular-covariance/campanian-northern-bounds/README.md)
