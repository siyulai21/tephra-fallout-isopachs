# Reproduce and publish wrapped results

```sh
python -m benchmarks.wrapped_angular.verify
python -m benchmarks.wrapped_angular.verify --case b-tm
```

The replay verifies the saved run and input checksums, source partition, signed map grid, figure titles and ages, scale-specific terrain, conditional event types, geographic partitions and scoring, volume calculations and catalogue rows. `python -m benchmarks.wrapped_angular.catalogue` updates the eruption catalogue and per-case and repository volume tables from the registry and published packets.

To refit from accepted data, run `tephra-isopachs fit b-tm --output results/btm`. To recalculate the volume estimates on the signed field, run `tephra-isopachs volumes b-tm --fit results/btm`. The solver saves fit, integration and prediction diagnostics with each result. [Case catalogue](../../eruptions/README.md) · [Model](../../docs/methods/wrapped-angular-covariance.md)

The known-volume check evaluates the frozen truth fields and simulates posteriors with the current continuation.

```sh
mkdir -p results
python -m benchmarks.wrapped_angular.known --output results/known-volume.csv
```

[Published known-volume outcomes](../../comparisons/wrapped-angular-covariance/known-volume.csv) · [Scientific limitations](../../comparisons/README.md)
