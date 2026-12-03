# Reproduce the current evidence

Run from the repository root with `.[test]` installed.

```sh
python -m pytest -q
python scripts/check_repository_navigation.py
python -m benchmarks.minimum_fit_inputs
python -m benchmarks.principal_input_figures --verify
python -m benchmarks.wrapped_angular.verify
```

The source replay checks cover the reported inputs, bounds, observation atlases and field decisions. The wrapped replay checks portable fits, maps, partitions, recorded forecasts and volume estimates. [Wrapped checks and rebuild commands](wrapped_angular/README.md) · [Publication workflow](../docs/maintenance/README.md)

Source-specific checks include `benchmarks.verify_btm_two_phase`, `benchmarks.european_airfall --verify`, `benchmarks.pinatubo`, `benchmarks.ilopango`, `benchmarks.ilopango_total_airfall`, `benchmarks.sakurajima_historical --verify`, `benchmarks.sakurajima_satsuma` and `benchmarks.ytt`. Run these as Python modules. Some accompanying scripts build or replot audit artifacts. Check their arguments before running them on existing outputs. [Source audits](../data/audits/README.md)
