# Reproduce the volume-tail audit

[Results](README.md) · [Derivations](methods.md) · [Installation](../../../docs/QUICKSTART.md)

Run the benchmark modules from the repository root. They write into the specified output directory. The study used Python 3.12.14, NumPy 2.4.6, SciPy 1.18.1, pandas 3.1.1, pyproj 3.8.0 and one BLAS thread. The data revision predates the experimental kernels. Use the current study code with data from that revision. The two candidate implementations first appeared in [8d94fc05](https://github.com/siyulai21/tephra-fallout-isopachs/commit/8d94fc05).

## Restore the frozen evidence

Use a clone containing the [fixed catalogue revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4). Only the registry, accepted inputs, fit reports, posterior coefficients and whole-Earth integration receipts are needed for the historical checks. The commands below leave the current checkout intact.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
base=61df518fd05b28c0ea04cea0beaa04af0586c3d4
work=results/enco-reproduction
old="$work/frozen"
out="$work/diagnostics"
mkdir -p "$old" "$out"
git archive "$base" data/datasets.json data/inputs \
  'eruptions/*/results/wrapped-angular-covariance/report.json' \
  'eruptions/*/results/wrapped-angular-covariance/earth-integrals.json' \
  'eruptions/*/results/wrapped-angular-covariance/posterior.npz' | tar -x -C "$old"
python -m pytest -q tests/test_enco_tail.py tests/test_enco_transport.py tests/test_enco_study.py
```

## Recalculate the diagnostics

The [catalogue bound calculation](../../../benchmarks/wrapped_angular/enco_tail.py) checks each accepted input, posterior and integrated volume hash against its archived report. The [screen calculation](../../../benchmarks/wrapped_angular/enco_screen.py) independently conditions all 225,792 components for each of the three Enco fits and exchanges their weights on both grids. Adding `--wedge-only` runs the point-survey bounds, whole-disk ceilings and normalized likelihood identity without integrating the full mixtures on both grids. The [draw calculation](../../../benchmarks/wrapped_angular/enco_draws.py) replays the published draws and makes independent stratified estimates. Use `--run legacy` or `--run stratified` to run just one part.

```sh
python -m benchmarks.wrapped_angular.enco_tail --root "$old" --output "$out"
python -m benchmarks.wrapped_angular.enco_screen --root "$old" --output "$out"
python -m benchmarks.wrapped_angular.enco_draws --root "$old" --output "$out"
python -m benchmarks.wrapped_angular.enco_plot --root "$old" --output "$out"
python -m benchmarks.wrapped_angular.enco_transport --root "$old" --output "$out"
```

The [transport probe](../../../benchmarks/wrapped_angular/enco_transport.py) fits both alternatives on the seven stress cases and integrates their conditional moments. It uses the original row IDs, including the minimum fitted as a point. It does not refit holdout folds or change a case packet. To use previously fitted packets instead, add `--packets PATH` where each subdirectory is named `MODE/SLUG`. The [plot command](../../../benchmarks/wrapped_angular/enco_plot.py) can redraw from an existing `survival.csv` with `--redraw`.

## Independent Monte Carlo checks on candidate posteriors

To reconstruct both candidate packets, pass the frozen fitting CSV directly. Use a fresh output directory. The map and publication workflow adds computation beyond the targeted moment checks.

```sh
for mode in normalized-transport tapered-advection
do
  packet="$work/candidates/$mode/mocho-enco"
  tephra-isopachs fit "$old/data/inputs/mocho-enco-field-sections-fitting.csv" \
    --transport "$mode" --output "$packet"
  python -m benchmarks.wrapped_angular.enco_draws --root "$old" \
    --packet "$packet" --run stratified --output "$out/$mode"
done
```

Each stratified numerical receipt includes the original packet hashes, sample count, map integrals and whole-field quantiles. The original sampler relies on eigenvectors. Reordering or changing the signs of eigenvectors can alter individual draws across numerical libraries. Compare the recorded `matches_archived_draws` flag before attributing differences to the same draw. The independent sampler uses a triangular Cholesky factor. Compare quantiles and numerical ranges before interpreting last-digit differences. Figures can differ across font or plotting library versions. The 95% Monte Carlo ranges apply separately to each posterior.
