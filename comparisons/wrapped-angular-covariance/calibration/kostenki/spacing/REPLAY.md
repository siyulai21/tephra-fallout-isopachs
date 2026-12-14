# Replaying the section-location sensitivity

[Design and proof](PLAN.md) · [Findings](README.md) · [Co-located comparison](../README.md) · [Original sources](../SOURCES.md)

Use the repository environment with Python 3.12.14, NumPy 2.4.6, SciPy 1.18.1 and pyproj 3.8.0 for the closest comparison. Run the Bash commands at the checkout root. The first replay needs the committed historical analyses and no original fitting directory, live survey, network or synthetic trials.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=comparisons/wrapped-angular-covariance/calibration/kostenki/spacing
python -m pytest -q tests/test_calibration_kostenki_spacing_{bounds,geometry,report,release,plot}.py
python -m benchmarks.wrapped_angular.calibration_kostenki_spacing_report --output "$out" --verify
~~~

The archive stores sufficient quantities to redo the bounds. A byte comparison and exact identity checks also cover software-sensitive roundoff. Their failure can precede any discrepancy large enough to violate the stated scientific tolerances. Keep a copy of any difference before investigating it.

Run `python -m benchmarks.wrapped_angular.calibration_kostenki_spacing_plot --output "$out"` to regenerate [the illustration](spacing.png). The [plot module](../../../../../benchmarks/wrapped_angular/calibration_kostenki_spacing_plot.py) checks the survival table hash first. It displays bracket endpoints after the numerical allowance and rounds the upper labels outward.

## What the replay checks

* The [fit record](fit.json) preserves the engine, input, fold, bed prediction, covariance, chart and code checks. Require the exact same 8,192 nominal components as in [the previous study](../receipt.json), in packet order. The `section_index` identifies the held-out report in this fold. The original wall target index inherited from [the earlier study](../../borshchevo/README.md) serves as an additional check on that same refit.
* [positions.npz](positions.npz) stores an 8,192 by 25 block each for `direct_mean`, `diagonal` and `center`. These are conditional log means, variances before independent noise, and cross-covariances with site zero. The rows align with [the original weights](../sections.npz) and columns with [sites.csv](sites.csv). The first column is the register point. The 24 additional columns cover eight directions on each of the three geodesic circles. `xy` stores unscaled Lambert chart positions in km. `mean_errors` and `variance_errors` give maxima against the production bed prediction after restoring independent variance.
* The same array file includes a shape index, covariance settings, and norms `beta_norm` and `basis_residual` of $B^\mathsf{T}\alpha$ and $b_0-B^\mathsf{T}\lambda$ respectively. The columns in `distance_alpha` and `distance_lambda` follow [disks.csv](disks.csv) in increasing radius. They are dot products of the correlation-change limits with absolute training weights. Multiply by $f\sigma^2$ to obtain the corresponding local terms. The other vectors `local_sum` and `local_norm` support the independent 1 km limit checks inherited from [the chart sensitivity](../../borshchevo/ENVELOPE.md).
* [grids.csv](grids.csv) retains every attempted uniform sum for the two separate Jensen bounds. The grid widths follow by telescoping from the endpoint values, including the changed variance and slopes. The [scalar controls](controls.csv) use adaptive quadrature with `math.erfc` on $[-10,10]$ in normal coordinates. They include the kink at zero when it is inside the integration domain. The omitted standard normal probability is smaller than $1.6\times10^{-23}$. Packet indices start at zero.
* [survival.csv](survival.csv) records the chosen numerical resolution and the widened outer limits on exceedance. [decisions.csv](decisions.csv) summarizes them across the four **tested** radii. [probes.csv](probes.csv) checks the probability at one bed at each sampled location against the corresponding disk envelope. [receipt.json](receipt.json) records input and output identities, counts and residual diagnostics.

The [fit module](../../../../../benchmarks/wrapped_angular/calibration_kostenki_spacing_archive.py) verifies the prior evidence before retrieving covariance factors. The [geometry module](../../../../../benchmarks/wrapped_angular/calibration_kostenki_spacing_geometry.py) builds the direct joint conditional blocks and uniform change limits. The [bound calculation](../../../../../benchmarks/wrapped_angular/calibration_kostenki_spacing_bounds.py) and [report](../../../../../benchmarks/wrapped_angular/calibration_kostenki_spacing_report.py) evaluate and check the tables. Independent [receipt tests](../../../../../tests/test_calibration_kostenki_spacing_release.py) reconstruct the changes from shape indices and disk constants, check conditional variances, compute point probabilities with erfc and reproduce the decision rules.

## Optional repeat of the historical fit

The retained nominal table alone does not include all training covariance terms needed for location changes. To reconstruct the new arrays from the original data, follow [the earlier replay](../REPLAY.md) through the two preflight calls, including its exports and both pinned source trees. In the same shell run the following commands in place of the nominal fit.

~~~bash
out="$root/comparisons/wrapped-angular-covariance/calibration/kostenki/spacing"
(
  cd "$work/$prod"
  export PYTHONPATH="$PWD:$root"
  python -m pytest --import-mode=importlib -q \
    "$root"/tests/test_calibration_kostenki_spacing_{bounds,geometry,report}.py
  python -m benchmarks.wrapped_angular.calibration_kostenki_spacing_archive \
    --root "$work/input" --preflight "$work/preflight" --output "$work/location-fit"
  python -m benchmarks.wrapped_angular.calibration_kostenki_spacing_report \
    --bundle "$work/location-fit" --output "$work/location-comparison"
  python -m benchmarks.wrapped_angular.calibration_kostenki_spacing_report \
    --output "$work/location-comparison" --verify
)
for name in controls decisions disks grids probes sites survival; do
  cmp "$out/$name.csv" "$work/location-comparison/$name.csv"
done
~~~

Use a new output path for every attempt. The geometric comparison uses the production revision `4fcad0315a1d591d52abdaba7d6ad77aa357c3fe` and archived data revision `61df518fd05b28c0ea04cea0beaa04af0586c3d4`. Both historical preflights precede the single fit. Changing training coordinates, the vent, the selected fold or its treatment of bounds creates a different experiment.
