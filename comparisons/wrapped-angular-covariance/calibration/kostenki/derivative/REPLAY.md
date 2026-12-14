# Replaying the derivative check

[Scope and proof](PLAN.md) · [Findings](README.md) · [Input archive](../spacing/REPLAY.md)

The data are the [nominal section components](../sections.npz) and [position and covariance arrays](../spacing/positions.npz). No model refit is involved. The derivative comparisons call the basis of the original production revision directly. Use a local clone containing this revision and the project Python environment. Start at the checkout root.

~~~bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=$PWD
out="$root/comparisons/wrapped-angular-covariance/calibration/kostenki/derivative"
work=$(mktemp -d)
prod=4fcad0315a1d591d52abdaba7d6ad77aa357c3fe
git archive "$prod" -- src | tar -x -C "$work"
(
  cd "$work"
  export PYTHONPATH="$work:$root"
  python -m pytest --import-mode=importlib -q \
    "$root"/tests/test_calibration_kostenki_derivative{,_release}.py
  python -m benchmarks.wrapped_angular.calibration_kostenki_derivative_report \
    --output "$out" --verify
)
~~~

For a separate copy, use `--output "$work/new" --produce` instead of the final arguments. Use a fresh destination. The reader checks the [prior receipt](../spacing/receipt.json) and all listed inputs, including the code digests in the earlier analysis. The [new receipt](receipt.json) adds the production source identity, amendment and implementation digests and counts.

The [derivative calculation](../../../../../benchmarks/wrapped_angular/calibration_kostenki_derivative.py) checks the rational constants and [spectra](spectra.csv). It records each [finite-difference comparison](derivatives.csv) in reciprocal kilometres. The cosine uses the two analytic derivative vectors. The limit applies to the larger singular value per kilometre. Multiplication by 1.10 km gives the change in the basis vector, `step` in [limits.csv](limits.csv). The table also summarizes the change in mean, increment variance and slope bounds for each of the original 8,192 ordered components. A positive minimum improvement is the smallest old limit minus new limit at a common component.

The [report](../../../../../benchmarks/wrapped_angular/calibration_kostenki_derivative_report.py) reuses the published spacing sums. It compares the updated [disk envelope](survival.csv) against the old one, checks [quadrature](controls.csv) on the original four component indices for both extrema, and verifies [single-bed probabilities](probes.csv) at all eight 1 km sites. [Independent receipt tests](../../../../../tests/test_calibration_kostenki_derivative_release.py) check the released evidence.

The byte comparisons in `--verify` require the original numerical rounding. Preserve discrepancies where they arise. The analytical bounds and the recorded numerical allowances cover different questions from exact byte agreement.
