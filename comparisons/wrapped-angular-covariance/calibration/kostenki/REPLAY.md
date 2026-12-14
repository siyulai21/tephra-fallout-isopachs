# Replaying the Kostenki comparison

[Design](PLAN.md) · [Bound derivation](AVERAGES.md) · [Source limitations](SOURCES.md) · [Earlier fold comparison](../borshchevo/REPLAY.md)

The small replay needs the project environment, the committed historical comparison tables and the three analysis modules. It uses **only this historical survey**. No synthetic experiment, live eruption record, network access or new fit is required. Run Bash commands at the repository root in the project environment. The original run used Python 3.12.14, NumPy 2.4.6, SciPy 1.18.1 and pyproj 3.8.0.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=comparisons/wrapped-angular-covariance/calibration/kostenki
python -m pytest -q tests/test_calibration_kostenki_{archive,bounds,report,release,plot}.py
python -m benchmarks.wrapped_angular.calibration_kostenki_report --output "$out" --verify
~~~

The replay verifies identities and checks the ordered single-site components, independent covariance solution, one-bed CDF, quadrature bounds, tail classifications and reported counts. Its exact digests, diagnostic dictionary and byte comparisons are deliberately more sensitive to software changes than the mathematical guard thresholds. If an environment fails exact reproduction, preserve those differences before exploring library or arithmetic effects.

## Evidence files

| File | Purpose |
|---|---|
| [Fit record](fit.json) | Inputs, fold identities, posterior digests, forecast reconciliation and maximum discrepancies. Includes the original wall target index from the common fold checks. The new `section_index` selects row 121. |
| [Site components](sections.npz) | One row per ordered posterior entry. The `group` and `shape` indices identify repeated components without merging their completed observations. `mean` and `bed_variance` give the one-bed log law. Subtract `independent`, a variance, to recover the shared variance. `direct_mean` and `direct_common` are the joint-solve check. `weights`, `noise` and `fraction` are the mixture weights, bed log deviations and local spatial variance fractions. |
| [Probability comparisons](survival.csv) | Strict one-bed and conditional independent-limit probabilities, Markov and Jensen comparisons and widened class limits for each tested threshold. |
| [Uniform sums](grids.csv) | Unwidened left and right brackets for the infimum and supremum over the conditional dependence class. |
| [Adaptive checks](controls.csv) | Scalar normal-density quadrature for each selected zero-based packet index with separate upper and lower extrema. |
| [Population counts](populations.csv) | Distal Campanian report classes with and without the inherited section mean. |
| [Receipt](receipt.json) | Input and implementation identities, output digests, row counts and quadrature checks. |

The [archive module](../../../../benchmarks/wrapped_angular/calibration_kostenki_archive.py) takes the conditional bed law at the nominal site. Separately it evaluates all basis rows and local correlations jointly, rebuilds the unconditioned training and test covariance and solves $K\lambda=h$ directly for each occupied covariance group. It multiplies $\lambda$ by the completed training residuals for each corresponding entry. This avoids the production route through separately cached Cholesky factors and training coefficients. Both calculations use the same model functions and training data.

To regenerate the [chart](averages.png), use the [plot script](../../../../benchmarks/wrapped_angular/calibration_kostenki_plot.py). It reads a verified survival.csv file and places averages.png in that same directory.

~~~bash
python -m benchmarks.wrapped_angular.calibration_kostenki_plot --output "$out"
~~~

The [bounds module](../../../../benchmarks/wrapped_angular/calibration_kostenki_bounds.py) evaluates the left and right sums in normal probability coordinates. An independent integration uses `math.erfc` and adaptive quadrature on the standard normal variate between −10 and 10. The skipped probability is less than $1.6\times10^{-23}$. The [report module](../../../../benchmarks/wrapped_angular/calibration_kostenki_report.py) applies the fixed guards and reads only the existing Campanian crosswalk for the population check.

## Regenerate the single historical fit

Use a clone containing the two historical source trees. The production revision is the one with the engine digest recorded by the original report. The later reference revision identifies the input and forecast archive. Recreate both [earlier preflight records](../borshchevo/SOURCE.md) before running the one production fit. The source snapshot must come first on the import path.

~~~bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=$PWD
work=$(mktemp -d)
prod=4fcad0315a1d591d52abdaba7d6ad77aa357c3fe
ref=61df518fd05b28c0ea04cea0beaa04af0586c3d4
folder=eruptions/campanian-ignimbrite/results/wrapped-angular-covariance
mkdir "$work/input"
git archive "$ref" -- data/inputs/campanian-ignimbrite-occurrence-review-fitting.csv \
  data/audits/Campanian-Ignimbrite/occurrence-review/localities.csv \
  "$folder/report.json" "$folder/partitions.json" "$folder/heldout.csv.gz" \
  | tar -xf - -C "$work/input"
for rev in "$prod" "$ref"; do
  mkdir "$work/$rev"
  git archive "$rev" -- 'src/*.py' src/empirical_isopach/assets/wrapped-source-areas.json \
    'src/empirical_isopach/assets/relief/*.json' | tar -xf - -C "$work/$rev"
  (
    cd "$work/$rev"
    export PYTHONPATH="$PWD:$root"
    python -m benchmarks.wrapped_angular.calibration_borshchevo_archive \
      --root "$work/input" --preflight "$work/preflight"
  )
done
(
  cd "$work/$prod"
  export PYTHONPATH="$PWD:$root"
  python -m pytest --import-mode=importlib -q \
    "$root"/tests/test_calibration_kostenki_{archive,bounds,report}.py
  python -m benchmarks.wrapped_angular.calibration_kostenki_archive \
    --root "$work/input" --preflight "$work/preflight" --output "$work/fit"
  python -m benchmarks.wrapped_angular.calibration_kostenki_report \
    --bundle "$work/fit" --output "$work/comparison"
  python -m benchmarks.wrapped_angular.calibration_kostenki_report \
    --output "$work/comparison" --verify
)
~~~

Compare the numerical tables in the new directory with the archived tables. An internal replay of a freshly generated directory confirms self-consistency. Only comparison against the original evidence tests agreement across runs.

## Initial control failure

A manufactured test of two opposed residuals integrated a probability close to one as 1.0000000000000002 and failed an exact comparison against the mathematical ceiling of one. The independent test now uses its $10^{-12}$ integration tolerance on both sides. The probability code, registered $10^{-9}$ numerical allowance and classification thresholds stayed unchanged. All 34 prefit controls passed in the production snapshot before fitting.
