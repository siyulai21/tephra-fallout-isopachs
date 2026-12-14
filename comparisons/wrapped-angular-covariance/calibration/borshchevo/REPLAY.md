# Replaying the Borshchevo 5 check

[Findings](README.md) · [Plan](PLAN.md) · [Source amendment](SOURCE.md) · [Position proof](ENVELOPE.md)

The replay uses the archived conditional Gaussian mixture after screening and bounded-observation correction. It is independent of the live catalogue. It checks stored arrays and regenerates the reported calculations without refitting. Use a project environment with NumPy, SciPy, pandas, pyproj, matplotlib and pytest. The two fits used Python 3.12.14, NumPy 2.4.6, SciPy 1.18.1 and pyproj 3.8.0. Strict byte comparisons of numerical results can be sensitive to library or platform changes. The tables use centimetres for thickness and natural logs in all log-scale comparisons.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=comparisons/wrapped-angular-covariance/calibration/borshchevo
python -m pytest -q tests/test_calibration_borshchevo*.py
python -m benchmarks.wrapped_angular.calibration_borshchevo_report --output "$out" --verify
~~~

## Reconstructing the two historical fits

Use Bash in the repository root with the project environment already activated. The code checks the original train, test and exclusion identities. The first source tree has the historical report's engine digest. The second tree contains the documented inputs and the catalogue at the time the investigation started. Its engine digest must **differ** from the report. The [source amendment](SOURCE.md) preserves the initial prefit failure and the revised protocol. A separate manufactured control then exposed a list-to-array conversion error in the numerical floor check. We fixed that type conversion before either real fit and reran all 34 prefit controls in both trees. The plotting tests and release checks came later.

~~~bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=$PWD
work=$(mktemp -d)
prod=4fcad0315a1d591d52abdaba7d6ad77aa357c3fe
ref=61df518fd05b28c0ea04cea0beaa04af0586c3d4
folder=eruptions/campanian-ignimbrite/results/wrapped-angular-covariance
mkdir -p "$work/input"
git archive "$ref" -- data/inputs/campanian-ignimbrite-occurrence-review-fitting.csv \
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
    python -m pytest --import-mode=importlib -q \
      "$root"/tests/test_calibration_borshchevo_{analysis,fold,geometry,probability,source}.py
  )
done
for rev in "$prod" "$ref"; do
  (
    cd "$work/$rev"
    export PYTHONPATH="$PWD:$root"
    python -m benchmarks.wrapped_angular.calibration_borshchevo_archive \
      --root "$work/input" --preflight "$work/preflight" --work "$work/fits/$rev"
  )
done
(
  cd "$work/$ref"
  export PYTHONPATH="$PWD:$root"
  python -m benchmarks.wrapped_angular.calibration_borshchevo_report \
    --output "$work/replay" --bundle "$work/fits/$prod" "$work/fits/$ref"
  python -m benchmarks.wrapped_angular.calibration_borshchevo_report \
    --output "$work/replay" --verify
  python -m benchmarks.wrapped_angular.calibration_borshchevo_plot --output "$work/replay"
)
printf 'Replay files in %s\n' "$work/replay"
~~~

The plan, amendment, envelope and prior [source crosswalk](../campanian/crosswalk.csv) must be present in the checkout. Loading `src` before the historical tree or supplying a different helper version can invalidate the comparison. [Source verification](../../../../benchmarks/wrapped_angular/calibration_borshchevo_source.py) checks imported Python paths, all-source SHA-256, report engine and paired posterior identities. [Fold verification](../../../../benchmarks/wrapped_angular/calibration_borshchevo_fold.py) checks geometry and report diagnostics as well as forecast values. A changed identity or unexpected diagnostic stops the interpretation.

## What is in the release?

| Artifact | Content |
|---|---|
| [Production record](fit.json) and [archive record](archive-fit.json) | Signed inputs, train and test lists, diagnostics, forecast values, historical source identities, numerical arrays' digests and target geometry |
| [Original comparison](forecasts.csv) and [between engines](between_engines.csv) | All 55 rows in test order. The two error columns ending in `median_cm` are **differences of log medians**. The individual medians themselves are in cm. |
| [Conditional marginals](marginals.npz) | One identical copy of the two fits' arrays. Each component has its weight, noise and transport parameters, conditional means and variances at 33 locations, and constants sufficient for the continuous location bound. This file cannot predict at an unrelated site. |
| [Coordinates](locations.csv) | Original, 16 at 500 m and 16 at 1,000 m. Includes geographic, projected and axis-adjusted coordinates. |
| [Readings](cuts.csv), [ranges](intervals.csv), [quantiles](quantiles.csv) | The 33 evaluated positions plus a `continuous_disk` row for each comparison. The latter is an envelope. The rows are neither independent observations nor a probability distribution over positions. |
| [Numerical summaries](checks.csv) and [receipts](receipt.json) | Margins, numerical checks and hashes for all comparison tables, both fits, source scripts and protocol files. |

Use the [analysis](../../../../benchmarks/wrapped_angular/calibration_borshchevo_analysis.py) and [probability functions](../../../../benchmarks/wrapped_angular/calibration_borshchevo_probability.py) for the strict open and closed endpoints. `raw` lists the computed possibilities, `compatible` widens CDF limits by $10^{-9}$, and `status` declares a single outcome only when that widened set agrees. The lowest possible quantile uses the upper CDF and vice versa. `ratio_to_upper` at the 97.5th percentile divides 12 cm by the upper endpoint, or its upper bound for the disk. `sensitive_ratio_lower` uses the corresponding upper endpoint after adding $10^{-7}$ on the log scale.
