# How to verify the prospective results

[Original experiment](../DESIGN.md) · [Truth fields](README.md) · [Fit and replay commands](../RUNS.md) · [Score audit](../SCORECHECK.md) · [Conditional simulation precision](../monte-carlo/PROSPECTIVE.md)

## What was fixed before seeing results

The [design](https://github.com/siyulai21/tephra-fallout-isopachs/tree/35e929d49fb807c4da333e32a4b7a7a0c4a82731/comparisons/wrapped-angular-covariance/calibration) specified four fields, three layouts and seven incomplete survey or reporting schemes. The [input archive](inputs.npz) contains the 84 surveys and two spatial grids. The [engine](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8d94fc059fb97d7c1b5330801848731edc29dcab/src) includes all three fitted alternatives. The historical survey and historical synthetic studies had already informed model development. Their results and the analytic synthetic inputs were visible. No fitted prospective accuracy score entered model selection, the design or the omission rules.

While the fits were in progress, completion counts and numerical warning counts were available. We specified a [separate score reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/blob/789dd57e4c419e0f87f79897ed765db7dbd465b4/comparisons/wrapped-angular-covariance/calibration/SCORECHECK.md), [simulation error analysis](https://github.com/siyulai21/tephra-fallout-isopachs/blob/006eb485ab45d7bd2cbd49d586633a11f1c4a959/comparisons/wrapped-angular-covariance/calibration/monte-carlo/PROSPECTIVE.md) and descriptive figures before viewing prospective score outcomes. The figure relating overlap to point error supplements the original spatial question. Its display decisions do not define an additional test.

## What each record represents

* [Survey estimates](trials.csv) contain one row per shape, layout, reporting rule and requested transport. The full design is $4\times3\times7\times3$. `mode` denotes the request, `effective_mode` the continuation actually used. A local-direction request can fall back to crosswind-polar under the training geometry. All three estimates of any one survey must share its input digest.
* [Paired differences](pairs.csv) retain the first condition minus the named comparator within a shape and layout. Six survey contrasts per model and two model contrasts per survey give 384 differences.
* [Averages](summary.csv) and [average differences](contrasts.csv) give the equally weighted means over all twelve shape and layout combinations, then the subset passing the numerical checks. A restricted paired mean requires both checks. Read `blocks` before comparing any two rows. Each nonempty average describes a specific finite collection of stress tests.
* Each model ZIP contains `engine.json` and the paired JSON and NumPy records of all 84 surveys. The JSON stores identities, survey counts, effective continuation, numerical refinement diagnostics, map integrals, the estimated contribution outside the survey radius and tail counts. The arrays store both final coherent volume populations and the pointwise log-thickness predictions on the two diagnostic grids. Treat these ZIP files as fitted numerical evidence. Reconstructing each likelihood and integration requires fresh fits.

## Replay location

Use the reference software in the candidate tree, with the release directory as a separate input. These commands start at the repository root after activating the tested environment.

~~~bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=$PWD
model=$(mktemp -d)
git archive 8d94fc059fb97d7c1b5330801848731edc29dcab -- 'src/*.py' | tar -xf - -C "$model"
study="$root/comparisons/wrapped-angular-covariance/calibration"
release="$study/synthetic"
precision="$study/monte-carlo/prospective"
(
  cd "$model"
  export PYTHONPATH="$PWD:$root"
  python -m benchmarks.wrapped_angular.calibration_snapshots candidate
  python -m benchmarks.wrapped_angular.calibration_checkpoint --release "$release" --complete
  python -m benchmarks.wrapped_angular.calibration_summary --release "$release" --verify
  python -m benchmarks.wrapped_angular.calibration_crosscheck \
    --release "$release" --output "$release/score-check" --verify
  python -m benchmarks.wrapped_angular.calibration_prospective_precision \
    --release "$release" --output "$precision" --verify
)
~~~

The [independent audit](score-check/receipt.json) binds each ZIP and the input and score tables by digest. Its [numerical discrepancies](score-check/scores.csv) summarize rounding across columns. Every difference above tolerance belongs in [the exception table](score-check/differences.csv), including any unfavorable to the comparison. The audit recomputes the scores from the same fitted forecasts. A mistake in the common receipt checks, estimator, generators, survey construction or proposal assumptions could affect both readings.

Regenerate the figures to a fresh directory after the archive passes. With the same environment, paths and variables, run

~~~bash
(
  cd "$model"
  export PYTHONPATH="$PWD:$root"
  python -m benchmarks.wrapped_angular.calibration_trial_plot \
    --release "$release" --output "$model/figures"
  python -m benchmarks.wrapped_angular.calibration_trial_overlap \
    --release "$release" --output "$model/figures"
)
~~~

The [paired and interval displays](../../../../benchmarks/wrapped_angular/calibration_trial_plot.py) and [area agreement display](../../../../benchmarks/wrapped_angular/calibration_trial_overlap.py) both require successful score and independent comparison gates. Slight typography differences between systems are expected.
