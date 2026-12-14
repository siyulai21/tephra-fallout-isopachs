# Replaying the Campanian fraction sensitivity

[Protocol](PLAN.md) · [Continuous argument](BOUNDS.md) · [Missing terms](DECISIONS.md) · [Historical source identities](../borshchevo/SOURCE.md)

Use the recorded Linux environment with binary64 arrays and the wider long double precision needed for the proposal CDF check. Keep comparisons under the 61df518f historical inputs separate from the 4fcad031 production engine identified by the report digest. Rebuilding the shift laws requires the production source. The saved aggregate audit is independent of the availability of a study scratch directory.

## Recheck the released calculations

From the repository root in the project virtual environment, run

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=comparisons/wrapped-angular-covariance/calibration/component-fraction
python -m pytest -q tests/test_calibration_component_*.py
python -m benchmarks.wrapped_angular.calibration_component_report --output "$study" --verify
python -m benchmarks.wrapped_angular.calibration_component_plot --input "$study" --output /tmp/component-decisions.png
~~~

Use an unused figure path. These checks cover identities, group order, packet counts, blocked moments, both inversions, numerical comparisons and tables. The [release tests](../../../../tests/test_calibration_component_release.py) separately solve the charged quadratic inequalities with Decimal arithmetic, reconstruct the secants and verify the population counts. They read the compact arrays, which exclude the original sequences of Gaussian completions. Reconstructing every sampled value requires the fixed streams, software and inputs below.

## Rebuild from the historical inputs

Follow the [earlier preflight](../kostenki/REPLAY.md#regenerate-the-single-historical-fit) through the end of the two-engine verification loop. The input archive there includes the locality decisions. In that same shell, before any K14 production fit, use

~~~bash
(
  cd "$work/$prod"
  export PYTHONPATH="$PWD:$root"
  python -m pytest --import-mode=importlib -q \
    "$root"/tests/test_calibration_component_{archive,precision,gaussian,sampling,interpolation,decisions}.py
  python -m benchmarks.wrapped_angular.calibration_component_archive \
    --root "$work/input" --preflight "$work/preflight" --output "$work/component-fit"
  python -m benchmarks.wrapped_angular.calibration_component_report \
    --bundle "$work/component-fit" --output "$work/component-report"
  python -m benchmarks.wrapped_angular.calibration_component_report \
    --output "$work/component-report" --verify
)
~~~

Use a new output folder and a single writer. After interruption, preserve the entire scratch folder. Reissue the archive command with `--resume` only if the initial identity is in place, there is no failure record and the main receipt has not yet been written. A completed node needs a matching packet and identity receipt. Reconstruct interrupted nodes using their original streams and compare any orphaned packets before accepting them. Never omit a failed node or replace the original recorded evidence.

## Checkpoint contents

The [driver](../../../../benchmarks/wrapped_angular/calibration_component_archive.py) constructs four Gaussian families. Each consists of 256 covariance groups with 882 shape labels per group. The main calculation reuses **only** its Gaussian proposal across 65 fixed shifts. Each of three independent controls uses a separate Gaussian family at that one shift. A family stores the same ordered labels in every calculation, even when no draw selects a label. The primary and direct settings both account for their own envelope constants. The [input checks](../../../../benchmarks/wrapped_angular/calibration_component_inputs.py) keep all test observations outside the conditioning set.

The [sampler](../../../../benchmarks/wrapped_angular/calibration_component_sampling.py) records the ordered SHA-256 digest of each draw array after conversion to C-contiguous little-endian binary numbers. The selected label digest uses signed 32-bit integers. The log-ratio and ordered forecast digests use binary64. The first axis indexes the two replicates, then the equal-probability bins, then for forecasts the target order in the fit record. The [Gaussian calculations](../../../../benchmarks/wrapped_angular/calibration_component_gaussian.py) restore the original conditional covariance and shift after generating each proposal. The [independent checks](../../../../benchmarks/wrapped_angular/calibration_component_models.py) include a full training solve and completed test mean for every group.

For the saved blocks, the first axis of `main` and `direct` indexes the shifts, in increasing order within each route. The second axis stores denominator, numerator, constant, cross product and square. The third indexes consecutive blocks of 4,096 pairs. The fourth indexes the evidence ratio and then the 21 single-bed comparisons. For a trial ratio $t$ the within-pair sum of squares is `constant - 2*t*cross + t*t*square`. Rows of `count` are the 65 main shifts then three direct shifts. Columns are flattened covariance and shape labels in that order. Summing the blocks is sufficient for the [two numerical inversions](../../../../benchmarks/wrapped_angular/calibration_component_precision.py).
