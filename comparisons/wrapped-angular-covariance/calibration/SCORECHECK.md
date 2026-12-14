# Independent reconstruction of the prospective score tables

The [original prospective design](DESIGN.md) and [receipt rules](RUNS.md) govern every fit. This supplemental audit was written while the fits were in progress, before opening any prospective accuracy scores. No thresholds, training inputs, predictive distributions, signs, subsets or scientific comparisons change. The aim is to find implementation errors and rounding discrepancies. It cannot detect every error shared by two readings of the design.

The checker refuses to open a score table until the [complete checkpoint gate](../../../benchmarks/wrapped_angular/calibration_checkpoint.py) verifies all 252 sealed records. Use the same frozen inputs and published packets as the primary scorer. Shared checks of file identity, training arrays, forecast dimensions, convergence traces and input regeneration precede this audit. This is an independent **score** calculation, with no new fits or fully independent validation of the underlying generator, random streams or integration grid.

## Calculations

* [Row formulas](../../../benchmarks/wrapped_angular/calibration_crosscheck_rows.py) transcribe the analytical pulse parameters, recover authalic radius and axis scale from a 32-node Gaussian surface integral and reproduce the first bearing draw from each registered stream. They use normalized gamma probability densities per equal area, the directional dot product divided by a Bessel normalizer and a complementary incomplete gamma expression for the unsurveyed tail.
* Sort the two populations of coherent volumes together. Linearly interpolate adjacent ranks for the central 95% interval, median and 99th percentile. Count strict exceedances with a right-sided search, using the untrimmed sample. Recompute signed and absolute log errors by log differences. Compute the log interval score as the sum of two quantile losses multiplied by 40.
* For each spatial rule sum thick area missed by the interval. Form contour overlap from one minus the ratio of symmetric difference to union. Integrate the median map in log space. Compare the mean and absolute difference between scrambles. Re-evaluate pass flags from the recorded diagnostic statistics.
* [Table reconstruction](../../../benchmarks/wrapped_angular/calibration_crosscheck.py) uses independent loops, dictionaries and accurate scalar summation. Check 252 fit rows, 384 paired rows, 42 group rows and 64 paired summaries, including empty convergence subsets. Verify matching survey identities between transport arms. No ordering of the original CSV rows is assumed.

Require unique identical keys, sets of columns and counts. For each reconstructed value $x$ require exact text, flags and integer counts, blank entries for empty means, and finite numerical values within $10^{-10}+10^{-9}|x|$ for continuous scores. This accommodates the twelve-significant-digit tables and different floating-point formulas. Preserve every mismatched value in the audit output and investigate before drawing conclusions. A discrepancy cannot trigger a new fit or selective exclusion. Any correction to the original study must be separately documented and released alongside the initial result.

## Replay

After the complete primary release is available, run from the repository root under the [documented environment](RUNS.md).

~~~sh
study=comparisons/wrapped-angular-covariance/calibration
python -m benchmarks.wrapped_angular.calibration_crosscheck \
  --release "$study/synthetic" --output "$study/synthetic/score-check" --verify
~~~

Omit `--verify` only when generating the initial audit. The receipt binds the four score tables, inputs, three raw archives, two independent scripts and audit outputs. Verification requires the archived files to be unchanged and repeats every decision. Last-bit differences between platforms can alter the recorded maximum discrepancy without changing any decision. The [tests](../../../tests/test_calibration_crosscheck.py) use manufactured arrays and score rows, including exact ties, empty groups, deliberate corruptions and incomplete rosters.
