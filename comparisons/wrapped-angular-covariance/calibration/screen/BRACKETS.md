# Independent checks on first-stage probabilities

**The large losses in the repeated-reading cases persist under a separate integral bound.** With 32 upper readings at fork row 92, between 60.99% and 61.23% of the joint probability is lost at the first screen. The ranking used to make that selection reported less than 0.001% loss. These readings are a stress test at a single coordinate, with only the independent reading error refreshed. They do not represent 32 independent stations.

The [registered checks](CHECKS.md) compare the earlier [quadrature estimates](results.csv) with two distinct bounds. Both bounds contain all 48 conditional cluster estimates. The finite box applies to general Gaussian covariance. For repeated limits with the same conditional mean and correlation, a one-dimensional monotone integral gives a much tighter bracket.

## What the bounds alone resolve

Each row counts 48 cases across four synthetic deposits, two choices of coordinate and one, two, four, eight, sixteen or thirty-two readings. Classify loss only if the whole bracket lies strictly on one side of a threshold.

| Method | Threshold | Above | Below | Unresolved |
|---|---:|---:|---:|---:|
| Finite box | 10 ppm | 5 | 0 | 43 |
| Monotone integral | 10 ppm | 25 | 1 | 22 |
| Finite box | 20 ppm | 5 | 10 | 33 |
| Monotone integral | 20 ppm | 14 | 34 | 0 |

At fork row 88 with 32 readings, the monotone integral gives [0.15997, 0.16132] and the finite box gives [0.000246, 0.998695], rounded outward. Both establish excessive loss. Only the first is informative about its magnitude. Bounds that control all 48 classifications at 20 ppm still leave 22 open at the nominal 10 ppm. In particular a point estimate a few parts per billion from a threshold need not settle which side is correct.

Given the shared normal variate, the probability of every repeated reading falling below its limit decreases with that variate. Left and right sums over its probability scale bound the integral. For computational efficiency, as many as 205,457 of the 225,792 components receive trivial bounds [0,1] in a survey. Their combined point weight is below $10^{-12}$ by construction. All their possible event mass remains in the bound. The [table](loss-brackets.csv) gives both sets of bounds and the original estimates.

## How closely do the low-dimensional likelihoods agree?

The [component audit](component-checks.csv) covers Askja, Hudson, Huilo and Satsuma under all three continuations. There are 2,709,504 checks including components of negligible likelihood. The log probability of the observed constraints, averaged over each survey's normalized point weights before taking the logarithm, agrees with the [archived brackets](../../enco-censored/bounded-surveys.csv) in every case. Point log weights agree between implementations to within $1.08\times10^{-8}$ after accounting for a common Gaussian normalization.

The individual upper bounds show small numerical exceedances in **all twelve** survey and mode comparisons. The largest is $1.0040822\times10^{-8}$ on Hudson under tapered advection at zero-based component 17,099, group 19 and shape 341. Its single-event log probability is −79650.692214067734, compared with an upper bound of −79650.692214077775. The smallest gap above a lower bound is $2.4719\times10^{-8}$ on Askja under local-direction at component 109,795. No discrepancy exceeds the registered $10^{-7}$ tolerance. The two implementations condition on the same point readings but assemble and factor the covariance separately. The mathematical bounds require exact arithmetic. Use these binary64 results as checks of agreement to a tolerance.

The [high-precision Hudson calculation](../../enco-censored/hudson-roundoff.md) places the reference log probability between these values. Most of the difference arises in the two calculations of conditional covariance.

The low-dimensional audit was repeated, with the same values to all 14 initially recorded significant digits. The second calculation retains 17 significant digits and records which component was closest to each bound in each comparison.

## Reproduce

The [driver](../../../../benchmarks/wrapped_angular/calibration_brackets.py) uses a separate [finite-box solver](../../../../benchmarks/wrapped_angular/enco_censored.py) and the original [Gaussian event calculations](../../../../benchmarks/wrapped_angular/calibration_events.py). The quick check verifies [hashes and counts](brackets.json) and replays the comparisons from their tables. For fresh component and cluster calculations, use the source and survey folders in the [first study's reproduction commands](README.md#reproduce).

~~~sh
python -m benchmarks.wrapped_angular.calibration_brackets --verify --output "$pub"
(
  cd "$model" || exit 1
  export PYTHONPATH="$model:$root"
  python -m benchmarks.wrapped_angular.calibration_snapshots candidate
  python -m benchmarks.wrapped_angular.calibration_brackets \
    --root "$ref" --output "$root/results/calibration/bracket-replay"
)
~~~
