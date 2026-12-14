# Can one constrain Enco’s upper volume tail without imposing the answer?

Reviewed 2026-12-14 UTC at `db64a75ec3eac5a706913861ef6889e15c670acd`.

## Evidence

[Direction of a prior shift](../../../comparisons/wrapped-angular-covariance/volume-prior/ORDER.md) · [One-stream replay](../../../comparisons/wrapped-angular-covariance/volume-prior/replication/RECOVERY.md) · [Independent-volume pilot](../../../comparisons/wrapped-angular-covariance/volume-prior/README.md) · [Reproduction](../../../comparisons/wrapped-angular-covariance/volume-prior/REPLAY.md) · [Case and warning](../../../eruptions/mocho-enco/README.md) · [Continuous probabilities](../../../comparisons/wrapped-angular-covariance/continuous-volume/README.md) · [Marginal tail bounds](../../../comparisons/wrapped-angular-covariance/enco-rearrangement/README.md) · [Radial prior](../../../comparisons/wrapped-angular-covariance/enco-radial-prior/README.md)

At 100 km³, the original law places more than 4.38% above the threshold. Both revised transport laws still have bounds on either side of 2.5%. Tighter optimization of the same marginal inequality on the same mesh cannot resolve the question. Rare impossible volumes arise even before observations in the original prior. These facts concern a model of Enco, independent of what actually fell.

Giving total volume an independent prior reduces the Earth-volume failure at Enco in all six continuous comparisons but has weaker evidence elsewhere. In the 27 simulations across three surveys, 25 upper endpoints failed the stability rule. Increasing every centre by the same log shift with a common likelihood necessarily increases the independent-volume quantiles in the exact point model. Their size is open. With Enco’s original shape and reference volume the estimate near 100 km³ needs a separate test.

## Next test

Check whether a fresh simulation can resolve the 2.5% tail under the independent prior. Separate this from the earlier question about transport.

Start with `python -m pytest -q tests/test_volume_release.py`. Check the [fixed simulation design](../../../comparisons/wrapped-angular-covariance/volume-prior/replication/DESIGN.md) and any completed or reviewed blocks before starting more. Without the scientific environment, reproduce the exact argument using `python -IS benchmarks/wrapped_angular/volume_order.py --verify` and examine the scope of the likelihood assumptions.

For the spatial bounds check [the interpolation design](https://github.com/siyulai21/tephra-fallout-isopachs/tree/1ae11578d752f1a9d62524da730e9ccf8b8b883c/comparisons/wrapped-angular-covariance/enco-interpolation) for results before refining. Independently test a dependence bound on two regions with known covariance, then vary angular resolution.

## Decision

Resolve the percentile only when the correct bound, including spatial and numerical error, clears the criterion. Separate an exact inequality, a floating-point evaluation, a Monte Carlo interval and a geological claim. If unresolved, identify the binding uncertainty. A physically improved tail still requires external forecast checks before any change to the default.

## Recovery

Run `python -m pytest -q tests/test_enco_rearrangement.py tests/test_enco_tail.py`. Retain the 42 point inputs, including the reported minimum, and all 225,792 labels in the complete-law comparison. Check the protocol revision before combining results. An interrupted replication must keep its independent streams apart from the exploratory pilot.
