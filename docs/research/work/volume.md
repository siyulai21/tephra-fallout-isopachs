# Can one constrain Enco’s upper volume tail without imposing the answer?

Reviewed 2026-12-14 UTC at `98871f493eec1037e55cca5e7e81419dbfabe2b2`.

## Evidence

[Case and warning](../../../eruptions/mocho-enco/README.md) · [Continuous probabilities](../../../comparisons/wrapped-angular-covariance/continuous-volume/README.md) · [Marginal tail bounds](../../../comparisons/wrapped-angular-covariance/enco-rearrangement/README.md) · [Radial prior](../../../comparisons/wrapped-angular-covariance/enco-radial-prior/README.md)

At 100 km³, the original law places more than 4.38% above the threshold. Both revised transport laws still have bounds on either side of 2.5%. Tighter optimization of the same marginal inequality on the same mesh cannot resolve the question. Rare impossible volumes arise even before observations in the original prior. These facts concern a model of Enco, independent of what actually fell.

## Next test

Determine whether joint spatial information can put the entire probability bound on one side of 2.5%.

Check [the interpolation design](https://github.com/siyulai21/tephra-fallout-isopachs/tree/1ae11578d752f1a9d62524da730e9ccf8b8b883c/comparisons/wrapped-angular-covariance/enco-interpolation) for results before refining. Independently test a dependence bound on two regions with known covariance, then vary angular resolution. Separately inspect the [independent volume design and replication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/a47853d060e0523dec5dffb6d23d307efe79fb08/comparisons/wrapped-angular-covariance/volume-prior) for a change in assumptions, including scale sensitivity at Pollena and Cordón Caulle.

## Decision

Resolve the percentile only when the correct bound, including spatial and numerical error, clears the criterion. Separate an exact inequality, a floating-point evaluation, a Monte Carlo interval and a geological claim. If unresolved, identify the binding uncertainty. A physically improved tail still requires external forecast checks before any change to the default.

## Recovery

Run `python -m pytest -q tests/test_enco_rearrangement.py tests/test_enco_tail.py`. Retain the 42 point inputs, including the reported minimum, and all 225,792 labels in the complete-law comparison. Check the protocol revision before combining results. An interrupted replication must keep its independent streams apart from the exploratory pilot.
