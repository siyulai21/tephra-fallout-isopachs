# How often are distal deposits thicker than their forecasts?

Reviewed 2026-12-14 UTC at `98871f493eec1037e55cca5e7e81419dbfabe2b2`.

## Evidence

[Extrapolation](../../../comparisons/wrapped-angular-covariance/calibration/extrapolation/README.md) · [Field scores](../../../comparisons/wrapped-angular-covariance/calibration/field/README.md) · [IDW control](../../../comparisons/wrapped-angular-covariance/idw-control/README.md) · [Weighting experiment](../../../comparisons/wrapped-angular-covariance/idw-control/balance/README.md)

In the historical geographic tests, 55 measured beds beyond all training radii exceeded the nominal upper 95% interval endpoint and four fell below the lower endpoint. Three surveys account for 40 high misses. A method ranking on missing quadrants reverses under a change from equal regions to equal beds. Calbuco has 141 of its 145 measurements in one quadrant.

## Next test

Determine how much of the distal asymmetry survives leaving out each volcanic system.

First check existing omissions. Freeze the scoring population and keep fold denominators. Match sites, evidence types, training size, radius ratio and angular support. Compare signed errors and interval misses by distance and system without counting overlapping masks or later editions as independent replicates. Reconcile reported minima as exceedances separately.

## Decision

Persistent misses across independent settings motivate a challenge to the observation or transport law. Concentration in one system calls for a source-specific review before generalization. If existing tests answer this, predeclare an independent transfer test on a new survey before reading the forecasts. Hold new predictions private until the relevant design allows scoring.

## Recovery

Run `python -m pytest -q tests/test_calibration_extrapolation.py tests/test_idw_balance.py`. Use the [balance fold inventory](../../../comparisons/wrapped-angular-covariance/idw-control/balance/slots.csv) and retained predictions. Do not refit a model merely to rescore it. The historical results are development evidence.
