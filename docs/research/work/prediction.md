# How often are distal deposits thicker than their forecasts?

Reviewed 2026-12-14 UTC at `f16cec6e78b02f554603b61af1489cc144e42b07`.

## Evidence

[Geographic block counts](../../../comparisons/coverage.md) · [Extrapolation](../../../comparisons/wrapped-angular-covariance/calibration/extrapolation/README.md) · [Field scores](../../../comparisons/wrapped-angular-covariance/calibration/field/README.md) · [IDW control](../../../comparisons/wrapped-angular-covariance/idw-control/README.md) · [Weighting experiment](../../../comparisons/wrapped-angular-covariance/idw-control/balance/README.md)

In the historical geographic tests, 55 measured beds beyond all training radii exceeded the nominal upper 95% interval endpoint and four fell below the lower endpoint. Three surveys account for 40 high misses. A method ranking on missing quadrants reverses under a change from equal regions to equal beds. Calbuco has 141 of its 145 measurements in one quadrant.

For the current catalogue, weighting measurements by geographic block or by record places three surveys on different sides of 95% coverage. At Ilopango 64 of 65 measurements are covered. A miss in a block with only four eligible measurements brings the block mean down to 93.75%. Recheck the scoring population before treating a discrepancy as a change in model performance.

[Distal reports by source](../../../comparisons/wrapped-angular-covariance/calibration/distal/README.md) · [Campanian crosswalk](../../../comparisons/wrapped-angular-covariance/calibration/campanian/README.md) · [Borshchevo wall](../../../comparisons/wrapped-angular-covariance/calibration/borshchevo/README.md) · [Source versions](../../../comparisons/wrapped-angular-covariance/calibration/lineage/README.md) · [Directions](../../../comparisons/wrapped-angular-covariance/calibration/lineage/DIRECTIONS.md)

Giving each of 22 named groups equal weight leaves an 11.67 percentage point excess of high over low misses among the 267 measurements. The smallest difference after any one group omission is 7.69 points. If all 377 reports are admitted with values anywhere in their reported bounds, the difference can fall below zero under broader group weights. In the historical Campanian survey, 18 of 20 high distal misses are anonymous compilation records. A 12 cm reading at one named wall exceeds the forecast 97.5th percentile of 0.775 cm and the upper bound of 0.8062 cm across a 1 km location scenario. These are development findings, conditional on the site and the fitted law. Errors at several locations in one fold need not be independent.

The archive has seven engine hashes. Five reports have matching reconstructed sources without a known production commit. Verify the generating code, its dependencies, input edition and numerical output separately. In 18 splits, a directional model active on the full survey is inactive on training data alone. Check the recorded mode on every split.

## Next test

Check how the 1.4 cm excavation average at Kostenki 14 compares with a forecast for one bed, allowing for shared uncertainty among readings.

Use the [registered designs](../STUDIES.md) for the average, location sensitivity and unfiltered model. Recover the number and geometry of sections if possible. Preserve the unknown dependence if those records remain unavailable. Check which conclusions persist for a range of plausible rounding intervals and which depend on numerical resolution. A shared correction of the amount missing from Campanian training sections is a separate sensitivity. Any test on a new survey needs its own design.

## Decision

Persistent misses across independent settings motivate a challenge to the observation or transport law. Concentration in one system calls for a source-specific review before generalization. If existing tests answer this, predeclare an independent transfer test on a new survey before reading the forecasts. Hold new predictions private until the relevant design allows scoring.

## Recovery

Use `python -S -m benchmarks.wrapped_angular.coverage_weights --verify` to check the denominators in a source export. Run `python -m pytest -q tests/test_calibration_extrapolation.py tests/test_idw_balance.py`. For the historical set use `python -S -m benchmarks.wrapped_angular.calibration_distal_report --verify --output comparisons/wrapped-angular-covariance/calibration/distal`. Use the [balance fold inventory](../../../comparisons/wrapped-angular-covariance/idw-control/balance/slots.csv) and retained predictions. Do not refit a model merely to rescore it. The historical results are development evidence.
