# Where and why do forecasts miss thick deposits?

Reviewed 2026-12-14 UTC at `3dfbd1bd744440b3208fd7c26dc38f08c62b968f`.

## Evidence

The [synthetic check on joint reports](../../methods/joint-reports.md) establishes a limit on what can be inferred about simultaneous detections. Pairs can be independent under two models with different probabilities for the whole pattern. A joint calculation must preserve the state shared across sites. Check the assumed observation and sampling laws before applying this argument to a field survey.

A [catalogue-wide membership test](../../../comparisons/wrapped-angular-covariance/fold-independence/README.md) recovered all 262 available published blocks. Changing reports individually 12,693 times or restoring all 637 minima to lower limits left training and test memberships unchanged. In a constructed joint challenge, two Tambora reports remained held out while a third entered training. A [14-site control](../../../tests/test_holdout_response.py) shows that one change can suffice in a smaller survey. Record which report types are known before a visit. Test membership separately from predictive scores before transferring this design to a new sampling frame.

[Geographic block counts](../../../comparisons/coverage.md) · [Extrapolation](../../../comparisons/wrapped-angular-covariance/calibration/extrapolation/README.md) · [Field scores](../../../comparisons/wrapped-angular-covariance/calibration/field/README.md) · [IDW control](../../../comparisons/wrapped-angular-covariance/idw-control/README.md) · [Weighting experiment](../../../comparisons/wrapped-angular-covariance/idw-control/balance/README.md)

In the historical geographic tests, 55 measured beds beyond all training radii exceeded the nominal upper 95% interval endpoint and four fell below the lower endpoint. Three surveys account for 40 high misses. A method ranking on missing quadrants reverses under a change from equal regions to equal beds. Calbuco has 141 of its 145 measurements in one quadrant.

For the current catalogue, weighting measurements by geographic block or by record places three surveys on different sides of 95% coverage. At Ilopango 64 of 65 measurements are covered. A miss in a block with only four eligible measurements brings the block mean down to 93.75%. Recheck the scoring population before treating a discrepancy as a change in model performance.

[Distal reports by source](../../../comparisons/wrapped-angular-covariance/calibration/distal/README.md) · [Campanian crosswalk](../../../comparisons/wrapped-angular-covariance/calibration/campanian/README.md) · [Borshchevo wall](../../../comparisons/wrapped-angular-covariance/calibration/borshchevo/README.md) · [Source versions](../../../comparisons/wrapped-angular-covariance/calibration/lineage/README.md) · [Directions](../../../comparisons/wrapped-angular-covariance/calibration/lineage/DIRECTIONS.md)

Giving each of 22 named groups equal weight leaves an 11.67 percentage point excess of high over low misses among the 267 measurements. The smallest difference after any one group omission is 7.69 points. If all 377 reports are admitted with values anywhere in their reported bounds, the difference can fall below zero under broader group weights. In the historical Campanian survey, 18 of 20 high distal misses are anonymous compilation records. A 12 cm reading at one named wall exceeds the forecast 97.5th percentile of 0.775 cm and the upper bound of 0.8062 cm across a 1 km location scenario. These are development findings, conditional on the site and the fitted law. Errors at several locations in one fold need not be independent.

The archive has seven engine hashes. Five reports have matching reconstructed sources without a known production commit. Verify the generating code, its dependencies, input edition and numerical output separately. In 18 splits, a directional model active on the full survey is inactive on training data alone. Check the recorded mode on every split.

At [Kostenki 14](../../../comparisons/wrapped-angular-covariance/calibration/kostenki/README.md) the reported 1.4 cm remains a high miss for any finite weighted arithmetic mean of co-located sections under the stated dependence assumptions. The [full model](../../../comparisons/wrapped-angular-covariance/calibration/kostenki/unscreened/README.md) gives a simultaneous 95% Monte Carlo upper limit of 2.28929% for reaching this thickness. The [refined comparison](../../../comparisons/wrapped-angular-covariance/calibration/kostenki/refinement/README.md) separates the two upper limits at 1.4 cm by as little as 0.61 parts per million. Their ordering at 1.35 cm remains unresolved.

Only the archived forecast was checked for separated sections. [One of twelve cases](../../../comparisons/wrapped-angular-covariance/calibration/kostenki/spacing/README.md) was initially unresolved. A [post hoc derivative bound](../../../comparisons/wrapped-angular-covariance/calibration/kostenki/derivative/README.md) places even the 1.35 cm case within 1 km below 2.5%. These checks cannot tell us what was averaged or how large an area the sections spanned.

[Scaling 25 Campanian pumice thicknesses](../../../comparisons/wrapped-angular-covariance/calibration/component-fraction/README.md) by two still leaves 20 of 21 distal reports above the interval. Across **every** shared multiplier from one to four, 17 stay high under the registered rule. A mathematical upper bound alone gives an eighteenth at Borshchevo. Neither of the other two shows a demonstrated reversal. A shared fraction for the missing fallout cannot explain the pattern over that range. The test says little about differences among sites. The same 21 reports were reused throughout.

The [named pattern and survey count](../../methods/report-selection.md) can rank the same two models differently even if all six-site distributions agree across an eight-site survey. If all seven-site distributions agree the two changes must have the same sign for fixed targets. This is a mathematical result. No field probabilities were calculated.

## Next test

Separate the source location from the forecasting failure at five upwind Cordón Caulle sections.

Follow the [two independent designs](../STUDIES.md) for Cordón Caulle. Check the [June 2011 section identities](../../../data/audits/cordon-caulle-2011/README.md) and opening vent before proposing a relocation. Separately test all posterior components with the registered origin fixed and compare restoring two upwind neighbours. A repeated holdout with the same training and test rows is one line of evidence. If those studies are under way, recover the excavation table at Kostenki and identify the quantity, weights and geometry before interpreting averaging bounds.

## Decision

Persistent misses across independent settings motivate a challenge to the observation or transport law. Concentration in one system calls for a source-specific review before generalization. If existing tests answer this, predeclare an independent transfer test on a new survey before reading the forecasts. Hold new predictions private until the relevant design allows scoring.

## Recovery

In an agenda-only session run the [three-site example](../SHORT.md#a-three-site-calculation-with-no-case-files) with standard Python. The calculation is complete for the stated artificial laws. For a new prediction study identify what information is still shared after conditioning only on the reported signs. Preserve a test of the actual forecast law. In the methods or expanded selection compare `python -IS benchmarks/report_selection.py`, `python -IS benchmarks/report_moments.py` and the [common-factor counterexample](../../methods/joint-reports.md#when-would-the-calculation-be-inappropriate).

For the [held-out report experiment](../../../comparisons/wrapped-angular-covariance/fold-independence/REPLAY.md) run `python -IS benchmarks/wrapped_angular/holdout_receipts.py`. Its `--tambora` option works in a [small handover](../SHORT.md). A full rerun can resume at a checked survey in the same software environment. Use a separate directory when the environment changes.

Use `python -S -m benchmarks.wrapped_angular.coverage_weights --verify` to check the denominators in a source export. Run `python -m pytest -q tests/test_calibration_extrapolation.py tests/test_idw_balance.py`. For the historical set use `python -S -m benchmarks.wrapped_angular.calibration_distal_report --verify --output comparisons/wrapped-angular-covariance/calibration/distal`. Use the [balance fold inventory](../../../comparisons/wrapped-angular-covariance/idw-control/balance/slots.csv) and retained predictions. Do not refit a model merely to rescore it. The historical results are development evidence. For the Campanian comparison use `python -m benchmarks.wrapped_angular.calibration_component_report --verify --output comparisons/wrapped-angular-covariance/calibration/component-fraction`. Follow the [historical source checks](../../../comparisons/wrapped-angular-covariance/calibration/component-fraction/REPLAY.md) before regenerating any Monte Carlo samples.
