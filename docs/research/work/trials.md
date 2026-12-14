# Do revised transport laws generalize to new fields and survey gaps?

Reviewed 2026-12-14 UTC at `3dfbd1bd744440b3208fd7c26dc38f08c62b968f`.

## Evidence

[Design](../../../comparisons/wrapped-angular-covariance/calibration/DESIGN.md) · [Frozen trials and checkpoint procedure](../../../comparisons/wrapped-angular-covariance/calibration/RUNS.md) · [Offline verified handoff](../../../comparisons/wrapped-angular-covariance/calibration/HANDOFF.md) · [Second score implementation](../../../comparisons/wrapped-angular-covariance/calibration/SCORECHECK.md) · [Simulation precision](../../../comparisons/wrapped-angular-covariance/calibration/monte-carlo/PROSPECTIVE.md) · [Fixed transport comparison](../../../comparisons/wrapped-angular-covariance/transport-normalization/design.md) · [Historical packet recovery](../../../comparisons/wrapped-angular-covariance/transport-normalization/RECOVERY.md)

The [template for a new volume challenge](../../../comparisons/wrapped-angular-covariance/calibration/BLIND.md) requires separate registration. The completed release has now been inspected and is development evidence for future work.

Two different experiments use the same candidate engine. The prospective test has 84 synthetic surveys × three requested modes. The paired real-data study has 29 historical reference packets plus 58 alternatives. Current case revisions, including Mount St Helens with 206 instead of 180 observations, do not replace any historical input.

The [continuous representation study](../../../comparisons/wrapped-angular-covariance/calibration/representation/COUPLED-RESULTS.md) finds at least 0.136 log RMS error for the secondary peak under the registered coefficient constraint. A [different centre profile](../../../comparisons/wrapped-angular-covariance/calibration/representation/CUSP.md) prevents an exact fit to each of the four synthetic fields even with unrestricted coefficients. It need not cause a large error in volume. Neither result ranks predictors. A new challenge can vary the centre while holding volume constant, with separate preregistration and scoring.

The [known-volume release](../../../comparisons/wrapped-angular-covariance/calibration/synthetic/RESULTS.md) passed its 252-fit completeness gate with zero numerical warnings and a second reconstruction of all 17,696 entries. All four fields and their survey designs are now development examples. Capping at 100 cm and fitting the minimum as a point increased absolute log map-volume error in all twelve pairs under every transport. The [simulation calculation](../../../comparisons/wrapped-angular-covariance/calibration/monte-carlo/prospective/) resolves a worse mean interval score under capping for all three transports, and leaves 33 individual inclusion decisions open. No transport contrast separates on the four outcomes protected against this numerical error.

The [one-metre instrument saturation study](../../../comparisons/wrapped-angular-covariance/calibration/instrument/README.md) is complete. The reporting comparison was designed after seeing the original trial and before twelve new event fits. Every absolute log volume error fell against treating 100 cm as exact. Mean error fell from 0.769 to 0.189. All 36 fits passed. Comparing two regions after seeing results revealed that a 1.03% total error could hide 87.02% combined regional error. A lower-bound reading still leaves the distal field weakly identified. [Simulation uncertainty](../../../comparisons/wrapped-angular-covariance/calibration/instrument/UNCERTAINTY.md) is a separate retrospective check.

## Next test

Do the opposite changes at 1 and 32 cm survive a change of integration grid?

Check for the [spatial study](../../../comparisons/wrapped-angular-covariance/calibration/instrument/lattice/PLAN.md) and any active calculation. The original 1 cm mean dropped by 0.0199 with five individual reversals between grids. At 32 cm it rose by 0.0807 with none. Verify each of 36 fits against the old forecasts before new predictions. Preserve a single control on the original point fit. Require paired shifts and numerical sensitivity at both resolutions. If fitting is out of reach, independently challenge the effects of weighting and missing distal volume. Separately verify any available historical transport packets against their own fixed roster.

## Decision

Require a strict change in the expected direction at both resolutions for each level, after accounting for numerical ambiguity. Distinguish agreement of means from agreement in every shift pair. These are development cases. A resolution check cannot validate natural reporting laws or rank transport models. For new challenges protect unseen inputs until registration. Keep requested modes, effective continuations, warnings, matched denominators and unresolved comparisons.

## Recovery

The agenda alone gives the arithmetic and decision. In the methods or expanded selection, `python -IS benchmarks/wrapped_angular/instrument_audit.py` reads two tables. In the full repository, [replay the study](../../../comparisons/wrapped-angular-covariance/calibration/instrument/RECOVERY.md#verify-the-published-comparison) with `python -m benchmarks.wrapped_angular.calibration_instrument_scores --verify`. Expect 36, 24, 52, 72 and 36 rows. The supplemental archive holds a duplicate control and 12 new fits. The original 252-fit experiment is a separate release.

Replay from the [published archive](../../../comparisons/wrapped-angular-covariance/calibration/synthetic/REPLAY.md). The original working folders and any private backups are unnecessary. To regenerate a trial for an explicit reproducibility check only, use current drivers with model files at `8d94fc059fb97d7c1b5330801848731edc29dcab`, never a later model substituted for the same experiment. For genuinely new protected work, wait for all registered checks before accessing outcomes, and follow the [continuity guide](../CONTINUITY.md).
