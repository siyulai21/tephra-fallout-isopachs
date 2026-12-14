# Do revised transport laws generalize to new fields and survey gaps?

Reviewed 2026-12-14 UTC at `898c7a39d7ce29c06bd403db2d92abb02cfd7f9e`.

## Evidence

[Design](../../../comparisons/wrapped-angular-covariance/calibration/DESIGN.md) · [Frozen trials and checkpoint procedure](../../../comparisons/wrapped-angular-covariance/calibration/RUNS.md) · [Offline verified handoff](../../../comparisons/wrapped-angular-covariance/calibration/HANDOFF.md) · [Second score implementation](../../../comparisons/wrapped-angular-covariance/calibration/SCORECHECK.md) · [Simulation precision](../../../comparisons/wrapped-angular-covariance/calibration/monte-carlo/PROSPECTIVE.md) · [Fixed transport comparison](../../../comparisons/wrapped-angular-covariance/transport-normalization/design.md) · [Historical packet recovery](../../../comparisons/wrapped-angular-covariance/transport-normalization/RECOVERY.md)

The [template for a new volume challenge](../../../comparisons/wrapped-angular-covariance/calibration/BLIND.md) requires separate registration. The completed release has now been inspected and is development evidence for future work.

Two different experiments use the same candidate engine. The prospective test has 84 synthetic surveys × three requested modes. The paired real-data study has 29 historical reference packets plus 58 alternatives. Current case revisions, including Mount St Helens with 206 instead of 180 observations, do not replace any historical input.

The [continuous representation study](../../../comparisons/wrapped-angular-covariance/calibration/representation/COUPLED-RESULTS.md) finds at least 0.136 log RMS error for the secondary peak under the registered coefficient constraint. A [different centre profile](../../../comparisons/wrapped-angular-covariance/calibration/representation/CUSP.md) prevents an exact fit to each of the four synthetic fields even with unrestricted coefficients. It need not cause a large error in volume. Neither result ranks predictors. A new challenge can vary the centre while holding volume constant, with separate preregistration and scoring.

The [known-volume release](../../../comparisons/wrapped-angular-covariance/calibration/synthetic/RESULTS.md) passed its 252-fit completeness gate with zero numerical warnings and a second reconstruction of all 17,696 entries. All four fields and their survey designs are now development examples. Capping at 100 cm and fitting the minimum as a point increased absolute log map-volume error in all twelve pairs under every transport. The [simulation calculation](../../../comparisons/wrapped-angular-covariance/calibration/monte-carlo/prospective/) resolves a worse mean interval score under capping for all three transports, and leaves 33 individual inclusion decisions open. No transport contrast separates on the four outcomes protected against this numerical error.

The [saturation protocol](../../../comparisons/wrapped-angular-covariance/calibration/instrument/PLAN.md) and [recovery guide](../../../comparisons/wrapped-angular-covariance/calibration/instrument/RECOVERY.md) now identify which driver, model, inputs and public reference archive belong together. The artificial maps, high-value masks and point control have been specified. A successful check of the original driver's archive hash alone cannot establish that its reported volume quantiles agree with the draws.

## Next test

Check whether correcting a known instrument limit improves volume and footprint together.

Look for the [paired study](../../../comparisons/wrapped-angular-covariance/calibration/instrument/RECOVERY.md) and check for intervening work before running anything. The comparison uses 12 event surveys, their 12 point controls and 12 surveys with uncapped readings. A separate pipeline control is a repeated point fit. Keep that experiment exploratory. A true sensor limit bounds the reading. The preservation of part of a bed can follow a different process. Protect any new challenge using genuinely separate inputs and registration. Separately verify the historical transport packets against the fixed roster.

## Decision

No transport change follows from these artificial cases. Report all requested modes, effective continuations, warnings, matched denominators and unresolved comparisons. Preserve prior exposure and the original score tables alongside any follow-up.

## Recovery

Use a full checkout for the instrument study. Check the [idle directory or ZIP](../../../comparisons/wrapped-angular-covariance/calibration/instrument/RECOVERY.md#check-an-existing-calculation) with `python -m benchmarks.wrapped_angular.calibration_instrument_replay "$packet"`. Use `--progress` only to recover a partial directory. The original 252-fit experiment is a separate release.

Replay from the [published archive](../../../comparisons/wrapped-angular-covariance/calibration/synthetic/REPLAY.md). The original working folders and any private backups are unnecessary. To regenerate a trial for an explicit reproducibility check only, use current drivers with model files at `8d94fc059fb97d7c1b5330801848731edc29dcab`, never a later model substituted for the same experiment. For genuinely new protected work, wait for all registered checks before accessing outcomes, and follow the [continuity guide](../CONTINUITY.md).
