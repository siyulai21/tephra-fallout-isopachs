# Do revised transport laws generalize to new fields and survey gaps?

Reviewed 2026-12-14 UTC at `6add83f5e15eac4c4ad7f8fbd1d8825d10d63cbd`.

## Evidence

[Design](../../../comparisons/wrapped-angular-covariance/calibration/DESIGN.md) · [Frozen trials and checkpoint procedure](../../../comparisons/wrapped-angular-covariance/calibration/RUNS.md) · [Offline verified handoff](../../../comparisons/wrapped-angular-covariance/calibration/HANDOFF.md) · [Second score implementation](../../../comparisons/wrapped-angular-covariance/calibration/SCORECHECK.md) · [Simulation precision](../../../comparisons/wrapped-angular-covariance/calibration/monte-carlo/PROSPECTIVE.md) · [Fixed transport comparison](../../../comparisons/wrapped-angular-covariance/transport-normalization/design.md) · [Historical packet recovery](../../../comparisons/wrapped-angular-covariance/transport-normalization/RECOVERY.md)

The [template for a new volume challenge](../../../comparisons/wrapped-angular-covariance/calibration/BLIND.md) requires separate registration. The completed release has now been inspected and is development evidence for future work.

Two different experiments use the same candidate engine. The prospective test has 84 synthetic surveys × three requested modes. The paired real-data study has 29 historical reference packets plus 58 alternatives. Current case revisions, including Mount St Helens with 206 instead of 180 observations, do not replace any historical input.

The [continuous representation study](../../../comparisons/wrapped-angular-covariance/calibration/representation/COUPLED-RESULTS.md) finds at least 0.136 log RMS error for the secondary peak under the registered coefficient constraint. A [different centre profile](../../../comparisons/wrapped-angular-covariance/calibration/representation/CUSP.md) prevents an exact fit to each of the four synthetic fields even with unrestricted coefficients. It need not cause a large error in volume. Neither result ranks predictors. A new challenge can vary the centre while holding volume constant, with separate preregistration and scoring.

The [known-volume release](../../../comparisons/wrapped-angular-covariance/calibration/synthetic/RESULTS.md) passed its 252-fit completeness gate with zero numerical warnings and a second reconstruction of all 17,696 entries. All four fields and their survey designs are now development examples. Capping at 100 cm and fitting the minimum as a point increased absolute log map-volume error in all twelve pairs under every transport. The [simulation calculation](../../../comparisons/wrapped-angular-covariance/calibration/monte-carlo/prospective/) resolves a worse mean interval score under capping for all three transports, and leaves 33 individual inclusion decisions open. No transport contrast separates on the four outcomes protected against this numerical error.

## Next test

Compare the twelve capped reports under a known instrument limit and a point fit.

Use the [fixed saturation design](https://github.com/siyulai21/tephra-fallout-isopachs/blob/501c644047021443f1e52c56854b40aa3124fadd/comparisons/wrapped-angular-covariance/calibration/instrument/PLAN.md). Keep that experiment exploratory. A true sensor limit bounds the reading. The preservation of part of a bed can follow a different process. Protect any new challenge using genuinely separate inputs and registration. Separately verify the historical transport packets against the fixed roster.

## Decision

No transport change follows from these artificial cases. Report all requested modes, effective continuations, warnings, matched denominators and unresolved comparisons. Preserve prior exposure and the original score tables alongside any follow-up.

## Recovery

Replay from the [published archive](../../../comparisons/wrapped-angular-covariance/calibration/synthetic/REPLAY.md). The original working folders and any private backups are unnecessary. To regenerate a trial for an explicit reproducibility check only, use current drivers with model files at `8d94fc059fb97d7c1b5330801848731edc29dcab`, never a later model substituted for the same experiment. For genuinely new protected work, wait for all registered checks before accessing outcomes, and follow the [continuity guide](../CONTINUITY.md).
