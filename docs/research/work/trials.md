# Do revised transport laws generalize to new fields and survey gaps?

Reviewed 2026-12-14 UTC at `dabd385ba7a860d20d7f244614392174f89af0f8`.

## Evidence

[Design](../../../comparisons/wrapped-angular-covariance/calibration/DESIGN.md) · [Frozen trials and checkpoint procedure](../../../comparisons/wrapped-angular-covariance/calibration/RUNS.md) · [Offline verified handoff](../../../comparisons/wrapped-angular-covariance/calibration/HANDOFF.md) · [Second score implementation](../../../comparisons/wrapped-angular-covariance/calibration/SCORECHECK.md) · [Simulation precision](../../../comparisons/wrapped-angular-covariance/calibration/monte-carlo/PROSPECTIVE.md) · [Fixed transport comparison](../../../comparisons/wrapped-angular-covariance/transport-normalization/design.md) · [Historical packet recovery](../../../comparisons/wrapped-angular-covariance/transport-normalization/RECOVERY.md)

The [template for a new volume challenge](../../../comparisons/wrapped-angular-covariance/calibration/BLIND.md) requires separate registration. It has no access to sealed outcomes.

Two different experiments use the same candidate engine. The prospective test has 84 synthetic surveys × three requested modes. The paired real-data study has 29 historical reference packets plus 58 alternatives. Current case revisions, including Mount St Helens with 206 instead of 180 observations, do not replace any historical input.

The [continuous representation study](../../../comparisons/wrapped-angular-covariance/calibration/representation/COUPLED-RESULTS.md) finds at least 0.136 log RMS error for the secondary peak under the registered coefficient constraint. A [different centre profile](../../../comparisons/wrapped-angular-covariance/calibration/representation/CUSP.md) prevents an exact fit to each of the four synthetic fields even with unrestricted coefficients. It need not cause a large error in volume. Neither result ranks predictors. A new challenge can vary the centre while holding volume constant, with separate preregistration and scoring.

## Next test

Verify completeness using the count-only readers, then recover one missing fit if resources and ownership permit.

For a quiet joined directory, `python -m benchmarks.wrapped_angular.calibration_checkpoint --run "$work/joined" --next` can identify one missing trial. Check the actual path and other writers first. This command reserves nothing. Reject restores marked `.INCOMPLETE` even when all mode folders look complete. For the prospective study, validate snapshot, input, version, mode, array, receipt and numerical-check identities. Keep the outcomes sealed until the complete 252-fit gate passes. Never inspect the predictions, partial scores or trends to direct development. Restrict diagnostic logs to authorized private storage. A traceback on corrupted input may expose raw predictions. Do not read numerical errors or publish logs during collection. Reproduce failures using artificial corruptions. Reconcile conflicting duplicates. A completed provisional fit with a warning stays in the denominator. Check transport packets separately.

## Decision

After completeness, follow the registered scoring plan and independent score checks, reporting all designs, effective modes, warnings and mismatches. Pair the real surveys on the original editions and training masks. If the gate fails, diagnose identity or recovery without examining accuracy. A small fallback is to test the reader against synthetic corruptions. An inability to reconstruct the frozen engine blocks a new fit.

## Recovery

Run `python -m pytest -q tests/test_calibration_checkpoint.py tests/test_calibration_join.py tests/test_calibration_handoff.py tests/test_transport_status.py`. Use current checkpoint, trial and transport drivers. Following the linked recovery guides, extract only the indicated model files at `8d94fc059fb97d7c1b5330801848731edc29dcab` and historical reference at `61df518fd05b28c0ea04cea0beaa04af0586c3d4`. The old engine checkout lacks the current drivers. A single eligible trial can be selected with `--arms inspected --surveys single-72437-inspected --modes local-direction`. Use only the appropriate trial runner, joiner and status reader during collection. Rebuild missing scratch from registered inputs. Keep partial predictions private.
