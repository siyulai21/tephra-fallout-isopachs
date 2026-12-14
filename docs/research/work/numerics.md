# When does a small probability loss cause a large volume error?

Reviewed 2026-12-14 UTC at `98871f493eec1037e55cca5e7e81419dbfabe2b2`.

## Evidence

[First-screen audit](../../../comparisons/wrapped-angular-covariance/calibration/screen/field/README.md) · [Conservative brackets](../../../comparisons/wrapped-angular-covariance/calibration/screen/BRACKETS.md) · [Numerical conditioning](../../../comparisons/wrapped-angular-covariance/enco-conditioning/README.md) · [Volume comparisons](../../../comparisons/wrapped-angular-covariance/enco-moments/README.md) · [Shape approximation](../../../comparisons/wrapped-angular-covariance/calibration/representation/README.md)

The numerical calculation passes through several filters. A bound on lost mixture probability can control a bounded CDF difference and still leave a large expected-volume error. Separately, sampling noise and spatial integration can hide a structural inability to represent a secondary peak.

## Next test

Compare the omitted contribution with the survivor expectation at each screening step on the same conditional law.

Start with [Huilo and Satsuma](https://github.com/siyulai21/tephra-fallout-isopachs/tree/82afd425dfc3b2bf4cb0a94b197c24833a622827/comparisons/wrapped-angular-covariance/enco-huilo). Independently reproduce the law before each cutoff, conditional normalization and rounding checks. Separate the effect of retaining the most probable labels from finite occupancy, bounded-event integration and backend precision.

## Decision

Use a one-sided comparison only if the controlled margins justify it. State the distinction between bounds on the continuous integral and floating-point implementation. Report unresolved orderings. If the case data are unavailable, test the claim with a two-component mixture whose rare component dominates its mean, then check actual conditional variances and shape support before transferring it.

## Recovery

Run `python -m pytest -q tests/test_calibration_brackets.py tests/test_enco_filters.py tests/test_enco_backend.py`. Use the stated engine, full-precision geometry and case hashes in the registered experiment. For an alternative bounded test inspect [the volume integration protocol](../../../comparisons/wrapped-angular-covariance/enco-quantiles/integration.md).
