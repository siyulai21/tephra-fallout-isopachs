# When does a small probability loss cause a large volume error?

Reviewed 2026-12-14 UTC at `012e9765d3a13af51c7b475de1a0a58d90e7786e`.

## Evidence

[Posterior precision](../../../comparisons/wrapped-angular-covariance/enco-precision/README.md) · [Paired bearings](../../../comparisons/wrapped-angular-covariance/enco-vent-pairs/README.md) · [Huilo and Satsuma](../../../comparisons/wrapped-angular-covariance/enco-huilo/README.md) · [Occupancy protocol](../../../comparisons/wrapped-angular-covariance/calibration/screen/OCCUPANCY.md) · [First-screen audit](../../../comparisons/wrapped-angular-covariance/calibration/screen/field/README.md) · [Conservative brackets](../../../comparisons/wrapped-angular-covariance/calibration/screen/BRACKETS.md) · [Numerical conditioning](../../../comparisons/wrapped-angular-covariance/enco-conditioning/README.md) · [Volume comparisons](../../../comparisons/wrapped-angular-covariance/enco-moments/README.md) · [Shape approximation](../../../comparisons/wrapped-angular-covariance/calibration/representation/README.md)

At Huilo the full expectation exceeds 26,121 km³, while the expectation restricted to the sampled labels stays below 19.96 km³. Conditioning on the same observations isolates the effect of selecting labels. The [probability bounds](../../../comparisons/wrapped-angular-covariance/enco-convex-events/README.md) put the full Huilo 99th percentile at most at 100 km³. More than 99% of that full mean comes from fields above a million km³ with combined probability at most 32.585 per million. A plausible-looking high percentile can miss this defect. At Satsuma no such separation was found. Independent covariance matching recovered all 8,192 identities in each case.

The stored laws require median 95% interval factors of 3.18 at recorded sites and 14.65 at the vent, taking one summary per survey. Paired bearings settle 28 of 32 ambiguous outward-thickening comparisons at probability one half. Four remain open for Enco, Tambora and Minoan. These constraints apply to the stipulated coefficient models. The numerical calculation passes through several filters. A bound on lost mixture probability can control a bounded CDF difference and still leave a large expected-volume error. Separately, sampling noise and spatial integration can hide a structural inability to represent a secondary peak.

[Components missing from stored fits](../../../comparisons/wrapped-angular-covariance/calibration/screen/occupancy/README.md) carry more than 2.5% of full posterior probability in 11 of 22 historical surveys with bounded reports. Grouping by regional prior reduces the count to seven. Grouping by transport reduces it to zero. [Rebuilding the geometry](../../../comparisons/wrapped-angular-covariance/calibration/screen/geometry/README.md) leaves those decisions unchanged. An [ideal observer](../../../comparisons/wrapped-angular-covariance/calibration/screen/PROBES.md) can recover details from exact coherent field evaluations that noisy bed measurements cannot resolve.

Including [weights of represented transport families](../../../comparisons/wrapped-angular-covariance/calibration/screen/variation/README.md) raises the transport count to nine. Yet [five fixed probes per survey](../../../comparisons/wrapped-angular-covariance/calibration/screen/marginals/README.md) show less than one percentage point change in all 1,015 regional thickness probabilities under the stated simulation and arithmetic assumptions. Use the [adjusted limits](../../../comparisons/wrapped-angular-covariance/calibration/screen/marginals/adjusted/summary.csv). The initial calculation mixed training and probe geometry in six surveys. A single-site result leaves dependence, map integrals and the far tail unresolved.

## Next test

Test whether joint exceedance at two locations can expose a change invisible to the individual probes.

Start with `python -m pytest -q tests/test_enco_huilo_covariance.py tests/test_enco_huilo_study.py tests/test_enco_convex_study.py`. Reproduce `python -m pytest -q tests/test_calibration_marginal_archive.py tests/test_calibration_marginal_transfer.py`. Use the [frozen sites and thresholds](../../../comparisons/wrapped-angular-covariance/calibration/screen/MARGINALS.md) and consistent stored geometry. First derive marginal-only bounds, then use a synthetic dependence control with identical scalar distributions. Before opening any new joint results, fix the pairs, thresholds, event, precision target and correction for multiple comparisons. Compare membership in one coherent field with assigning labels independently at two sites.

## Decision

Use a one-sided comparison only if the controlled margins justify it. State the distinction between bounds on the continuous integral and floating-point implementation. Report unresolved orderings. If the case data are unavailable, test the claim with a two-component mixture whose rare component dominates its mean, then check actual conditional variances and shape support before transferring it.

## Recovery

Run `python -m pytest -q tests/test_calibration_occupancy_archive.py tests/test_calibration_brackets.py tests/test_enco_filters.py tests/test_enco_backend.py`. Use the stated engine, full-precision geometry and case hashes in the registered experiment. For an alternative bounded test inspect [the volume integration protocol](../../../comparisons/wrapped-angular-covariance/enco-quantiles/integration.md).
