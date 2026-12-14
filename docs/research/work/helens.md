# Why does the 1980 Mount St Helens reconstruction miss the deposit axis?

Reviewed 2026-12-14 UTC at `c75a47275909515aab8a308f276a56d8b2b143ba`.

> Geographic fold 3 and the distal test share 51 of 52 targets. Recover station dates and loading conversions before dividing residuals by source. If blocked, bound the effect of the two unmatched targets.

## Evidence

[Reinspection and comparison](../../../data/audits/mount-st-helens-1980/reinspection/VOLUME-CHECK.md) · [Open station leads](../../../data/audits/mount-st-helens-1980/reinspection/SEARCH.md) · [Loading calibration](../../../data/audits/mount-st-helens-1980/reinspection/loading/README.md) · [Matched masks](../../../comparisons/wrapped-angular-covariance/idw-control/FIXED-MASK.md) · [Partial sections](../../../comparisons/wrapped-angular-covariance/partial-exposure/PLAN.md) · [Local covariance](../../../comparisons/wrapped-angular-covariance/field-identity/design.md) · [Twelve matched refits](../../../comparisons/wrapped-angular-covariance/field-identity/helens/README.md) · [Site predictions](../../../comparisons/wrapped-angular-covariance/idw-control/helens-fixed/pairs.csv) · [Loading records](../../../data/audits/mount-st-helens-1980/reinspection/loading/sites.csv)

The May 18 target includes airborne blast-cloud and lofted ash, excluding direct currents. Six proximal intervals and 20 component minima changed the map integral from about 3.80 to 0.579 km³. On a separate fine quadrature the old integral has 2.449 km³ inside the unsampled first 3 km. Adding the graphical column A1 alone takes the whole integral from 3.820 to 0.654 km³. Removing it after the other additions changes the result by just 0.00072 km³. Its isolated effect cannot be added to those of the other columns. The revised field misses the strong Ritzville transect gradient and distant beds. A published minimum inside a cutoff is not a reference whole-Earth truth.

The [incomplete-section study](../../../comparisons/wrapped-angular-covariance/partial-exposure/README.md) raised the median map volume by 20% under a threshold rule but did not eliminate distal misses. In the [trace-station experiment](../../../comparisons/wrapped-angular-covariance/partial-exposure/exchange/README.md), the score ranking reverses when JD21 enters training. [Archive evidence](../../../data/audits/mount-st-helens-1980/reinspection/davis/README.md) supports some ash, with an uncertain depth. Keep the separate loading transect available to test whether the disagreement extends beyond these beds.

## Next test

Trace dates and conversion groups for the stations that distinguish the two distal comparisons.

Start with the existing Montana loading audit. Join `code` in `helens-fixed/pairs.csv` to `id` in `reinspection/loading/sites.csv`. Keep unmatched reports on both sides. Inventory the report types actually matched. Look up dates and conversion groups in the original field records. A join on ID cannot supply missing dates. If only measured values match, restrict the comparison to those values. Separate the 51 shared stations from the two exceptions before comparing signed residuals. Geographic fold 3 and the distal test share 51 of 52 targets encoded as measurements. Report unique-site counts and trace the two differing stations. Ritzville fields B and C may overlap JD10 and JD9 at a later sampling date. Check independence before counting additional observations. Treat a loading calibration shared by stations as a group uncertainty. Check the partial-exposure and local-variance plans before proposing a new fit.

## Decision

If the sign or size of the discrepancy rests on the two exceptions, report that dependence. Otherwise test whether the same bias occurs in any demonstrably independent part of the transect. A correction reducing a point residual need not repair a transect. Preserve the accepted readings if they survive reinspection. If only the partition of local variation changes, test whether held-out forecasts remain identical while volume moves. When calculation is blocked, select one unresolved station with an identifiable source and record what that search rules out.

## Recovery

Run `python -m benchmarks.verify_sources --case mount-st-helens-1980` and `python -m pytest -q tests/test_helens_loading.py tests/test_helens_influence.py`. Keep the [historical edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4/eruptions/mount-st-helens-1980) distinct from the [206-site edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/f317cfc58e9d631766276ce7c2c9fdf0438fd144/eruptions/mount-st-helens-1980).
