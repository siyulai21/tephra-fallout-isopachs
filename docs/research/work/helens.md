# Why does the 1980 Mount St Helens reconstruction miss the deposit axis?

Reviewed 2026-12-14 UTC at `98871f493eec1037e55cca5e7e81419dbfabe2b2`.

## Evidence

[Reinspection and comparison](../../../data/audits/mount-st-helens-1980/reinspection/VOLUME-CHECK.md) · [Open station leads](../../../data/audits/mount-st-helens-1980/reinspection/SEARCH.md) · [Loading calibration](../../../data/audits/mount-st-helens-1980/reinspection/loading/README.md) · [Matched masks](../../../comparisons/wrapped-angular-covariance/idw-control/FIXED-MASK.md) · [Partial sections](../../../comparisons/wrapped-angular-covariance/partial-exposure/PLAN.md) · [Local covariance](../../../comparisons/wrapped-angular-covariance/field-identity/design.md)

The May 18 target includes airborne blast-cloud and lofted ash, excluding direct currents. Six proximal intervals and 20 component minima changed the map integral from about 3.80 to 0.579 km³. The revised field misses the strong Ritzville transect gradient and distant beds. A published minimum inside a cutoff is not a reference whole-Earth truth.

## Next test

Separate incomplete sections from model shape using the fixed distal holdouts and external transect.

Trace the Montana measurements to common loading conversions and sampling dates. Compare the signed residuals by measurement type. Geographic fold 3 and the distal test share 51 of 52 targets encoded as measurements. Report unique-site counts and trace the two differing stations. Ritzville fields B and C may overlap JD10 and JD9 at a later sampling date. Check independence before counting additional observations. Treat a loading calibration shared by stations as a group uncertainty. Check the partial-exposure and local-variance plans before proposing a new fit.

## Decision

A correction reducing a point residual need not repair a transect. Preserve the accepted readings if they survive reinspection. If only the partition of local variation changes, test whether held-out forecasts remain identical while volume moves. When calculation is blocked, select one unresolved station with an identifiable source and record what that search rules out.

## Recovery

Run `python -m benchmarks.verify_sources --case mount-st-helens-1980` and `python -m pytest -q tests/test_helens_loading.py tests/test_helens_influence.py`. Keep the [historical edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4/eruptions/mount-st-helens-1980) distinct from the [206-site edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/f317cfc58e9d631766276ce7c2c9fdf0438fd144/eruptions/mount-st-helens-1980).
