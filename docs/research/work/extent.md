# Which observations can bound the missing volume?

Reviewed 2026-12-14 UTC at `5f2ca04a99011c8e36bb5a99dc7cdb0154033ffd`.

> The map bounds rely on the assumed measurement rule. If the original field procedure cannot establish a bound, test an explicit mathematical example with jointly uncertain totals.

## Evidence

**Hunga, 18 December 2026 UTC, `84116b58621a595342452865ac26597f299edbeb`.** The [survey](../../../comparisons/survey-extent.csv) puts 67.6% of integrated median volume beyond 100.07 km. Treating the [Neiafu roof dusting](../../../data/audits/hunga-2022/localities.csv) at 257 km as a depth drops the contribution beyond 300 km from 0.412 to 0.003 km³. [Refits](../../../data/audits/hunga-2022/sensitivity.csv) with an assumed regional ceiling also reduce distal volume. Recover the sampling area or a continuous distal bed before choosing between these tails. This example leaves the general bounds open.

[Historical footprints](../../../comparisons/wrapped-angular-covariance/calibration/historical/README.md) · [Unseen lobes](../../../comparisons/wrapped-angular-covariance/calibration/identifiability/README.md) · [Complete circular means](../../../comparisons/wrapped-angular-covariance/calibration/identifiability/mixtures/README.md) · [Independent checks](../../../comparisons/wrapped-angular-covariance/calibration/identifiability/mixtures/tangents/README.md) · [Complete-ring design](../../../comparisons/wrapped-angular-covariance/calibration/identifiability/mixtures/minimax/README.md) · [Isolated sites](../../../comparisons/wrapped-angular-covariance/calibration/identifiability/mixtures/POINTS.md) · [Radial conditioning](../../../comparisons/wrapped-angular-covariance/calibration/representation/RADIAL-RESULTS.md) · [Continuous angular error](../../../comparisons/wrapped-angular-covariance/calibration/representation/CONTINUUM-RESULTS.md)

The local diffuse survey recovers the 0.5 cm footprint with overlap 0.941 while the volume interval misses 120 km³. A different synthetic example has 50 km³. Its six inner circular means at ±5% admit 24–40 km³ under a 300 km limit on exponential lengths. Two more distant means refute that assumption. Allowing lengths to 10,000 km leaves at least 34.56–454.07 km³ compatible with all eight. These are compatible totals under stated assumptions, without probabilities. Sparse point readings contain less information about each circle. Separately, a finite angular basis misses some forked shapes even with free radial coefficients. That lower bound alone cannot explain a survey's volume error.

The [completed prospective comparison](../../../comparisons/wrapped-angular-covariance/calibration/synthetic/RESULTS.md) illustrates the effect on that 50 km³ field. Even with all 96 locations inspected, the integral of the local-direction median map averaged 27.34 km³. Beyond the survey, the map accounted for 2.66 of the true 23.50 km³ on average. Check the spatial support of a proposed measurement before interpreting a narrower interval.

Under the [log-slope alternative](../../../comparisons/wrapped-angular-covariance/calibration/identifiability/mixtures/slopes/README.md), the best worst-case volume factor rises from 1.0715 to 2.0521 at twelve complete circles, 5% relative error and 3–10,000 km thinning lengths. Two of twelve eight-circle comparisons reverse. The [96-site allocation](../../../comparisons/wrapped-angular-covariance/calibration/identifiability/mixtures/bearings/README.md) depends on an independently justified upper bound on angular variation. Keep the two [original numerical failures and their separate resolution](../../../comparisons/wrapped-angular-covariance/calibration/identifiability/mixtures/minimax/refined/README.md).

A [controlled example](../../methods/footprint-error.md) holds volume and peak fixed while the better overlap at every measured level selects 6.82 times the spatial thickness error. The bulk of that error lies inside and outside the bracket of measured radii. A [bound from doubling levels](../../methods/footprint-limits.md) needs evidence about both missing ends. These results address spatial agreement even if the total were known.

With [two filled contour maps](../../methods/paired-isopachs.md), known volumes, a complete common area and a finite thickness ceiling, we can calculate the exact range of spatial error. Preserve both band labels at each location. Two synthetic examples have the same per-level areas and overlap scores, but one cannot agree even approximately everywhere. A coarse raster can also disguise variation inside a pixel.

A [synthetic comparison on nested grids](../../methods/nested-isopachs.md) keeps every coarse knot and all thickness–area pairs. At fixed occupied fraction 1/4 the intersection can be arbitrarily small even with strict outward thinning. Run `python -IS benchmarks/nested_isopachs.py`. A [sufficient bound](../../methods/nested-isopachs.md#when-can-measured-slopes-help) follows from directional and radial slope limits when each footprint has a single outward crossing. For a real survey seek an independent lower bound on the magnitude of the outward slope and an upper bound on angular variation before limiting how far a footprint could move. Use a common mask and retain the joint spatial labels. Check [numerical integration](numerics.md) separately.

## Next test

Can the measurement procedure justify a deterministic bound at a field site?

Trace one bounded reading to the original publication and contemporaneous detection procedure. Separate genuine nondetections from unvisited ground, later erosion and reporting conventions. If a finite deterministic interval is supported, examine its compatibility with a nearby observation using the [two envelopes](../../../comparisons/wrapped-angular-covariance/calibration/identifiability/mixtures/POINTS.md). Treat a conflict as a reason to audit the assumptions and observation history. If the report gives no deterministic bound on fallout, preserve that limitation. Do not convert local preserved thickness to a regional mean without a measurement model.

If the source is unavailable, allow the two totals to vary jointly in the paired calculation. Evaluating only the extremes of each volume can miss both extremes of normalized spatial error. Compare a joint optimization against independent small cases with strict limits, including totals approaching zero. Another question is which two new levels would narrow the error range most in the worst case, and whether reporting only the overlap scores would lose that gain.

If using the [visibility study](https://github.com/siyulai21/tephra-fallout-isopachs/blob/635c9f67856f1f1c2dcaae9be2464dee351fb03f/comparisons/wrapped-angular-covariance/calibration/identifiability/contours/levels/PLAN.md), recover the [anchored contour design](https://github.com/siyulai21/tephra-fallout-isopachs/blob/bbeda0bbbe44f4a60d90203dbe84ea52bda43960/comparisons/wrapped-angular-covariance/calibration/identifiability/contours/PLAN.md) first. Check geometry, survey roster and the original decisions. The [finite query design](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a8d95d5b4b5399ea3583251dbc0117a5ed338755/comparisons/wrapped-angular-covariance/calibration/identifiability/footprints/PLAN.md) drops the anchored family. Apply the [two-count follow-up](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5c66a261db3be105d1a11e93223becfd6b77ba3d/comparisons/wrapped-angular-covariance/calibration/identifiability/footprints/testing/PLAN.md) only to the ten designated cases and preserve its stopping limits.

## Decision

A guarantee depends on a physically supported shape class and measurement rule. If small changes to a reporting floor, upper thinning length or angular assumption destroy the gain, seek direct distal measurements or transport evidence for that restriction. Where a search stops, keep the numerical gap visible and any valid one-sided result. If solving is expensive, independently verify an archived pair or audit the assumed measurement threshold against a surveyed bed. Keep all these development tests separate from the [completed prospective trials](trials.md).

## Recovery

From the repository root run `python -S -m benchmarks.wrapped_angular.calibration_footprint_summary --output comparisons/wrapped-angular-covariance/calibration/historical --verify`. To replay all 288 mixture problems, use the [frozen environment and verification command](../../../comparisons/wrapped-angular-covariance/calibration/identifiability/mixtures/README.md#reproduce). The stored examples and bounds can be checked without repeating the search or fitting a field.

For the contour ranking run `python -IS benchmarks/contour_error.py` and `python -IS benchmarks/contour_check.py`. These work in the [portable methods selection](../SHORT.md). Expect a perfect three-level fit with a 21.20% excess and a competitor with 3.11%.

For the paired bounds run `python -IS benchmarks/paired_isopachs.py` and `python -IS benchmarks/paired_check.py --quick`. Check the two ranges `(0, 1/3]` and `(1/6, 1/2)` and the 3,100 independent calls.

For a short field-independent check use `python -m pytest -q tests/test_calibration_point_intervals.py`. To replay a full slope comparison with the standard library use `python -S -m benchmarks.wrapped_angular.calibration_slope_report --verify`.
