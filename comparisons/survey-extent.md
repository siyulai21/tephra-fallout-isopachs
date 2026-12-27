# How much fallout lies beyond the survey?

The chart partitions the volume under each median thickness map. The green area represents material inside the smallest convex polygon enclosing all accepted observations. Blue represents material outside that polygon but no farther from the vent than the most distant observation. Orange represents material beyond that radius. The two right columns give the sum of blue and orange, then orange alone.

![Survey coverage of each modeled bulk fallout volume](survey-extent.png)

[Download the volumes, fractions and checks](survey-extent.csv) · [Read the field audits and maps](../eruptions/README.md)

## Is thin fallout always far away?

**Eight of the 38 maps place more than half their bulk volume where thickness is below 1 cm.** In four of them over half the volume is both thin and beyond the farthest station. The distinction matters when deciding whether to search the existing survey region for missing layers or look farther afield.

![Volume below 1 cm as a share of each median map, split inside the survey hull, between hull and farthest site, and farther away](thin-fallout.png)

* At [Mount St. Helens](../eruptions/mount-st-helens-1980/README.md) the thin share is 76.9%. Over half the map volume is thin and **inside** the survey hull. At [Pinatubo](../eruptions/pinatubo-1991-layer-c/README.md) 34.8% of the Layer C volume is thin but just 1.5% is both thin and beyond the survey radius.
* At [El Reventador](../data/audits/reventador-2002/RESULTS.md), 30.2% is thin but only 5.6% is thin and beyond 119.7 km. The survey hull leaves 35.2% outside. The large gap near the vent matters too. Fully 20.2% of the volume sits inside the distance to the nearest station.
* At [Enco](../eruptions/mocho-enco/README.md) the concern runs the other way. Of the 55.0% beyond the survey radius, about 41.6 percentage points are **at least** 1 cm thick. This map diagnostic is separate from Enco’s unstable draw interval.
* At [St Vincent](../eruptions/soufriere-st-vincent-2021/README.md) 33.8% is thinner than 1 cm and 28.7% is both thin and beyond the farthest observation at 14.95 km. The long axis of the thin outer beds changes when the fit uses only the 25 sequence totals.
* [Novarupta](novarupta-1912/README.md) puts 32.3% below 1 cm and 22.4% both below 1 cm and beyond the farthest site. Even the portion of thin volume within that radius challenges a published estimate from separate layers.

Compare the same physical threshold, keeping the [mapped unit](../eruptions/README.md) in view. Deposit scale, the choice of layers and whether the survey missed a lobe can all affect the result. A large share alone diagnoses neither bias nor error. Light grey shows the rest of the map volume, including thick material outside the survey.

**What if the map thins exponentially beyond the selected contours?** In the [18 December comparison](novarupta-1912/EXPONENTIAL.md), 33 of 34 targets with both estimates have less volume in beds below 1 cm under the exponential. The Millennium Eruption is the exception. The charts above use the direct integral throughout. A [test at distant stations](distal-tails/README.md) compares both methods on training maps fitted without those stations. It shows why the effect on local predictions can differ from the effect on total volume.

## What to check in the field

A long downwind survey can reach the distal tail and still miss most of the deposit across wind. At [Mount St. Helens](../eruptions/mount-st-helens-1980/README.md), compare how far the survey extends east with the coverage of the western flank. At [Enco](../eruptions/mocho-enco/README.md), the western gap and the short overall reach both matter. At [Pinatubo](../eruptions/pinatubo-1991-layer-c/README.md), a large offshore survey still leaves a gap near the vent.

The hull is a generous description of survey extent. It can bridge seas, inaccessible slopes and large gaps between transects. Crossing it says nothing about whether a field is correct. A single distant observation can reduce the fraction outside the hull even when its thickness is poorly constrained. Compare the hull of all accepted sites with the smaller hull of measured beds in the CSV. A large difference identifies cases where the spatial extent depends on bounds.

## Quantities and limitations

- All volumes use centimetres of bulk fallout over square kilometres, converted to km³ by multiplying by $10^{-5}$. Every fraction uses the integral over the complete published median grid as its denominator. No footprint is used for conditioning, clipping the deposit or computing a confidence interval.
- Positions are in the same vent-centred Lambert azimuthal equal-area chart as the field, with its two axis scales removed. Radius is in kilometres in that disk. It differs from geodesic distance, particularly for distant marine records. Neither the vent nor an assumed zero is added to the hull.
- Repeated coordinates count once for geometry. The all-site hull uses every admitted position. The measured hull excludes upper limits, intervals and minima fitted as points. Fewer than three noncollinear positions enclose zero area. All masks use the **same** fitted field.
- `inside_nearest` measures the central gap. It can overlap the hull when field sites surround the vent. `beyond_farthest` is a subset of `outside_hull`. The CSV also reports the two hull areas, unique positions, radii and quadrature checks. These masks need not correspond to mapped contour lines.
- `area_ge_1cm_km2` is the whole area at or above 1 cm, including detached portions. `thin_km3` integrates only where the bed is strictly thinner. The three parts are `thin_inside_hull_km3`, `thin_between_km3` outside the hull through the farthest site radius, and `thin_beyond_farthest_km3`. Use `thin_fraction` and `thin_beyond_farthest_fraction` for the two columns at right.

## Calculation and replay

The [calculation](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/survey_extent.py) verifies the input and median-grid hashes against the map receipt. It interpolates log thickness bilinearly in radius and bearing. On each ray the half-planes defining a hull give a lower and an upper radius, allowing an empty interval or a hull that excludes the vent. It integrates $r\exp(a+br)$ analytically between radial knots and at clipped endpoints, including the flat-slope limit.

Angular Gauss–Legendre quadrature splits at both map bearings and hull vertices. It refines from order 3 to 6, 12, 24 or 48 until each volume changes by less than $10^{-5}$ of the total and both hull areas agree with the polygon calculation to that relative tolerance. The total must independently agree with the published map integral within $10^{-5}$ relative.

For the thin partition split sectors additionally where a radial knot crosses 1 cm. Clip each radial interval at the log-thickness crossing before accumulating a volume along the ray. Intersect that cumulative integral with the all-site hull and farthest radius. The same refinement orders and volume tolerance apply to the thin volume and its three parts. Require area change below $10^{-5}$ times the larger of the footprint and 1 km². See `thin_order` and `thin_max_change_fraction` for the final angular order and largest volume change as a fraction of total. Use `--write` to refresh both charts and the table after a release change.

```sh
python -m benchmarks.wrapped_angular.survey_extent --verify --cross-check
```

The optional cross-check integrates with two independent scrambled Sobol sequences of 524,288 points each, sampling uniformly in bearing and log of one plus radius in kilometres and restoring the area weights. It interpolates in the original map coordinates and tests polygon membership using GEOS. Each volume difference, including each of the three parts below 1 cm, must be within 0.2% of the total map volume. The purpose is to check the spatial calculation, separate from evaluating the fit against held-out observations.
