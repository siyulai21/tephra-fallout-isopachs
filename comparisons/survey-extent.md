# How much fallout lies beyond the survey?

The chart partitions the volume under each median thickness map. The green area represents material inside the smallest convex polygon enclosing all accepted observations. Blue represents material outside that polygon but no farther from the vent than the most distant observation. Orange represents material beyond that radius. The two right columns give the sum of blue and orange, then orange alone.

![Survey coverage of each modeled bulk fallout volume](survey-extent.png)

[Download the volumes, fractions and checks](survey-extent.csv) · [Read the field audits and maps](../eruptions/README.md)

## What to check in the field

A long downwind survey can reach the distal tail and still miss most of the deposit across wind. At [Mount St. Helens](../eruptions/mount-st-helens-1980/README.md), compare how far the survey extends east with the coverage of the western flank. At [Enco](../eruptions/mocho-enco/README.md), the western gap and the short overall reach both matter. At [Pinatubo](../eruptions/pinatubo-1991-layer-c/README.md), a large offshore survey still leaves a gap near the vent.

The hull is a generous description of survey extent. It can bridge seas, inaccessible slopes and large gaps between transects. Crossing it says nothing about whether a field is correct. A single distant observation can reduce the fraction outside the hull even when its thickness is poorly constrained. Compare the hull of all accepted sites with the smaller hull of measured beds in the CSV. A large difference identifies cases where the spatial extent depends on bounds.

## Quantities and limitations

- All volumes use centimetres of bulk fallout over square kilometres, converted to km³ by multiplying by $10^{-5}$. Every fraction uses the integral over the complete published median grid as its denominator. No footprint is used for conditioning, clipping the deposit or computing a confidence interval.
- Positions are in the same vent-centred Lambert azimuthal equal-area chart as the field, with its two axis scales removed. Radius is in kilometres in that disk. It differs from geodesic distance, particularly for distant marine records. Neither the vent nor an assumed zero is added to the hull.
- Repeated coordinates count once for geometry. The all-site hull uses every admitted position. The measured hull excludes upper limits, intervals and minima fitted as points. Fewer than three noncollinear positions enclose zero area. All masks use the **same** fitted field.
- `inside_nearest` measures the central gap. It can overlap the hull when field sites surround the vent. `beyond_farthest` is a subset of `outside_hull`. The CSV also reports the two hull areas, unique positions, radii and quadrature checks. These masks need not correspond to mapped contour lines.

## Calculation and replay

The [calculation](../benchmarks/wrapped_angular/survey_extent.py) verifies the input and median-grid hashes against the map receipt. It interpolates log thickness bilinearly in radius and bearing. On each ray the half-planes defining a hull give a lower and an upper radius, allowing an empty interval or a hull that excludes the vent. It integrates $r\exp(a+br)$ analytically between radial knots and at clipped endpoints, including the flat-slope limit.

Angular Gauss–Legendre quadrature splits at both map bearings and hull vertices. It refines from order 3 to 6, 12, 24 or 48 until each volume changes by less than $10^{-5}$ of the total and both hull areas agree with the polygon calculation to that relative tolerance. The total must independently agree with the published map integral within $10^{-5}$ relative.

```sh
python -m benchmarks.wrapped_angular.survey_extent --verify --cross-check
```

The optional cross-check integrates with two independent scrambled Sobol sequences of 524,288 points each, sampling uniformly in bearing and log of one plus radius in kilometres and restoring the area weights. It interpolates in the original map coordinates and tests polygon membership using GEOS. Each difference must be within 0.2% of the total map volume. The purpose is to check the spatial calculation, separate from evaluating the fit against held-out observations.
