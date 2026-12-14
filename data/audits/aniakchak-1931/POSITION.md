# Aniakchak 1931 · station and source coordinates

[Field audit](README.md) · [Raw register](../../sources/aniakchak-1931-t1/sections.csv) · [Adopted positions and reasons](positions.csv) · [Figure marks](../../sources/aniakchak-1931-t1/marks.csv) · [Vent checks](vent.json) · [Pre-fit comparisons](PROTOCOL.md)

Use the surviving Appendix A coordinates wherever possible. Of 93 located entries, 86 use the printed angles directly. Four have a one-degree repair, two need a position component from Fig. 10 and one has a separate datum. Only three fitted T1 sites change from the literal register. The eight decimal places in the machine-readable files support reproducible calculations. The effective positional uncertainty can reach hundreds of metres and the underlying source has larger outright errors. Distances below are ellipsoidal on WGS84.

## What needed repair

| Site | Problem | Evidence and choice |
| --- | --- | --- |
| 47, 48, 49 | Latitude begins with 56°. | Add one degree while retaining each fractional part. Fig. A-1 places all three north of 57°. Fig. 10 checks 47. Fig. 11 checks 48 and 49. Only 47 contributes a T1 depth. |
| 50 | Longitude −158.94856° is west of the traverse. | Add one degree, giving −157.94856°. Fig. A-1 and the independent survey itinerary agree. There was no tephra at this station. The source gives no quantitative threshold. |
| 52 | The longitude repeats 51. | Keep 56.86078° N and recover longitude −157.97044617° from Fig. 10. This moves the position 3,687 m east. The map estimate of latitude differs from the printed value by less than 1 m. |
| 66 | Both angles and the 597 m elevation repeat 63. | Fig. A-1 identifies an eastern station. The Fig. 10 estimate is −158.05081574°, 56.95512140°, about 12,459 m from the duplicate position. Independent graticules on Fig. 11 and A-1 place the site 42 and 145 m from this estimate. Retain the copied elevation in the source only. |
| 41-BB | A coordinate pair from another recorder. | PP1810 B1 supports a NAD27 transformation for this record, which has no identified T1. Keep the original pair and the 152 m shift visible. |

The Fig. 12 symbol carrying 6.8 cm falls near the corrected 52 position. It is a T2 depth matching the log at 53. The [T2 review](T2.md) keeps that conflict separate. Using the T2 mark to relocate T1 would count the apparent agreement with the chosen site twice.

## Compare map and register

The [registration code](../../../benchmarks/aniakchak_1931_geodesy.py) fits separate affine planes for longitude and latitude from their own [graticule ticks](../../sources/aniakchak-1931-t1/ticks.csv) on each plate. A tick constrains one component. Fit by ordinary least squares on centred native pixel positions. Figs. A-2a and A-2b are enlarged diagrams without independent tick controls. Use their labels for site identity only.

| Figure | Ticks | Approximate metres per pixel | Direct checks | Median discrepancy (m) | Worst station and discrepancy (m) |
| --- | ---: | ---: | ---: | ---: | --- |
| 10 | 16 | 7.6 | 45 | 49.9 | 39 · 333.8 |
| 11 | 8 | 7.8 | 40 | 25.0 | 38 · 108.0 |
| 12 | 18 | 34.8 | 4 | 293.0 | NA02-8 · 379.3 |
| A-1 | 18 | 34.9 | 13 | 275.8 | NA02-10 · 711.9 |
| A-2 | 12 | 4.0 | 43 | 29.0 | 39 · 134.8 |

[Coefficients and ranges](registration.csv), [one-axis tick residuals](tick-residuals.csv) and [two-coordinate station discrepancies](map-comparison.csv) preserve different checks. The last excludes degree errors, recovered locations, 41-BB, a disputed T2 assignment and a mark without a register match from the **direct** comparison. The plots share field positions and cartographic decisions. Measuring several versions cannot make each an independent survey. At 39, Fig. 11 agrees within 9.9 m while the other two disagree by 135 and 334 m. Keep the register. The closest two [accepted positions](nearby.csv), 11 and 12, have distinct logs just 91.7 m apart. Retain both while recognizing the spatial dependence.

### Recover longitude at 52 and both angles at 66

The Fig. 10 tick solution gives discrepancies of 122 m at 51 and 210 m at 53. Test a second calibration using field positions whose IDs can be matched to the plotted marks. Exclude 47, 52, 66 and 41-BB throughout, along with the less certain merged marks 23–25 and 27 and the crater-wall mark at 38. This leaves [40 anchors](field-registration.json). Use the same two affine planes, with a shared weight for each two-dimensional residual of length `d` in local metres. Iterate weighted least squares with `min(1, 55/d)`, starting with equal weights. For this weighting step only, convert one degree to 61,000 m east or 111,400 m north. Use ellipsoidal distances for the score. The transition of 55 m is approximately seven source pixels. The drawing, its offsets and the alternative corrections had been inspected before this comparison.

[Errors by site and holdout](registration-tests.csv) give the medians below in metres. Refit the station-based planes for each omission. For geographic blocks, recursively split the longest pixel extent at the median twice. The independent tick solution uses no register coordinates. It is constant for a given site across splits.

| Evaluation | Positions assessed | Graticule only | Ordinary field fit | Robust field fit |
| --- | ---: | ---: | ---: | ---: |
| Fitted controls | 40 | 46.15 | 24.70 | 21.71 |
| One control omitted | 40 | 46.15 | 26.47 | 22.79 |
| Ten controls omitted together | 40 | 46.15 | 45.18 | 25.86 |
| 51 and 53 omitted together | 2 | 166.10 | 83.92 | 62.44 |
| Exploratory geographic blocks including the five less certain marks | 45 | 49.87 | 40.24 | 26.20 |

The robust solution performs best by median discrepancy, including near the eastern end. Its largest blocked error is still **298 m**. All three repaired T1 positions lie outside the anchor hull. A small omission shift cannot rule out a shared map distortion. The [stability checks](registration-stability.csv) give maximum shifts of 38, 44 and 50 m for the 47, 52 and 66 plane estimates when withholding an entire geographic block. Changing the threshold to 30 or 110 m changes these estimates by at most 17 m. Site 47 uses its corrected register pair regardless. At 52 use only the estimate of longitude. At 66 use both estimates. The registered `ticks` scenario instead uses −157.96789458° for the 52 longitude and −158.05073096°, 56.95610969° at 66. The `omit-repairs` scenario removes all three fitted sites with repairs.

## Check the traverse in another archive

Browne and colleagues' [PR126](https://doi.org/10.14509/30839) lists a dated [survey trajectory](../../sources/aniakchak-1931-t1/checks/pr126-survey.csv). The 13 July 2002 traverse in Appendix B contains positions matching the geographic sequence of Nicholson 46 through 53. Station 023 is geographically separate. The geographic match is a hypothesis about common **stops**, without assuming shared pits or identical deposit measurements. The control points did not enter the calibration. The [comparison with every PR126 location](pr126-positions.csv) also lists each nearest register position without forcing a join.

| Nicholson station | 46 | 47 | 48 | 49 | 50 | 51 | 52 | 53 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 02ANBLB suffix | 021 | 022 | 024 | 025 | 026 | 027 | 028 | 029 |
| Separation at adopted position (m) | 167 | 139 | 406 | 91 | 21 | 317 | 40 | 4 |

The printed 52 longitude places it 3,647 m from 028. The repaired longitude shortens that to 40 m. The next stop lies 4 m from 53. On 14 July, 030 and 032 lie 4.6 and 2.9 m from NA02-7 and NA02-8. On 15 July, Appendix A station 078 has the same coordinates as site 82. This supports the order and gross position. Differences up to 406 m and likely shared logistics limit the precision and independence of this check. No counterpart of comparable quality was identified for 66.

## Competing datum evidence

* [USGS PP1810](https://doi.org/10.3133/pp1810) Table B1 labels its sample positions NAD83. In the [sample comparison](pp1810-positions.csv), 27 of 28 RNANI rows agree with the printed Appendix A angles after rounding to five decimals. These are 23 of 24 distinct positions. RNANI-77 corresponds to a specimen at 73. The exception is RNANI-36A at 15.4 m, where site 36 repeats the longitude of 35. Site 36 has no T1 section. At 41-BB, ANI-41-01a and b instead agree to 1.27 m after the [Alaska NAD27 conversion](../../../benchmarks/spurr_1992_geodesy.py) versus 151 m directly. Its source figure placements remain closer to the untransformed pair. Datum correction here is tentative.
* The [MP164](https://doi.org/10.14509/29847) archive gives substantial counterevidence. Among [82 station groups](mp164-positions.csv), 71 match a register identity. **65 of those 71** agree within 5 m if the literal thesis positions are treated as NAD27 and converted to NAD83. This same operation also reproduces obvious transcription errors at 47–49, 52 and 66. Other discrepancies include a degree error at NA02-7 and about 1 km at 63. Nine live AVO sample map points match the archived coordinates to the displayed precision, including the gross errors. That pattern is consistent with processing a secondary copy. A matching sample name or website cannot settle the field datum.
* As an external terrain check, sample USGS 3DEP one-arc-second NAD83 grids bilinearly at cell centres with the pixel-is-area convention. Compare the NAVD88 elevations at both candidate positions with each field value. Of [80 distinct direct comparisons](elevation-summary.csv), 54 have smaller absolute residuals at the unshifted site. Median absolute residuals are 7.90 m direct and 20.15 m transformed. In the **34** direct T1 comparisons the split is **17 to 17**, medians 10.30 and 17.25 m. The [individual residuals](elevation-differences.csv) matter. The 73 cm T1 station 64 has a field elevation of 385 m against modern terrain at 686.5 or 667.9 m. The mapped horizontal positions are within 73.4, 47.3 and 25.6 m on Figs. 10, 11 and A-2. Keep the register pair, flag the elevation and test omission. Slope, vertical datum, field accuracy and changing landforms preclude a precise horizontal fix from elevations.

We treat the directly retained angles as modern geographic positions. At the precision of these maps WGS84 and NAD83 are effectively coincident. The `all-nad27` comparison shifts **both** the sites and the inferred vent. A common displacement of about 150 m barely changes their relative geometry. Small model effects would leave the absolute datum unresolved. A contemporary GPS log with datum metadata would outweigh these indirect checks.

## Reconstruct the source before fitting thickness

[Fig. 21](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci#page=58) gives four [bearings and distances](../../sources/aniakchak-1931-t1/vent-rays.csv). For each, solve the WGS84 direct problem backwards for an origin consistent with the station, initial azimuth clockwise from north and printed distance. This preserves the small difference between forward and reverse azimuths. Adopt the median of the four longitude estimates and the median of the four latitude estimates, **−158.21179797°, 56.90548045°**. The result is a working Main Crater reference. The printed distances are rounded and the opening vent could differ from a later crater reference.

| Site | Printed bearing and distance | From adopted origin | Separation of inferred origins (m) |
| --- | --- | --- | ---: |
| 16 | 60°, 1.1 km | 64.17°, 1.355 km | 269.9 |
| 45 | 2°, 3.1 km | 1.45°, 3.059 km | 50.8 |
| 64 | 353°, 5.8 km | 353.17°, 5.715 km | 86.3 |
| 65 | 349°, 10.3 km | 348.92°, 10.370 km | 71.0 |

The short ray at 16 disagrees by more than simple rounding to a tenth of a kilometre would explain. Preserve that origin as a challenge. As another check, use the midranges of longitude and latitude across the [rim symbols](../../sources/aniakchak-1931-t1/rim.csv) so that a dense sequence of dashes on one sector does not receive extra weight. Offsets from the adopted position are 125 m (Fig. 10), 205 m (Fig. 11) and 203 m (Fig. A-2). The main drawings share source information.

In [3DEP](../../sources/aniakchak-1931-t1/checks/crater-basin.csv), examine a window of 83 rows by 149 columns centred on the nearest pixel to the adopted origin. At 5 m levels from 480 through 600 m label the connected component below or at that elevation containing the centre. Compare four- and eight-neighbour connectivity. Reject components reaching the window edge. The enclosed components at 505–575 m have centroids 115–166 m away. At 550 m the four-neighbour component has 803 cells and centroid −158.21322385°, 56.90434257°. This terrain check is conditioned on the search centre and the subsequent evolution of Main Crater.

The [AVO position](https://avo.alaska.edu/volcano/aniakchak) lies 174 m away. The [Smithsonian GVP position](https://volcano.si.edu/volcano.cfm?vn=312090) is a generic volcano location 3.81 km away. The [geometry comparison](plan.csv) shows that using GVP would increase the largest unsampled bearing gap from 53° to 134° and disable local direction in the fitted model. Keep the same-origin polar control. The vent contrast has to separate the change in effective model from the change in geographic position. Neither a preferred map shape nor a familiar volume can determine where the opening occurred.
