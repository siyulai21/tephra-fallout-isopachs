# Mazama

**Angular Reach + gap and flank thinning** · 328 accepted observations · 7,682–7,584 cal yr BP · Climactic airfall · 328 sites including six Mount Rainier layer O logs

The whole-Earth median map integrates to **98.2 km³**. The pointwise 25th and 75th percentile surfaces integrate to 66.8 and 148.6 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 51 | 1.854 | 88.7% | 131 | 0.666 |
| Quadrants | 51 | 2.337 | 78.3% | 131 | 1.223 |
| Outer distance band | 20 | 1.507 | 95.0% | 2 | 0.554 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 11/11 | 11 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 63.2° clockwise from 164.6°. It accounts for **1.93 km³ (2.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.41e+03 km | 40.5° | 5/42 | 0/131 | 6 | 4 |
| 2 | 1.13e+03 km | 39.0° | 13/35 | 0/129 | 1 | 10 |
| 4 | 844 km | 37.5° | 10/23 | 1/123 | 4 | 8 |
| 8 | 569 km | 37.5° | 9/17 | 0/122 | 1 | 6 |
| 16 | 326 km | 36.0° | 5/10 | 1/119 | 1 | 7 |
| 32 | 132 km | 39.0° | 1/4 | 8/112 | 0 | 2 |
| 64 | 74.5 km | 40.5° | 1/3 | 25/80 | 0 | 1 |
| 128 | 47.9 km | 40.5° | 2/2 | 21/35 | 0 | 0 |
| 256 | 30.9 km | 42.0° | — | 7/14 | 0 | 0 |
| 512 | 18.1 km | 42.0° | — | 0/4 | 0 | 0 |
| 1024 | 4.25 km | 30.0° | — | 1/3 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
