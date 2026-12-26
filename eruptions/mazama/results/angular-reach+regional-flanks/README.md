# Mazama

**Angular Reach + gap and flank thinning** · 339 accepted observations · 7,682–7,584 cal yr BP · Climactic airfall · 339 sites including eleven Glacier National Park profiles

The whole-Earth median map integrates to **99.53 km³**. The pointwise 25th and 75th percentile surfaces integrate to 68.06 and 150 km³. These describe local uncertainty. The model supplies no joint volume interval.

**Check before use.** The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 53 | 1.970 | 87.0% | 131 | 0.649 |
| Quadrants | 53 | 2.379 | 77.6% | 131 | 1.227 |
| Outer distance band | 21 | 1.679 | 90.5% | 1 | 0.203 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 11/11 | 11 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 63.2° clockwise from 164.6°. It accounts for **1.86 km³ (1.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.43e+03 km | 40.5° | 5/44 | 0/131 | 6 | 4 |
| 2 | 1.15e+03 km | 39.0° | 13/37 | 0/129 | 1 | 10 |
| 4 | 862 km | 37.5° | 12/25 | 1/123 | 4 | 8 |
| 8 | 584 km | 37.5° | 11/19 | 0/122 | 1 | 5 |
| 16 | 334 km | 36.0° | 6/11 | 1/119 | 1 | 7 |
| 32 | 133 km | 37.5° | 2/5 | 8/112 | 0 | 2 |
| 64 | 74.8 km | 39.0° | 2/3 | 25/80 | 0 | 1 |
| 128 | 48.2 km | 40.5° | 2/2 | 21/35 | 0 | 0 |
| 256 | 31.1 km | 42.0° | — | 7/14 | 0 | 0 |
| 512 | 18.4 km | 42.0° | — | 0/4 | 0 | 0 |
| 1024 | 4.39 km | 30.0° | — | 1/3 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
