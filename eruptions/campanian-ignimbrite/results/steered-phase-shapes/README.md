# Campanian Ignimbrite (ca. 39.9 ka), Y-5 airfall

**Steered Phase Shapes** · 220 accepted observations · 39.85 ± 0.14 ka · Plinian and co-ignimbrite airfall (Y-5)

The whole-Earth median map integrates to **426.2 km³**. The pointwise 25th and 75th percentile surfaces integrate to 396.6 and 608.8 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use spatial deletions of the Steered Phase Shapes training fit. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 142 | 2.032 | 84.5% | 55 | 1.430 | 1.616 |
| Quadrants | 142 | 2.581 | 74.7% | 55 | 2.281 | 1.793 |
| Outer distance band | 51 | 1.563 | 94.1% | 0 | — | 1.030 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 56.4° clockwise from 263.1°. It accounts for **4.28 km³ (1.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 3.01e+03 km | 72.0° | 6/119 | 0/55 | 18 | 0 |
| 4 | 2.23e+03 km | 70.5° | 24/83 | 1/54 | 8 | 0 |
| 8 | 1.33e+03 km | 72.0° | 21/63 | 1/51 | 5 | 2 |
| 16 | 406 km | 78.0° | 13/36 | 1/44 | 5 | 3 |
| 32 | 135 km | 84.0° | 3/22 | 0/36 | 7 | 0 |
| 64 | 21.6 km | 88.5° | 14/14 | 16/19 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Four volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The three thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
