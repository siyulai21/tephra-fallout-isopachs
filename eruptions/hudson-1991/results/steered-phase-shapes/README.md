# Cerro Hudson eruption

**Steered Phase Shapes** · 129 accepted observations · 8–15 August 1991 · Both August falls · 27 minima, four ranges and 98 measured beds

**2.82 km³ of bulk fallout** includes 1.876 km³ inside the 1.68 cm isopach and 0.9439 km³ (33.5%) in the exponential tail. The quarter-perimeter screen retains 20 ranks. The outermost 9 determine the slope. Limiting that fit to one doubling gives 3.215 km³. The whole-Earth median map integrates directly to 6.724 km³. The pointwise 25th and 75th percentile surfaces integrate to 2.716 and 26.25 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Sparse training data required radial predictions in 1 held-out fold. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 98 | 0.582 | 96.0% | 27 | 1.406 | 0.343 |
| Quadrants | 98 | 3.296 | 55.1% | 27 | 2.245 | 3.280 |
| Outer distance band | 25 | 1.004 | 76.0% | 5 | 1.273 | 0.438 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 204.9° clockwise from 169.1°. It accounts for **0.198 km³ (2.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 312 km | 132.0° | 0/96 | 1/21 | 1 | 1 |
| 4 | 169 km | 132.5° | 0/87 | 0/18 | 8 | 1 |
| 8 | 114 km | 132.5° | 41/41 | 3/12 | 0 | 1 |
| 16 | 82.3 km | 133.0° | 1/1 | 0/8 | 0 | 1 |
| 32 | 58.1 km | 133.0° | — | 0/7 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
