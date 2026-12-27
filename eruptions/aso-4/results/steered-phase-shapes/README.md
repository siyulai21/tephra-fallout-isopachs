# Aso-4

**Steered Phase Shapes** · 122 accepted observations · 86.4 ± 1.1 ka · Aso-4 fallout including opening 4X pumice and the relocated Lake Biwa BT22 core · 122 sites

**625.9 km³ of bulk fallout** includes 280.5 km³ inside the 2.38 cm isopach and 345.4 km³ (55.2%) in the segmented exponential tail. The quarter-perimeter screen retains 19 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 635.6 km³. The whole-Earth median map integrates directly to 500.3 km³. The pointwise 25th and 75th percentile surfaces integrate to 299.2 and 999.9 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Sparse training data required radial predictions in 1 held-out fold. More than half of the estimate depends on extrapolation. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 89 | 1.611 | 91.6% | 6 | 1.481 | 1.156 |
| Quadrants | 89 | 1.862 | 100.0% | 6 | 0.865 | 1.705 |
| Outer distance band | 26 | 2.157 | 73.1% | 1 | 3.665 | 1.030 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 104.4° clockwise from 235.2°. It accounts for **23.1 km³ (4.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 3.15e+03 km | 54.0° | 2/74 | 0/6 | 15 | 3 |
| 4 | 1.39e+03 km | 64.0° | 23/46 | 2/4 | 12 | 3 |
| 8 | 763 km | 114.5° | 14/27 | 0/2 | 0 | 2 |
| 16 | 471 km | 125.0° | 5/10 | 0/2 | 0 | 0 |
| 32 | 277 km | 132.5° | 2/4 | 0/2 | 0 | 0 |
| 64 | 141 km | 147.5° | 0/1 | 0/1 | 1 | 0 |
| 128 | 42 km | 184.5° | — | 0/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
