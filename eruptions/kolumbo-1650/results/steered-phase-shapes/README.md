# Kolumbo, 1650 CE

**Steered Phase Shapes** · 12 accepted observations · 1650 CE · Primary fallout from all September–December explosions in undivided marine ash beds

**4.23 km³ of bulk fallout** includes 1.344 km³ inside the 1.41 cm isopach and 2.886 km³ (68.2%) in the segmented exponential tail. The sparse-brackets screen retains 10 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 3.588 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 4.23 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 3.997 km³. The pointwise 25th and 75th percentile surfaces integrate to 1.228 and 34.12 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Sparse training data required radial predictions in 1 held-out fold. Limited contour support (sparse-brackets). More than half of the estimate depends on extrapolation. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 11 | 1.776 | 91.7% | 1 | 3.323 | 2.195 |
| Quadrants | 11 | 1.649 | 100.0% | 1 | 2.016 | 1.018 |
| Outer distance band | 3 | 2.107 | 100.0% | 0 | — | 1.842 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 122.4° clockwise from 108.7°. It accounts for **0.327 km³ (7.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 305 km | 42.5° | 1/11 | 0/1 | 0 | 0 |
| 2 | 177 km | 42.0° | 1/9 | 0/1 | 1 | 0 |
| 4 | 55.4 km | 42.0° | 1/4 | 0/1 | 2 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
