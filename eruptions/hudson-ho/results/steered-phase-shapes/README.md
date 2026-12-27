# Hudson, Ho

**Steered Phase Shapes** · 9 accepted observations · 17.37 ± 0.07 cal ka BP · Whole primary Ho fallout recorded in lake cores east and northeast of Hudson

**15.9 km³ of bulk fallout** includes 14.16 km³ inside the 2.38 cm isopach and 1.732 km³ (10.9%) in the segmented exponential tail. The sparse-brackets screen retains 19 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 15.57 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 15.9 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 17.1 km³. The pointwise 25th and 75th percentile surfaces integrate to 7.889 and 46.66 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Sparse training data required radial predictions in 5 held-out folds. Limited contour support (sparse-brackets). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 9 | 1.321 | 100.0% | 0 | — | 0.458 |
| Quadrants | No eligible split | — | — | — | — | — |
| Outer distance band | 3 | 1.579 | 100.0% | 0 | — | 0.905 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 315.0° clockwise from 86.3°. It accounts for **6.67 km³ (42.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 471 km | 79.5° | 0/9 | — | 0 | 0 |
| 4 | 388 km | 79.5° | 0/8 | — | 0 | 0 |
| 8 | 313 km | 79.5° | 0/8 | — | 0 | 0 |
| 16 | 242 km | 79.5° | 0/8 | — | 0 | 0 |
| 32 | 168 km | 79.5° | 0/7 | — | 1 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
