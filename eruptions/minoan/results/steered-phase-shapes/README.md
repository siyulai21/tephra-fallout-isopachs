# Minoan

**Steered Phase Shapes** · 168 accepted observations · 17th–16th century BCE · Plinian and co-ignimbrite airfall

**29.6 km³ of bulk fallout** includes 22.16 km³ inside the 1 cm isopach and 7.436 km³ (25.1%) in the segmented exponential tail. The quarter-perimeter screen retains 35 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 28.23 km³. The whole-Earth median map integrates directly to 44.95 km³. The pointwise 25th and 75th percentile surfaces integrate to 23.89 and 122.3 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 89 | 1.513 | 95.5% | 63 | 1.400 | 0.850 |
| Quadrants | 89 | 1.610 | 98.8% | 63 | 1.806 | 1.012 |
| Outer distance band | 31 | 1.736 | 96.8% | 0 | — | 1.120 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 26.3° clockwise from 248.2°. It accounts for **1.03 km³ (2.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 584 km | 94.5° | 4/76 | 0/63 | 5 | 0 |
| 4 | 449 km | 92.0° | 9/63 | 0/61 | 10 | 2 |
| 8 | 326 km | 90.5° | 10/48 | 1/56 | 8 | 1 |
| 16 | 174 km | 94.5° | 13/25 | 2/54 | 9 | 1 |
| 32 | 52.3 km | 109.5° | 11/11 | 3/44 | 0 | 1 |
| 64 | 26.9 km | 109.0° | 2/2 | 1/34 | 0 | 0 |
| 128 | 14.8 km | 107.0° | 1/1 | 3/26 | 0 | 0 |
| 256 | 7.47 km | 105.5° | — | 3/14 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
