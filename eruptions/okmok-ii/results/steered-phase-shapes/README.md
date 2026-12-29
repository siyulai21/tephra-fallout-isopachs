# Okmok II

**Steered Phase Shapes** · 34 accepted observations · 43 BCE · Primary fallout from all seven mapped units A1–A2, B1–B2 and C1–C3

**0.2779 km³ of bulk fallout** includes 0.1438 km³ inside the 4 cm isopach and 0.1341 km³ (48.3%) in the segmented exponential tail. The quarter-perimeter screen retains 8 ranks. The outermost 8 set the initial slope. A single exponential fitted over one doubling gives 0.2505 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.2779 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 1.431 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.4194 and 8.238 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#okmok-ii) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 3 | 2.161 | 100.0% | 23 | 0.900 | 1.572 |
| Quadrants | 3 | 3.453 | 33.3% | 23 | 1.352 | 2.772 |
| Outer distance band | 1 | 2.051 | 100.0% | 4 | 1.395 | 1.706 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 60.9° clockwise from 295.7°. It accounts for **0.0435 km³ (15.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 61.6 km | 123.5° | 0/3 | 1/23 | 0 | 0 |
| 2 | 46.4 km | 122.0° | 0/3 | 1/19 | 0 | 0 |
| 4 | 31.7 km | 119.5° | 1/3 | 0/12 | 0 | 0 |
| 8 | 18.2 km | 348.0° | 1/3 | 2/5 | 0 | 1 |
| 16 | 11.3 km | 340.5° | 2/2 | 2/3 | 0 | 2 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
