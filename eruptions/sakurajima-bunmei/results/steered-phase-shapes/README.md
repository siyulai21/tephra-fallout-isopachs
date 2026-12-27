# Sakurajima Bunmei (1471–1476), P3 airfall

**Steered Phase Shapes** · 119 accepted observations · 1471–1476 CE · P3 fallout at 119 sites including four excavations in Sōo

**0.6851 km³ of bulk fallout** includes 0.5081 km³ inside the 3.36 cm isopach and 0.177 km³ (25.8%) in the segmented exponential tail. The extended-perimeter screen retains 28 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.6621 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.6851 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 1.507 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.6528 and 4.529 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 106 | 1.724 | 88.1% | 3 | 1.187 | 1.280 |
| Quadrants | 106 | 2.048 | 88.5% | 3 | 0.620 | 1.636 |
| Outer distance band | 25 | 1.202 | 100.0% | 0 | — | 0.611 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 182.1° clockwise from 117.9°. It accounts for **0.0432 km³ (6.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 62.5 km | 81.5° | 1/102 | 0/2 | 1 | 0 |
| 8 | 41.1 km | 75.5° | 9/91 | 0/2 | 9 | 0 |
| 16 | 28.3 km | 68.0° | 9/68 | 0/2 | 8 | 1 |
| 32 | 19.9 km | 61.5° | 13/43 | 0/2 | 6 | 2 |
| 64 | 13.2 km | 53.0° | 2/22 | 0/2 | 2 | 0 |
| 128 | 8.14 km | 36.0° | 1/17 | 0/1 | 5 | 0 |
| 256 | 4.65 km | 11.0° | 3/12 | — | 4 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
