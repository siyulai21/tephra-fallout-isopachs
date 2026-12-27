# Campanian Ignimbrite (ca. 39.9 ka), Y-5 airfall

**Steered Phase Shapes** · 220 accepted observations · 39.85 ± 0.14 ka · Plinian and co-ignimbrite airfall (Y-5)

**415.4 km³ of bulk fallout** includes 279.6 km³ inside the 1.41 cm isopach and 135.8 km³ (32.7%) in the segmented exponential tail. The extended-perimeter screen retains 36 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 386 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 415.4 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 442.6 km³. The pointwise 25th and 75th percentile surfaces integrate to 237 and 1005 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 142 | 1.888 | 94.8% | 55 | 1.021 | 1.442 |
| Quadrants | 142 | 2.020 | 96.8% | 55 | 1.770 | 2.003 |
| Outer distance band | 51 | 1.600 | 96.1% | 0 | — | 0.927 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 56.4° clockwise from 263.1°. It accounts for **6.62 km³ (1.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2.81e+03 km | 71.5° | 7/119 | 0/55 | 19 | 0 |
| 4 | 1.99e+03 km | 71.0° | 17/83 | 0/54 | 10 | 0 |
| 8 | 1.23e+03 km | 72.0° | 21/63 | 1/51 | 8 | 2 |
| 16 | 372 km | 78.5° | 13/36 | 1/44 | 5 | 3 |
| 32 | 103 km | 85.0° | 4/22 | 0/36 | 5 | 0 |
| 64 | 32.5 km | 87.5° | 14/14 | 13/19 | 0 | 0 |
| 128 | 20.8 km | 88.0° | 1/1 | 3/7 | 0 | 0 |
| 256 | 14.7 km | 88.5° | — | 1/5 | 0 | 0 |
| 512 | 10.6 km | 88.5° | — | 0/4 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
