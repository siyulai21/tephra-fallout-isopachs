# YTT

**Steered Phase Shapes** · 109 accepted observations · 73.88 ± 0.32 ka · Primary YTT airfall

**1450 km³ of bulk fallout** includes 1336 km³ inside the 0.5 cm isopach and 114.1 km³ (7.9%) in the segmented exponential tail. The extended-perimeter screen retains 22 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 1436 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 1450 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 1541 km³. The pointwise 25th and 75th percentile surfaces integrate to 953 and 2631 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 69 | 1.775 | 93.1% | 3 | 1.765 | 1.346 |
| Quadrants | 69 | 2.226 | 95.7% | 3 | 1.716 | 2.242 |
| Outer distance band | 7 | 1.897 | 85.7% | 0 | — | 1.226 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 68.0° clockwise from 81.9°. It accounts for **172 km³ (11.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 4.11e+03 km | 324.5° | 0/67 | 0/3 | 0 | 1 |
| 1 | 3.52e+03 km | 322.0° | 0/67 | 0/3 | 0 | 1 |
| 2 | 2.99e+03 km | 320.0° | 4/66 | 0/3 | 1 | 3 |
| 4 | 2.48e+03 km | 317.5° | 10/52 | 0/3 | 8 | 4 |
| 8 | 1.92e+03 km | 314.0° | 15/33 | 0/2 | 8 | 2 |
| 16 | 1.16e+03 km | 306.5° | 6/11 | 0/2 | 2 | 2 |
| 32 | 224 km | 304.5° | 1/1 | 1/2 | 0 | 1 |
| 64 | 114 km | 306.0° | — | 0/1 | 0 | 0 |
| 128 | 56 km | 307.5° | — | 0/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
