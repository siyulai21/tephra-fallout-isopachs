# Lower Pumice 2, Santorini

**Steered Phase Shapes** · 19 accepted observations · 176.7 ± 0.6 ka · LP2-A precursor and Plinian falls, with marine V-1 ash

**1.991 km³ of bulk fallout** includes 1.129 km³ inside the 38.1 cm isopach and 0.8627 km³ (43.3%) in the segmented exponential tail. The extended-perimeter screen retains 20 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 1.951 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 1.991 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 19.42 km³. The pointwise 25th and 75th percentile surfaces integrate to 6.562 and 93.67 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 18 | 1.781 | 87.5% | 1 | 3.590 | 1.194 |
| Quadrants | 18 | 2.143 | 75.0% | 1 | 3.725 | 1.201 |
| Outer distance band | 5 | 1.904 | 100.0% | 0 | — | 1.833 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 140.8° clockwise from 206.3°. It accounts for **0.0442 km³ (2.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 56.6 km | 89.5° | 0/17 | 0/1 | 0 | 0 |
| 32 | 42.8 km | 88.5° | 1/16 | 0/1 | 0 | 0 |
| 64 | 26 km | 85.5° | 1/11 | 0/1 | 1 | 0 |
| 128 | 16.6 km | 82.5° | 0/8 | 0/1 | 0 | 0 |
| 256 | 10.6 km | 79.5° | 0/6 | 0/1 | 0 | 0 |
| 512 | 6.35 km | 77.5° | 0/4 | 0/1 | 1 | 0 |
| 1024 | 3.59 km | 76.5° | 0/2 | 0/1 | 1 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
