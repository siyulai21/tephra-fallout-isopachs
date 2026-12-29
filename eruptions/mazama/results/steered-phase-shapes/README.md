# Mazama

**Steered Phase Shapes** · 392 accepted observations · 7,682–7,584 cal yr BP · Climactic airfall including Oregon soils and distal cores from Washington to Alberta

**108.9 km³ of bulk fallout** includes 74.74 km³ inside the 1.19 cm isopach and 34.17 km³ (31.4%) in the segmented exponential tail. The quarter-perimeter screen retains 37 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 102 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 108.9 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 121.9 km³. The pointwise 25th and 75th percentile surfaces integrate to 73.25 and 227.2 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#mazama) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 58 | 1.727 | 90.0% | 133 | 0.672 | 1.125 |
| Quadrants | 58 | 1.942 | 95.7% | 133 | 1.077 | 1.570 |
| Outer distance band | 24 | 1.503 | 95.8% | 2 | 0.373 | 0.991 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 11/11 | 11 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 63.2° clockwise from 164.6°. It accounts for **2.38 km³ (2.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.79e+03 km | 36.0° | 1/49 | 0/133 | 8 | 4 |
| 2 | 1.34e+03 km | 36.0° | 9/42 | 0/131 | 1 | 3 |
| 4 | 949 km | 36.0° | 11/28 | 1/124 | 3 | 10 |
| 8 | 602 km | 36.0° | 13/20 | 0/122 | 2 | 8 |
| 16 | 217 km | 38.0° | 7/12 | 1/119 | 1 | 7 |
| 32 | 126 km | 38.5° | 2/5 | 8/112 | 0 | 2 |
| 64 | 87.5 km | 37.5° | 1/3 | 11/80 | 0 | 1 |
| 128 | 61.7 km | 37.0° | 2/2 | 6/35 | 0 | 0 |
| 256 | 41.4 km | 36.0° | — | 3/14 | 0 | 0 |
| 512 | 23.7 km | 36.0° | — | 1/4 | 0 | 0 |
| 1024 | 7.81 km | 35.5° | — | 1/3 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
