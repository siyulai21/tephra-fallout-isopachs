# Mazama

**Steered Phase Shapes** · 380 accepted observations · 7,682–7,584 cal yr BP · Climactic airfall including qualified limits from Oregon soil profiles

**109.7 km³ of bulk fallout** includes 74.91 km³ inside the 1.19 cm isopach and 34.76 km³ (31.7%) in the segmented exponential tail. The quarter-perimeter screen retains 37 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 102.7 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 109.7 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 123.3 km³. The pointwise 25th and 75th percentile surfaces integrate to 73.67 and 232 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 53 | 1.792 | 88.5% | 133 | 0.705 | 1.206 |
| Quadrants | 53 | 1.961 | 94.3% | 133 | 1.148 | 1.620 |
| Outer distance band | 22 | 1.505 | 95.5% | 2 | 0.386 | 0.997 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 11/11 | 11 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 63.2° clockwise from 164.6°. It accounts for **2.53 km³ (2.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.8e+03 km | 35.0° | 1/44 | 0/133 | 8 | 4 |
| 2 | 1.34e+03 km | 35.0° | 9/37 | 0/131 | 1 | 3 |
| 4 | 938 km | 35.0° | 11/25 | 1/124 | 3 | 9 |
| 8 | 587 km | 35.5° | 12/19 | 0/122 | 1 | 5 |
| 16 | 209 km | 38.0° | 6/11 | 1/119 | 1 | 7 |
| 32 | 124 km | 38.0° | 2/5 | 8/112 | 0 | 2 |
| 64 | 87.1 km | 37.0° | 1/3 | 10/80 | 0 | 1 |
| 128 | 61.9 km | 35.5° | 2/2 | 6/35 | 0 | 0 |
| 256 | 41.7 km | 34.5° | — | 3/14 | 0 | 0 |
| 512 | 24 km | 33.5° | — | 1/4 | 0 | 0 |
| 1024 | 8.39 km | 33.0° | — | 1/3 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
