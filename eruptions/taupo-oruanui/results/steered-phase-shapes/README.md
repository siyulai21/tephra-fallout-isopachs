# Taupō Ōruanui

**Steered Phase Shapes** · 61 accepted observations · c. 25.6 cal ka BP · Ōruanui fall units 1–10 and undivided Kawakawa Tephra

**197.9 km³ of bulk fallout** includes 116.8 km³ inside the 3.36 cm isopach and 81.11 km³ (41.0%) in the segmented exponential tail. The quarter-perimeter screen retains 16 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 181.6 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 197.9 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 405.5 km³. The pointwise 25th and 75th percentile surfaces integrate to 179.8 and 1279 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 37 | 1.670 | 94.6% | 21 | 0.840 | 0.974 |
| Quadrants | 37 | 1.583 | 98.2% | 21 | 0.849 | 0.916 |
| Outer distance band | 15 | 1.493 | 100.0% | 1 | 0.270 | 0.857 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 43.5° clockwise from 291.1°. It accounts for **3.61 km³ (1.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1.38e+03 km | 131.0° | 0/36 | 0/20 | 1 | 0 |
| 4 | 1.04e+03 km | 125.5° | 5/26 | 0/19 | 6 | 0 |
| 8 | 672 km | 115.5° | 8/16 | 0/16 | 5 | 0 |
| 16 | 368 km | 99.0° | 5/11 | 1/16 | 2 | 0 |
| 32 | 193 km | 85.0° | 3/5 | 1/11 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
