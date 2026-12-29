# Makushin Valley

**Steered Phase Shapes** · 34 accepted observations · c. 9,040 cal yr BP · Makushin Valley lower and upper fall packages through terminal ash, including airborne co-ignimbrite ash

**1.199 km³ of bulk fallout** includes 0.9451 km³ inside the 5.66 cm isopach and 0.2537 km³ (21.2%) in the segmented exponential tail. The extended-perimeter screen retains 18 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 1.152 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 1.199 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 2.487 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.7885 and 11.35 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Sparse training data required radial predictions in 1 held-out fold. Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#makushin-valley) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 9 | 1.270 | 100.0% | 23 | 1.009 | 0.651 |
| Quadrants | 9 | 1.772 | 100.0% | 23 | 1.734 | 1.330 |
| Outer distance band | 4 | 1.805 | 100.0% | 5 | 1.049 | 1.281 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 191.6° clockwise from 99.8°. It accounts for **0.0385 km³ (3.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 147 km | 35.0° | 1/9 | 1/23 | 0 | 0 |
| 2 | 123 km | 34.5° | 2/9 | 3/22 | 0 | 0 |
| 4 | 102 km | 34.5° | 2/7 | 0/17 | 1 | 0 |
| 8 | 80.2 km | 34.5° | 0/5 | 0/16 | 0 | 0 |
| 16 | 60.8 km | 34.5° | 0/4 | 0/14 | 0 | 0 |
| 32 | 43.3 km | 34.0° | 1/3 | 0/12 | 0 | 2 |
| 64 | 25.7 km | 33.0° | 1/2 | 3/10 | 0 | 1 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
