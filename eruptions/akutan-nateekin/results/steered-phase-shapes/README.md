# Akutan Nateekin

**Steered Phase Shapes** · 35 accepted observations · c. 8,700 years ago · Nateekin and correlated Reef Bight fall from basal ash through coarse beds and upper fines

**1.477 km³ of bulk fallout** includes 0.6509 km³ inside the 9.51 cm isopach and 0.8257 km³ (55.9%) in the segmented exponential tail. The limited-perimeter screen retains 6 ranks. The outermost 6 set the initial slope. A single exponential fitted over one doubling gives 1.229 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 1.477 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 1.697 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.8188 and 5.416 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Sparse training data required radial predictions in 1 held-out fold. Limited contour support (limited-perimeter). More than half of the estimate depends on extrapolation. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#akutan-nateekin) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 17 | 1.326 | 90.0% | 10 | 0.603 | 0.826 |
| Quadrants | 17 | 1.472 | 100.0% | 10 | 1.164 | 0.898 |
| Outer distance band | 3 | 0.969 | 100.0% | 2 | 0.346 | 0.615 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 163.5° clockwise from 268.6°. It accounts for **0.197 km³ (13.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 97.1 km | 221.0° | 0/16 | 0/8 | 1 | 0 |
| 8 | 66.9 km | 219.5° | 0/12 | 1/5 | 5 | 2 |
| 16 | 39.4 km | 218.0° | 4/6 | 2/3 | 1 | 3 |
| 32 | 17 km | 217.0° | 2/2 | 0/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
