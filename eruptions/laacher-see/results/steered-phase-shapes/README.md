# Laacher See (ca. 13 ka), primary airfall

**Steered Phase Shapes** · 149 accepted observations · 13,006 ± 9 cal yr BP · Lower, middle and upper Laacher See Tephra airfall

**22.58 km³ of bulk fallout** includes 19.56 km³ inside the 0.297 cm isopach and 3.019 km³ (13.4%) in the segmented exponential tail. The extended-perimeter screen retains 40 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 22.2 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 22.58 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 36.38 km³. The pointwise 25th and 75th percentile surfaces integrate to 18.38 and 81.82 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). The 0.5 cm line encloses only 111/149 records. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 79 | 1.571 | 94.1% | 9 | 0.964 | 0.918 |
| Quadrants | 79 | 1.672 | 94.9% | 9 | 1.551 | 1.167 |
| Outer distance band | 15 | 1.157 | 93.3% | 0 | — | 0.654 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 10/10 | 10 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 56.1° clockwise from 311.9°. It accounts for **0.665 km³ (2.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 652 km | 61.0° | 15/67 | 0/9 | 1 | 5 |
| 1 | 483 km | 62.5° | 16/50 | 1/9 | 1 | 3 |
| 2 | 380 km | 64.0° | 15/37 | 0/8 | 1 | 0 |
| 4 | 314 km | 64.5° | 2/23 | 0/8 | 0 | 3 |
| 8 | 262 km | 64.5° | 2/19 | 0/7 | 1 | 0 |
| 16 | 216 km | 64.5° | 2/15 | 0/6 | 2 | 1 |
| 32 | 170 km | 64.0° | 1/13 | 0/6 | 1 | 1 |
| 64 | 117 km | 62.5° | 1/10 | 0/2 | 3 | 0 |
| 128 | 24.3 km | 55.0° | 1/8 | 0/2 | 1 | 0 |
| 256 | 9.81 km | 54.5° | 1/6 | 0/1 | 1 | 1 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
