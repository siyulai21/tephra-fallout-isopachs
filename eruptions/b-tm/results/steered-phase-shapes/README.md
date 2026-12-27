# B-Tm

**Steered Phase Shapes** · 154 accepted observations · 946 CE · Airfall from both phases · 154 sites including Sakaehama 1

**30.88 km³ of bulk fallout** includes 24.02 km³ inside the 0.5 cm isopach and 6.86 km³ (22.2%) in the segmented exponential tail. The quarter-perimeter screen retains 40 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 29.52 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 30.88 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 32.31 km³. The pointwise 25th and 75th percentile surfaces integrate to 21.52 and 56.5 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

![Median isopachs at three scales](deposit.png)

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 76 | 1.365 | 93.9% | 34 | 1.791 | 0.672 |
| Quadrants | 76 | 1.698 | 88.3% | 34 | 1.780 | 0.736 |
| Outer distance band | 23 | 1.149 | 95.7% | 0 | — | 0.554 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 10/10 | 10 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 113.4° clockwise from 171.5°. It accounts for **0.279 km³ (0.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.59e+03 km | 89.5° | 3/72 | 0/34 | 3 | 1 |
| 2 | 1.22e+03 km | 90.5° | 12/53 | 0/33 | 4 | 2 |
| 4 | 783 km | 93.0° | 16/36 | 1/33 | 2 | 1 |
| 8 | 276 km | 99.5° | 8/20 | 1/27 | 0 | 1 |
| 16 | 135 km | 100.0° | 1/10 | 1/24 | 0 | 3 |
| 32 | 74.5 km | 100.5° | 0/9 | 0/16 | 0 | 1 |
| 64 | 40.2 km | 100.5° | 4/6 | 9/13 | 1 | 1 |
| 128 | 20.1 km | 100.5° | 2/3 | 1/4 | 0 | 1 |
| 256 | 10.8 km | 100.5° | — | 0/3 | 1 | 0 |
| 512 | 5.11 km | 100.5° | — | 0/2 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
