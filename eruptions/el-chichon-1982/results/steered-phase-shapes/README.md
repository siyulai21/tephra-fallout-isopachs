> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/el-chichon-1982/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# El Chichón eruption

**Steered Phase Shapes** · 118 accepted observations · 29 March–4 April 1982 UTC · Preserved A, B and C fallout · 116 minima, one range and one distal bed

**0.1675 km³ of bulk fallout** includes 0.1071 km³ inside the 0.25 cm isopach and 0.06047 km³ (36.1%) in the segmented exponential tail. The quarter-perimeter screen retains 19 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.1587 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.1675 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 0.5535 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.1943 and 3.209 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Reported minima establish spatial support for this fit. Their full bed thicknesses are unknown. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#el-chichon-1982) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 1 | 1.640 | 100.0% | 116 | 0.843 | 1.173 |
| Quadrants | 1 | 1.778 | 100.0% | 116 | 0.985 | 1.052 |
| Outer distance band | 1 | 2.214 | 100.0% | 29 | 1.326 | 1.632 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 35.5° clockwise from 305.3°. It accounts for **0.00381 km³ (2.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 80.2 km | 94.0° | — | 2/109 | 0 | 0 |
| 1 | 51.9 km | 94.5° | — | 1/102 | 0 | 0 |
| 2 | 27.8 km | 96.0° | — | 6/86 | 0 | 1 |
| 4 | 10.5 km | 102.5° | — | 8/60 | 0 | 1 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/el-chichon-1982/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/el-chichon-1982/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
