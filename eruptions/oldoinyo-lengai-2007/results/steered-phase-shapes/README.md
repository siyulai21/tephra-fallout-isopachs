> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/oldoinyo-lengai-2007/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Oldoinyo Lengai, 2007–08

**Steered Phase Shapes** · 172 accepted observations · 2007–08 CE · Cumulative ash and lapilli fall across all explosive phases

**0.02087 km³ of bulk fallout** includes 0.009076 km³ inside the 2 cm isopach and 0.01179 km³ (56.5%) in the segmented exponential tail. The quarter-perimeter screen retains 11 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.02087 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.02087 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 0.4368 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.09843 and 2.437 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** More than half of the estimate depends on extrapolation. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#oldoinyo-lengai-2007) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 104 | 0.908 | 98.8% | 14 | 0.884 | 0.493 |
| Quadrants | 104 | 1.609 | 94.7% | 14 | 0.938 | 1.030 |
| Outer distance band | 15 | 0.571 | 100.0% | 7 | 0.843 | 0.285 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 66.6° clockwise from 6.5°. It accounts for **0.00047 km³ (2.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 17.9 km | 255.0° | 3/90 | 0/11 | 10 | 13 |
| 4 | 8.41 km | 255.0° | 19/39 | 3/4 | 5 | 7 |
| 8 | 4.58 km | 255.0° | 5/9 | 0/1 | 3 | 4 |
| 16 | 2.6 km | 255.0° | — | 0/1 | 1 | 0 |
| 32 | 1.51 km | 254.5° | — | 1/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/oldoinyo-lengai-2007/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/oldoinyo-lengai-2007/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
