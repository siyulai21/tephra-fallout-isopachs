> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/mentolat-men1/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Mentolat, MEN1

**Steered Phase Shapes** · 17 accepted observations · 7.69 cal ka BP · Whole MEN1 primary fall, including the graded pumice and scoria where preserved

**6.383 km³ of bulk fallout** includes 4.226 km³ inside the 1.68 cm isopach and 2.157 km³ (33.8%) in the segmented exponential tail. The extended-perimeter screen retains 9 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 5.705 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 6.383 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 5.995 km³. The pointwise 25th and 75th percentile surfaces integrate to 3.321 and 14.75 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Sparse training data required radial predictions in 1 held-out fold. Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#mentolat-men1) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 14 | 1.131 | 100.0% | 0 | — | 0.806 |
| Quadrants | 14 | 2.588 | 90.9% | 0 | — | 2.391 |
| Outer distance band | 5 | 0.701 | 100.0% | 0 | — | 0.344 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 267.0° clockwise from 172.8°. It accounts for **0.999 km³ (15.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 672 km | 147.5° | 0/14 | — | 0 | 0 |
| 1 | 551 km | 147.5° | 1/13 | — | 0 | 0 |
| 2 | 432 km | 147.5° | 3/9 | — | 1 | 0 |
| 4 | 315 km | 147.5° | 1/4 | — | 0 | 0 |
| 8 | 172 km | 147.5° | 1/2 | — | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/mentolat-men1/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/mentolat-men1/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
