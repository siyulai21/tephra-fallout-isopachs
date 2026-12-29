> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/middle-pumice/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Middle Pumice, Santorini

**Steered Phase Shapes** · 35 accepted observations · 141.0 ± 2.6 ka · MP-A (including basal Aspronisi fall) and MP-C, with undifferentiated marine ash

**3.799 km³ of bulk fallout** includes 1.825 km³ inside the 8 cm isopach and 1.974 km³ (52.0%) in the segmented exponential tail. The extended-perimeter screen retains 23 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 3.621 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 3.799 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 26.27 km³. The pointwise 25th and 75th percentile surfaces integrate to 9.124 and 96.71 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). More than half of the estimate depends on extrapolation. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#middle-pumice) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 3 | 1.624 | 100.0% | 30 | 0.912 | 0.702 |
| Quadrants | 3 | 1.728 | 100.0% | 30 | 1.167 | 0.817 |
| Outer distance band | 3 | 2.800 | 100.0% | 4 | 0.678 | 3.698 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 69.7° clockwise from 288.8°. It accounts for **0.0974 km³ (2.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 150 km | 200.5° | 0/1 | 0/30 | 0 | 1 |
| 8 | 106 km | 201.5° | — | 0/30 | 0 | 1 |
| 16 | 56.2 km | 204.0° | — | 0/30 | 0 | 1 |
| 32 | 32.3 km | 207.5° | — | 0/29 | 0 | 0 |
| 64 | 21 km | 210.5° | — | 0/29 | 0 | 0 |
| 128 | 13.3 km | 213.0° | — | 0/28 | 0 | 0 |
| 256 | 7.69 km | 215.0° | — | 5/20 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/middle-pumice/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/middle-pumice/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
