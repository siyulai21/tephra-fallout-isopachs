> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/sakurajima-p11/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Sakurajima Sueyoshi (P11)

**Steered Phase Shapes** · 56 accepted observations · 8.0 cal ka BP · Whole Sueyoshi fallout from Kitadake, including basal pumice, mixed ash and lapilli, and coarse upper fall

**0.4508 km³ of bulk fallout** includes 0.3019 km³ inside the 11.3 cm isopach and 0.1489 km³ (33.0%) in the segmented exponential tail. The extended-perimeter screen retains 13 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.4148 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.4508 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 0.5103 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.2877 and 1.52 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-p11) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 51 | 0.909 | 98.2% | 1 | 0.133 | 0.501 |
| Quadrants | 51 | 1.503 | 87.5% | 1 | 0.613 | 0.848 |
| Outer distance band | 12 | 0.938 | 91.7% | 0 | — | 0.507 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 294.5° clockwise from 111.8°. It accounts for **0.101 km³ (22.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 51 km | 75.0° | 1/47 | 0/1 | 3 | 0 |
| 16 | 37.1 km | 74.5° | 4/37 | 0/1 | 7 | 0 |
| 32 | 23.4 km | 74.0° | 7/21 | — | 5 | 0 |
| 64 | 11.5 km | 73.0° | 1/4 | — | 0 | 0 |
| 128 | 6.31 km | 72.5° | 1/2 | — | 0 | 0 |
| 256 | 3.73 km | 72.0° | 0/1 | — | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/sakurajima-p11/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/sakurajima-p11/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
