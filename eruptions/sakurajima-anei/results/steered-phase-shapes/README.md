> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/sakurajima-anei/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Sakurajima An-ei (1779–1782), P2 airfall

**Steered Phase Shapes** · 102 accepted observations · 1779–1782 CE · P2 fallout including Kurokami Seto as a conditional ceiling · 102 sites

**0.3102 km³ of bulk fallout** includes 0.2171 km³ inside the 2.38 cm isopach and 0.09306 km³ (30.0%) in the segmented exponential tail. The extended-perimeter screen retains 26 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.3042 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.3102 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 14.73 km³. The pointwise 25th and 75th percentile surfaces integrate to 5.776 and 43.87 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-anei) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 87 | 1.668 | 92.6% | 5 | 0.579 | 1.128 |
| Quadrants | 87 | 1.721 | 98.5% | 5 | 0.355 | 1.310 |
| Outer distance band | 18 | 2.111 | 83.3% | 3 | 0.441 | 1.730 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 104.2° clockwise from 205.5°. It accounts for **0.0167 km³ (5.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 51.1 km | 71.5° | 2/85 | 0/2 | 1 | 0 |
| 4 | 32.6 km | 78.0° | 1/79 | 0/2 | 0 | 1 |
| 8 | 22.6 km | 82.0° | 4/70 | 0/1 | 7 | 0 |
| 16 | 16.2 km | 86.5° | 2/42 | — | 17 | 1 |
| 32 | 11.3 km | 92.0° | 5/28 | — | 10 | 1 |
| 64 | 7.42 km | 99.0° | 5/19 | — | 2 | 1 |
| 128 | 4.66 km | 108.5° | 7/12 | — | 2 | 0 |
| 256 | 2.91 km | 119.5° | 8/8 | — | 1 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/sakurajima-anei/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/sakurajima-anei/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
