> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/taupo-oruanui/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Taupō Ōruanui

**Steered Phase Shapes** · 66 accepted observations · c. 25.6 cal ka BP · Ōruanui fall units 1–10 and undivided Kawakawa Tephra

**199.9 km³ of bulk fallout** includes 110.1 km³ inside the 3.36 cm isopach and 89.82 km³ (44.9%) in the segmented exponential tail. The quarter-perimeter screen retains 15 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 183.3 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 199.9 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 354.8 km³. The pointwise 25th and 75th percentile surfaces integrate to 167.3 and 1035 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#taupo-oruanui) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 37 | 1.725 | 95.5% | 22 | 0.905 | 1.060 |
| Quadrants | 37 | 1.518 | 100.0% | 22 | 0.943 | 0.839 |
| Outer distance band | 16 | 1.743 | 100.0% | 1 | 0.526 | 1.300 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 43.5° clockwise from 291.1°. It accounts for **3.47 km³ (1.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1.44e+03 km | 128.5° | 0/36 | 0/21 | 1 | 0 |
| 4 | 1.06e+03 km | 121.0° | 7/28 | 0/20 | 4 | 2 |
| 8 | 658 km | 107.0° | 8/16 | 0/16 | 5 | 2 |
| 16 | 357 km | 89.0° | 5/11 | 1/16 | 0 | 1 |
| 32 | 184 km | 76.0° | 3/5 | 1/11 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/taupo-oruanui/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/taupo-oruanui/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
