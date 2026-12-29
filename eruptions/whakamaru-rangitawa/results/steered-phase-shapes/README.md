> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/whakamaru-rangitawa/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Whakamaru Rangitawa

**Steered Phase Shapes** · 37 accepted observations · 349 ± 4 ka · Crystal-rich basal fall and all later Rangitawa ash, including the Kohioawa sequence

**867.9 km³ of bulk fallout** includes 511.4 km³ inside the 8 cm isopach and 356.4 km³ (41.1%) in the segmented exponential tail. The quarter-perimeter screen retains 20 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 873.7 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 867.9 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 2436 km³. The pointwise 25th and 75th percentile surfaces integrate to 1077 and 6240 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#whakamaru-rangitawa) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 28 | 1.476 | 100.0% | 7 | 1.157 | 1.066 |
| Quadrants | 28 | 1.921 | 100.0% | 7 | 1.406 | 1.629 |
| Outer distance band | 9 | 1.707 | 100.0% | 0 | — | 1.184 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 71.2° clockwise from 330.2°. It accounts for **117 km³ (13.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1.8e+03 km | 98.5° | 2/25 | 0/7 | 2 | 0 |
| 8 | 1.35e+03 km | 98.0° | 3/23 | 0/7 | 1 | 0 |
| 16 | 784 km | 97.0° | 3/14 | 1/7 | 4 | 0 |
| 32 | 538 km | 95.0° | 0/9 | 0/6 | 1 | 0 |
| 64 | 375 km | 92.5° | 0/2 | 0/3 | 0 | 0 |
| 128 | 243 km | 89.0° | 0/2 | 0/3 | 0 | 0 |
| 256 | 136 km | 85.5° | 2/2 | 0/2 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/whakamaru-rangitawa/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/whakamaru-rangitawa/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
