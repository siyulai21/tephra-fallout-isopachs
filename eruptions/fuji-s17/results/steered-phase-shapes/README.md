> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/fuji-s17/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Fuji S-17

**Steered Phase Shapes** · 29 accepted observations · c. 700 cal BCE · Whole S-17 fallout from basal lapilli through interbedded ash and upper scoria, excluding S-17′

**0.1132 km³ of bulk fallout** includes 0.07005 km³ inside the 8 cm isopach and 0.04315 km³ (38.1%) in the segmented exponential tail. The quarter-perimeter screen retains 6 ranks. The outermost 6 set the initial slope. A single exponential fitted over one doubling gives 0.1019 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.1132 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 0.3931 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.1552 and 1.314 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-s17) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 17 | 1.491 | 95.0% | 3 | 1.684 | 1.148 |
| Quadrants | 17 | 1.240 | 91.7% | 3 | 0.598 | 0.589 |
| Outer distance band | 8 | 0.934 | 100.0% | 0 | — | 0.482 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 115.3° clockwise from 187.9°. It accounts for **0.00922 km³ (8.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 27.2 km | 86.0° | 2/16 | 0/3 | 1 | 0 |
| 8 | 19.7 km | 86.0° | 1/11 | 0/2 | 3 | 2 |
| 16 | 12.3 km | 85.5° | 1/3 | 0/2 | 1 | 1 |
| 32 | 7.5 km | 85.5° | 0/1 | 1/2 | 0 | 0 |
| 64 | 4.41 km | 85.5° | 0/1 | 0/1 | 0 | 0 |
| 128 | 2.47 km | 85.5° | 0/1 | 0/1 | 0 | 0 |
| 256 | 1.1 km | 85.5° | 1/1 | 0/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/fuji-s17/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/fuji-s17/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
