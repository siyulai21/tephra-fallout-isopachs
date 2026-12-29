> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/corbetti-wkyp/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Corbetti, Wendo Koshe Younger Pumice

**Steered Phase Shapes** · 44 accepted observations · 1.2–1.6 ka BP · Wendo Koshe Younger Pumice and its distal ash

**3.267 km³ of bulk fallout** includes 1.985 km³ inside the 2 cm isopach and 1.281 km³ (39.2%) in the segmented exponential tail. The quarter-perimeter screen retains 28 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 3.093 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 3.267 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 7.303 km³. The pointwise 25th and 75th percentile surfaces integrate to 3.167 and 21.13 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#corbetti-wkyp) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 34 | 1.419 | 94.1% | 8 | 0.354 | 0.893 |
| Quadrants | 34 | 1.743 | 98.6% | 8 | 0.305 | 1.769 |
| Outer distance band | 9 | 1.697 | 100.0% | 0 | — | 2.272 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 98.6° clockwise from 244.7°. It accounts for **0.292 km³ (8.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 154 km | 91.0° | 1/33 | 0/8 | 0 | 0 |
| 4 | 93.8 km | 92.5° | 1/31 | 0/8 | 0 | 0 |
| 8 | 59.3 km | 94.0° | 1/30 | 0/8 | 1 | 0 |
| 16 | 41.4 km | 95.5° | 1/29 | 0/8 | 2 | 0 |
| 32 | 30.6 km | 96.5° | 1/23 | 0/6 | 1 | 0 |
| 64 | 22.2 km | 98.0° | 2/16 | 0/2 | 1 | 0 |
| 128 | 14.6 km | 100.0° | 3/10 | 0/2 | 0 | 0 |
| 256 | 7.11 km | 103.5° | 0/2 | — | 2 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/corbetti-wkyp/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/corbetti-wkyp/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
