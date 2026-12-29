> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/pelee-p1/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Pelée P1

**Steered Phase Shapes** · 68 accepted observations · c. 1300 CE · Basal phreatic ash BU1 and both Plinian pumice falls P1A and P1C

**0.2303 km³ of bulk fallout** includes 0.1293 km³ inside the 26.9 cm isopach and 0.101 km³ (43.8%) in the segmented exponential tail. The quarter-perimeter screen retains 11 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.2073 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.2303 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 0.4526 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.177 and 1.823 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#pelee-p1) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 4 | 1.472 | 100.0% | 63 | 0.781 | 0.786 |
| Quadrants | 4 | 1.551 | 83.3% | 63 | 0.916 | 0.732 |
| Outer distance band | 0 | — | — | 17 | 0.774 | — |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 87.2° clockwise from 35.9°. It accounts for **0.00493 km³ (2.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 21.8 km | 232.5° | 0/4 | 4/58 | 0 | 0 |
| 32 | 15.9 km | 233.0° | 1/4 | 4/49 | 0 | 0 |
| 64 | 10.2 km | 234.0° | 0/3 | 6/31 | 0 | 0 |
| 128 | 5.57 km | 234.5° | 0/3 | 0/10 | 0 | 0 |
| 256 | 1.71 km | 235.5° | 1/1 | — | 0 | 1 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/pelee-p1/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/pelee-p1/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
