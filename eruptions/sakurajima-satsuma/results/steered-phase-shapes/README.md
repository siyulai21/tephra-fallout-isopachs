> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/sakurajima-satsuma/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Sakurajima Satsuma (P14)

**Steered Phase Shapes** · 76 accepted observations · 12.8 cal ka BP · P14 retained fallout · 76 sites after excluding Nakao soil

**8.257 km³ of bulk fallout** includes 4.402 km³ inside the 4.76 cm isopach and 3.855 km³ (46.7%) in the segmented exponential tail. The quarter-perimeter screen retains 17 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 7.845 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 8.257 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 50.03 km³. The pointwise 25th and 75th percentile surfaces integrate to 16.41 and 174.6 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-satsuma) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 61 | 1.218 | 98.1% | 6 | 1.707 | 0.746 |
| Quadrants | 61 | 1.236 | 100.0% | 6 | 1.022 | 0.556 |
| Outer distance band | 16 | 1.058 | 100.0% | 1 | 0.596 | 0.406 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 41.4° clockwise from 326.6°. It accounts for **0.206 km³ (2.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 136 km | 154.0° | 0/54 | 0/5 | 3 | 0 |
| 16 | 77 km | 162.5° | 7/39 | 0/3 | 10 | 0 |
| 32 | 40.6 km | 177.5° | 4/19 | 0/3 | 6 | 1 |
| 64 | 21.1 km | 207.5° | 5/6 | 1/3 | 1 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/sakurajima-satsuma/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/sakurajima-satsuma/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
