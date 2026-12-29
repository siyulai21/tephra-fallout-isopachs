> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/veidivotn-1477/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Veiðivötn, 1477 CE

**Steered Phase Shapes** · 43 accepted observations · 1477 CE · Basaltic primary fallout across units

**8.544 km³ of bulk fallout** includes 4.029 km³ inside the 1.68 cm isopach and 4.516 km³ (52.9%) in the segmented exponential tail. The extended-perimeter screen retains 20 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 8.453 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 8.544 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 27.57 km³. The pointwise 25th and 75th percentile surfaces integrate to 10.49 and 86.67 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). More than half of the estimate depends on extrapolation. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#veidivotn-1477) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 21 | 1.577 | 84.4% | 5 | 1.420 | 0.937 |
| Quadrants | 21 | 2.109 | 91.7% | 5 | 2.087 | 1.201 |
| Outer distance band | 8 | 1.143 | 100.0% | 0 | — | 0.641 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 138.8° clockwise from 164.9°. It accounts for **0.114 km³ (1.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 516 km | 73.0° | 0/21 | 0/5 | 0 | 2 |
| 2 | 326 km | 73.5° | 3/17 | 0/5 | 1 | 3 |
| 4 | 170 km | 74.0° | 4/11 | 0/5 | 0 | 2 |
| 8 | 99.9 km | 74.5° | 1/3 | 0/5 | 0 | 1 |
| 16 | 60.5 km | 74.5° | 0/1 | 0/5 | 1 | 0 |
| 32 | 35.6 km | 75.0° | 0/1 | 0/4 | 0 | 0 |
| 64 | 20.1 km | 75.0° | 0/1 | 0/1 | 0 | 0 |
| 128 | 12.6 km | 75.0° | 0/1 | 0/1 | 0 | 0 |
| 256 | 7.94 km | 75.0° | 0/1 | — | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/veidivotn-1477/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/veidivotn-1477/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
