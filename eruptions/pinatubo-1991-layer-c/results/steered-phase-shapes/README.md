> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/pinatubo-1991-layer-c/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Pinatubo 1991 (Layer C)

**Steered Phase Shapes** · 268 accepted observations · June–July 1991 CE · Preserved A–D fallout · 268 sites after matching same-section beds

**6.727 km³ of bulk fallout** includes 5.12 km³ inside the 0.177 cm isopach and 1.606 km³ (23.9%) in the segmented exponential tail. The quarter-perimeter screen retains 27 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 6.474 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 6.727 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 8.459 km³. The pointwise 25th and 75th percentile surfaces integrate to 4.794 and 20.95 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#pinatubo-1991-layer-c) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 18 | 1.350 | 100.0% | 229 | 0.944 | 0.767 |
| Quadrants | 18 | 1.370 | 100.0% | 229 | 0.848 | 0.805 |
| Outer distance band | 18 | 2.072 | 100.0% | 28 | 1.015 | 1.663 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 31.3° clockwise from 312.0°. It accounts for **0.286 km³ (4.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 447 km | 257.5° | 3/12 | 2/214 | 0 | 3 |
| 2 | 322 km | 255.0° | 4/10 | 4/197 | 1 | 1 |
| 4 | 200 km | 251.0° | 2/6 | 10/165 | 0 | 1 |
| 8 | 60.5 km | 247.0° | 1/1 | 34/117 | 0 | 0 |
| 16 | 12.4 km | 254.5° | — | 52/60 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/pinatubo-1991-layer-c/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/pinatubo-1991-layer-c/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
