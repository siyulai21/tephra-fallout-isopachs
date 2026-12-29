> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/ilopango-tbj/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Ilopango TBJ (total primary airfall)

**Steered Phase Shapes** · 168 accepted observations · 431 ± 2 CE (Smith et al.) · Total primary airfall

**47.91 km³ of bulk fallout** includes 23.96 km³ inside the 2.38 cm isopach and 23.95 km³ (50.0%) in the segmented exponential tail. The quarter-perimeter screen retains 25 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 45.83 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 47.91 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 129.9 km³. The pointwise 25th and 75th percentile surfaces integrate to 58.32 and 327.8 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#ilopango-tbj) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 65 | 1.943 | 90.3% | 84 | 1.509 | 1.296 |
| Quadrants | 65 | 1.560 | 100.0% | 84 | 1.456 | 1.048 |
| Outer distance band | 31 | 1.340 | 96.8% | 8 | 0.846 | 0.607 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 19.2° clockwise from 202.0°. It accounts for **3.22 km³ (6.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 430 km | 161.5° | 1/60 | 1/80 | 1 | 0 |
| 8 | 230 km | 159.5° | 6/53 | 2/71 | 5 | 0 |
| 16 | 125 km | 158.5° | 11/34 | 2/63 | 12 | 1 |
| 32 | 64.9 km | 161.5° | 6/10 | 5/59 | 7 | 1 |
| 64 | 32.9 km | 170.5° | 2/3 | 20/43 | 1 | 3 |
| 128 | 15.8 km | 183.5° | — | 14/21 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/ilopango-tbj/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/ilopango-tbj/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
