> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/akutan-1600/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Akutan 1600 BP

**Steered Phase Shapes** · 15 accepted observations · c. 1.6 cal ka BP · Akutan tephra, including basal ash, scoria, lithic lapilli and fine ash

**0.5047 km³ of bulk fallout** includes 0.4281 km³ inside the 1.68 cm isopach and 0.07652 km³ (15.2%) in the segmented exponential tail. The limited-perimeter screen retains 22 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.4947 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.5047 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 0.8604 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.364 and 3.017 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (limited-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#akutan-1600) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 8 | 1.439 | 100.0% | 4 | 2.768 | 0.985 |
| Quadrants | 0 | — | — | 1 | 1.359 | — |
| Outer distance band | No eligible split | — | — | — | — | — |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 8/8 | 8 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 168.3° clockwise from 33.1°. It accounts for **0.191 km³ (37.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 119 km | 205.5° | 0/8 | 0/4 | 0 | 0 |
| 1 | 100 km | 205.0° | 1/7 | 0/4 | 1 | 1 |
| 2 | 80.3 km | 204.0° | 1/2 | 1/4 | 1 | 1 |
| 4 | 61.8 km | 202.5° | 0/1 | 1/4 | 0 | 0 |
| 8 | 47.1 km | 201.0° | 0/1 | 1/4 | 0 | 0 |
| 16 | 33.1 km | 199.0° | 0/1 | 0/3 | 0 | 0 |
| 32 | 18.6 km | 197.0° | 0/1 | 0/1 | 0 | 0 |
| 64 | 8.78 km | 196.0° | 0/1 | 0/1 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/akutan-1600/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/akutan-1600/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
