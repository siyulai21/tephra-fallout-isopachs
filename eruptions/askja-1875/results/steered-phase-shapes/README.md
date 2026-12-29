> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/askja-1875/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Askja eruption

**Steered Phase Shapes** · 208 accepted observations · 28–29 March 1875 · Preserved B, C and D fallout · 202 minima, six distal pits

**0.2973 km³ of bulk fallout** includes 0.1569 km³ inside the 1.19 cm isopach and 0.1404 km³ (47.2%) in the segmented exponential tail. The quarter-perimeter screen retains 34 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.2741 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.2973 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 1.29 km³. The pointwise 25th and 75th percentile surfaces integrate to 0.5 and 4.26 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Reported minima establish spatial support for this fit. Their full bed thicknesses are unknown. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#askja-1875) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 1 | 1.359 | 100.0% | 202 | 1.375 | 0.346 |
| Quadrants | 1 | 1.377 | 100.0% | 202 | 1.043 | 0.953 |
| Outer distance band | 1 | 1.291 | 100.0% | 46 | 0.803 | 0.314 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 88.4° clockwise from 139.5°. It accounts for **0.00861 km³ (2.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 156 km | 82.5° | 0/1 | 5/177 | 0 | 0 |
| 2 | 96.7 km | 82.0° | 1/1 | 16/152 | 0 | 0 |
| 4 | 49.3 km | 80.0° | — | 29/127 | 0 | 0 |
| 8 | 26.4 km | 77.0° | — | 35/92 | 0 | 0 |
| 16 | 11.4 km | 78.5° | — | 16/45 | 0 | 0 |
| 32 | 6.85 km | 79.5° | — | 6/22 | 0 | 0 |
| 64 | 4.46 km | 79.5° | — | 5/18 | 0 | 0 |
| 128 | 2.97 km | 79.5° | — | 0/10 | 0 | 0 |
| 256 | 1.97 km | 79.5° | — | 1/7 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/askja-1875/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/askja-1875/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
