> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/ytt/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# YTT

**Steered Phase Shapes** · 111 accepted observations · 73.88 ± 0.32 ka · Primary YTT airfall including two Unit 2 ash beds with revised SO189/2 and Lake Chala positions

**1316 km³ of bulk fallout** includes 1219 km³ inside the 0.5 cm isopach and 97 km³ (7.4%) in the segmented exponential tail. The extended-perimeter screen retains 21 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 1301 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 1316 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 1385 km³. The pointwise 25th and 75th percentile surfaces integrate to 853.8 and 2444 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

**Check before use.** Limited contour support (extended-perimeter). Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#ytt) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 69 | 1.754 | 93.1% | 5 | 1.170 | 1.362 |
| Quadrants | 69 | 2.244 | 95.7% | 5 | 1.348 | 2.342 |
| Outer distance band | 7 | 1.741 | 85.7% | 0 | — | 1.180 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 68.0° clockwise from 81.9°. It accounts for **139 km³ (10.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 4.06e+03 km | 323.0° | 0/67 | 0/5 | 0 | 1 |
| 1 | 3.5e+03 km | 322.0° | 0/67 | 0/5 | 0 | 1 |
| 2 | 2.99e+03 km | 320.5° | 4/66 | 0/5 | 1 | 3 |
| 4 | 2.47e+03 km | 319.0° | 10/52 | 0/5 | 7 | 4 |
| 8 | 1.89e+03 km | 316.0° | 15/33 | 0/2 | 8 | 2 |
| 16 | 972 km | 307.5° | 7/11 | 0/2 | 1 | 4 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/ytt/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/ytt/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
