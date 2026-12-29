> Historical survey. [Current section results](../../README.md) · [Original signed packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/michinmahuida-lepue/results/steered-phase-shapes/README.md). The original checksums refer to that revision.

# Michinmahuida Lepué

**Steered Phase Shapes** · 53 accepted observations · c. 11,000 cal yr BP · Magmatic and phreatomagmatic fallout in Chile and Argentina, including the Chiloé archipelago and the Pacific margin

**10.5 km³ of bulk fallout** includes 7.122 km³ inside the 5.66 cm isopach and 3.379 km³ (32.2%) in the segmented exponential tail. The quarter-perimeter screen retains 15 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 10.16 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 10.5 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit. The native SPS grid integrates directly to 38.53 km³. The pointwise 25th and 75th percentile surfaces integrate to 15.82 and 129.9 km³. These describe local uncertainty. The pointwise uncertainty and withheld event probabilities use a spatial covariance reference and its disagreement with the fitted median. The model supplies no joint volume interval.

Numerical stability does not establish geological accuracy. Predictions extend through unsurveyed areas and below the thinnest displayed contour.

[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#michinmahuida-lepue) for the whole section and any supported phases. The statistics here describe the source survey.

## Withheld field observations

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 24 | 1.609 | 100.0% | 10 | 2.353 | 1.144 |
| Quadrants | 24 | 1.960 | 86.7% | 10 | 2.481 | 1.337 |
| Outer distance band | 8 | 1.904 | 100.0% | 2 | 5.113 | 1.457 |

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

The largest gap between station bearings spans 82.3° clockwise from 3.2°. It accounts for **0.992 km³ (9.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 334 km | 318.0° | 0/22 | 0/10 | 0 | 1 |
| 4 | 256 km | 317.5° | 4/21 | 2/10 | 1 | 4 |
| 8 | 166 km | 316.0° | 11/21 | 2/9 | 0 | 1 |
| 16 | 103 km | 313.0° | 3/9 | 2/8 | 0 | 0 |
| 32 | 61.9 km | 309.0° | 0/5 | 1/6 | 0 | 0 |
| 64 | 35.1 km | 146.0° | 2/2 | 1/4 | 1 | 0 |
| 128 | 21.5 km | 146.5° | — | 1/2 | 0 | 0 |

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/michinmahuida-lepue/results/steered-phase-shapes/median-grid.npz) · [Map, integration and display checks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/eruptions/michinmahuida-lepue/results/steered-phase-shapes/deposit.json) · [File checksums](artifacts.json)
